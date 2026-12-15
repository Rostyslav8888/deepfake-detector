import io
import math
from typing import Dict, Any
import numpy as np
import cv2
from PIL import Image, ExifTags, ImageChops

AI_SIGNATURES = [
    "midjourney", "dall-e", "dalle", "stable diffusion", "stablediffusion",
    "comfyui", "automatic1111", "invokeai", "firefly", "leonardo",
    "bing image creator", "imagen", "flux", "c2pa", "jumbf", "trainedalgorithmicmedia"
]

EDITING_SIGNATURES = [
    "photoshop", "gimp", "lightroom", "snapseed", "canva", "picsart", "illustrator"
]

MIN_IMAGE_SIZE = 32


def _open_image_safe(image_bytes: bytes) -> Image.Image:
    """Відкриває зображення і переводить RGBA/P у RGB на білому фоні без падінь."""
    img = Image.open(io.BytesIO(image_bytes))
    if img.mode in ("RGBA", "LA") or (img.mode == "P" and "transparency" in img.info):
        background = Image.new("RGB", img.size, (255, 255, 255))
        alpha = img.convert("RGBA").split()[-1]
        background.paste(img.convert("RGBA"), mask=alpha)
        return background
    return img.convert("RGB")


def check_exif(image_bytes: bytes) -> Dict[str, Any]:
    """
    1. EXIF/Meta-аналіз: перевірка тегів камери, програмних сигнатур та C2PA-маркерів.
    """
    try:
        img = Image.open(io.BytesIO(image_bytes))
        raw_lower = image_bytes[:65536].lower() + image_bytes[-32768:].lower()

        # Пошук прямих сигнатур AI-генераторів або C2PA у метаданих / XMP / PNG chunks
        found_ai = [sig for sig in AI_SIGNATURES if sig.encode("utf-8") in raw_lower]
        info_text = " ".join(f"{k}:{v}" for k, v in img.info.items()).lower()
        found_ai += [sig for sig in AI_SIGNATURES if sig in info_text and sig not in found_ai]

        if found_ai:
            return {
                "name": "exif_metadata",
                "score": 0.95,
                "details": f"Виявлено сигнатури AI/C2PA у метаданих: {', '.join(found_ai[:3])}"
            }

        exif_data = img.getexif()
        if not exif_data:
            return {
                "name": "exif_metadata",
                "score": 0.65,
                "details": "EXIF-метадані камери відсутні (типово для AI-генерацій або скріншотів)"
            }

        readable_exif = {
            ExifTags.TAGS.get(k, str(k)): str(v) for k, v in exif_data.items()
        }
        software = readable_exif.get("Software", "").lower()

        found_edit = [sig for sig in EDITING_SIGNATURES if sig in software]
        if found_edit:
            return {
                "name": "exif_metadata",
                "score": 0.55,
                "details": f"Виявлено сліди графічного редактора: {readable_exif.get('Software')}"
            }

        has_camera = any(tag in readable_exif for tag in ("Make", "Model", "ExposureTime", "FNumber", "ISOSpeedRatings"))
        if has_camera:
            camera_name = f"{readable_exif.get('Make', '')} {readable_exif.get('Model', '')}".strip()
            return {
                "name": "exif_metadata",
                "score": 0.10,
                "details": f"Підтверджено параметри фізичної камери ({camera_name or 'EXIF присутній'})"
            }

        return {
            "name": "exif_metadata",
            "score": 0.50,
            "details": "Базові метадані присутні, але теги оптики/камери не знайдено"
        }

    except Exception as e:
        return {
            "name": "exif_metadata",
            "score": 0.50,
            "details": f"Не вдалося прочитати метадані ({type(e).__name__})"
        }


def check_ela(image_bytes: bytes, quality: int = 90) -> Dict[str, Any]:
    """
    2. ELA (Error Level Analysis): перезбереження у JPEG (quality 90)
    і підрахунок ентропії та локальної дисперсії різниці пікселів.
    """
    try:
        orig_rgb = _open_image_safe(image_bytes)
        w, h = orig_rgb.size
        if w < MIN_IMAGE_SIZE or h < MIN_IMAGE_SIZE:
            return {
                "name": "ela_compression",
                "score": 0.50,
                "details": f"Зображення замале для ELA-аналізу ({w}x{h} px)"
            }

        # Перезберігаємо у JPEG з якістю 90
        buf = io.BytesIO()
        orig_rgb.save(buf, format="JPEG", quality=quality)
        buf.seek(0)
        resaved_rgb = Image.open(buf).convert("RGB")

        diff = ImageChops.difference(orig_rgb, resaved_rgb)
        diff_arr = np.asarray(diff, dtype=np.float32)

        # Рахуємо ентропію карти різниць
        gray_diff = np.mean(diff_arr, axis=2).astype(np.uint8)
        hist = np.bincount(gray_diff.ravel(), minlength=256)
        probs = hist[hist > 0] / gray_diff.size
        entropy = float(-np.sum(probs * np.log2(probs)))

        # Локальна нерівномірність по блоках 16x16 (ознака вклейок або синтетичних текстур)
        bh, bw = (h // 16) * 16, (w // 16) * 16
        cropped = gray_diff[:bh, :bw]
        blocks = cropped.reshape(bh // 16, 16, bw // 16, 16).mean(axis=(1, 3))
        block_std = float(np.std(blocks))
        mean_diff = float(np.mean(gray_diff))

       # Збалансована чутливість ELA: ловить навіть помірну локальну ретуш без завалу в 10%
        max_block = float(np.max(blocks))
        contrast_ratio = (max_block / (mean_diff + 1e-5)) if mean_diff > 0.2 else 0.0

        std_score = min(1.0, block_std / 5.5)
        spike_score = min(1.0, max(0.0, (contrast_ratio - 2.2) / 6.0))

        raw_score = 0.65 * std_score + 0.35 * spike_score
        score = round(float(np.clip(raw_score, 0.08, 0.95)), 4)

        if score >= 0.65:
            detail = f"Аномальний розподіл компресії (ентропія={entropy:.2f}, std={block_std:.2f})"
        else:
            detail = f"Природний рівень JPEG-компресії (ентропія={entropy:.2f}, std={block_std:.2f})"

        return {
            "name": "ela_compression",
            "score": score,
            "details": detail
        }

    except Exception as e:
        return {
            "name": "ela_compression",
            "score": 0.50,
            "details": f"Помилка ELA-аналізу ({type(e).__name__})"
        }


def check_fft(image_bytes: bytes) -> Dict[str, Any]:
    """
    3. FFT (Fast Fourier Transform): 2D-перетворення Фур'є для виявлення
    високочастотних сітчастих (checkerboard) артефактів апсемплінгу генераторів.
    """
    try:
        rgb_img = _open_image_safe(image_bytes)
        w, h = rgb_img.size
        if w < MIN_IMAGE_SIZE or h < MIN_IMAGE_SIZE:
            return {
                "name": "fft_frequency",
                "score": 0.50,
                "details": f"Зображення замале для спектрального FFT-аналізу ({w}x{h} px)"
            }

        gray = cv2.cvtColor(np.array(rgb_img), cv2.COLOR_RGB2GRAY)
        # Приводимо до фіксованого розміру 256x256 для стабільності порогів
        resized = cv2.resize(gray, (256, 256), interpolation=cv2.INTER_AREA).astype(np.float32)

        # Застосовуємо вікно Ханна, щоб прибрати крайові артефакти самого кадру
        hann = np.outer(np.hanning(256), np.hanning(256))
        f_transform = np.fft.fft2(resized * hann)
        f_shift = np.fft.fftshift(f_transform)
        magnitude = 20 * np.log(np.abs(f_shift) + 1e-8)

        # Маскуємо низькі частоти в центрі (радіус 24 px) та центральні осі (крос-артефакт країв)
        cy, cx = 128, 128
        y, x = np.ogrid[:256, :256]
        dist_from_center = np.sqrt((x - cx) ** 2 + (y - cy) ** 2)
        high_freq_mask = (dist_from_center > 32) & (np.abs(x - cx) > 3) & (np.abs(y - cy) > 3)

        hf_values = magnitude[high_freq_mask]
        hf_mean = float(np.mean(hf_values))
        hf_std = float(np.std(hf_values))

        # Пошук періодичних піків (сітки генератора), що перевищують середній фон на > 3.5 sigma
        peaks_ratio = float(np.mean(hf_values > (hf_mean + 3.5 * hf_std)))

        # Типове значення peaks_ratio для природних фото ~0.001 - 0.003, для GAN/Diffusion з сіткою > 0.006
        score = round(float(np.clip((peaks_ratio - 0.002) / 0.008, 0.05, 0.95)), 4)

        if score >= 0.65:
            detail = f"Виявлено високочастотні періодичні піки в спектрі (peaks_ratio={peaks_ratio:.4f})"
        else:
            detail = f"Спектр частот рівномірний, сітчастих артефактів не виявлено (peaks_ratio={peaks_ratio:.4f})"

        return {
            "name": "fft_frequency",
            "score": score,
            "details": detail
        }

    except Exception as e:
        return {
            "name": "fft_frequency",
            "score": 0.50,
            "details": f"Помилка FFT-аналізу ({type(e).__name__})"
        }
