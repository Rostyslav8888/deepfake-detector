import base64
import io
import numpy as np
from PIL import Image, ImageChops, ImageEnhance, ExifTags


def check_exif(image_bytes: bytes, weight: float = 0.10) -> dict:
    try:
        img = Image.open(io.BytesIO(image_bytes))
        raw_exif = img.getexif()
    except Exception:
        raw_exif = None

    if not raw_exif:
        return {
            "name": "exif_metadata",
            "score": 0.65,
            "weight": weight,
            "details": "EXIF-метадані відсутні (характерно для AI або месенджерів)",
        }

    ai_markers = ("midjourney", "dall-e", "stable diffusion", "comfyui", "automatic1111", "adobe firefly", "flux")
    has_camera = False

    for tag_id, value in raw_exif.items():
        tag_name = str(ExifTags.TAGS.get(tag_id, tag_id)).lower()
        val_str = str(value).lower()

        if any(marker in val_str for marker in ai_markers):
            return {
                "name": "exif_metadata",
                "score": 0.98,
                "weight": weight,
                "details": f"Виявлено прямий підпис генератора в тезі {tag_name}",
            }
        if tag_name in ("make", "model", "lensmodel", "exposuretime", "isospeedratings"):
            has_camera = True

    if has_camera:
        return {
            "name": "exif_metadata",
            "score": 0.10,
            "weight": weight,
            "details": "Знайдено оригінальні параметри камери/об'єктива",
        }

    return {
        "name": "exif_metadata",
        "score": 0.50,
        "weight": weight,
        "details": "Базові метадані присутні, але параметри камери відсутні",
    }


def _generate_ela_heatmap(diff: Image.Image) -> str:
    """Підсилює різницю стиснення та кодує карту в base64 PNG для фронтенду"""
    extrema = diff.getextrema()
    max_diff = max(ex[1] for ex in extrema) or 1
    scale = 255.0 / max_diff

    # Масштабуємо яскравість різниці, щоб артефакти були чітко видимі оку
    heatmap = ImageEnhance.Brightness(diff).enhance(scale)

    out_buffer = io.BytesIO()
    heatmap.save(out_buffer, format="PNG")
    encoded = base64.b64encode(out_buffer.getvalue()).decode("utf-8")
    return f"data:image/png;base64,{encoded}"


def check_ela(image: Image.Image, weight: float = 0.20) -> tuple[dict, str]:
    buffer = io.BytesIO()
    image.save(buffer, format="JPEG", quality=90)
    buffer.seek(0)
    resaved = Image.open(buffer).convert("RGB")

    diff = ImageChops.difference(image, resaved)
    diff_arr = np.asarray(diff, dtype=np.float32)

    mean_diff = float(np.mean(diff_arr))
    max_diff = float(np.max(diff_arr))
    std_diff = float(np.std(diff_arr))

    ratio = (max_diff / (mean_diff + 1e-5)) if mean_diff > 0.5 else 0.0
    if std_diff > 12.0 or ratio > 28.0:
        score = min(0.90, round(0.55 + (std_diff / 40.0), 3))
        details = f"Виявлено неоднорідність стиснення (std={std_diff:.1f}) — можливе локальне редагування"
    else:
        score = max(0.15, round(min(0.45, std_diff / 25.0), 3))
        details = f"Рівномірний рівень помилок стиснення JPEG (std={std_diff:.1f})"

    heatmap_base64 = _generate_ela_heatmap(diff)

    check_result = {
        "name": "ela_compression",
        "score": score,
        "weight": weight,
        "details": details,
    }
    return check_result, heatmap_base64


def check_fft(image: Image.Image, weight: float = 0.20) -> dict:
    gray = np.asarray(image.convert("L"), dtype=np.float32)

    f_transform = np.fft.fft2(gray)
    f_shift = np.fft.fftshift(f_transform)
    magnitude = np.log1p(np.abs(f_shift))

    h, w = magnitude.shape
    cy, cx = h // 2, w // 2
    y, x = np.ogrid[:h, :w]
    radius = np.sqrt((x - cx) ** 2 + (y - cy) ** 2)
    max_r = min(cy, cx)

    high_freq = magnitude[(radius > max_r * 0.65) & (radius <= max_r)]
    mid_freq = magnitude[(radius > max_r * 0.20) & (radius <= max_r * 0.50)]

    hf_mean = float(np.mean(high_freq)) if high_freq.size else 0.0
    mf_mean = float(np.mean(mid_freq)) if mid_freq.size else 1.0
    hf_ratio = hf_mean / (mf_mean + 1e-5)

    if hf_ratio > 0.86 or hf_ratio < 0.62:
        score = 0.78
        details = f"Аномальний розподіл високих частот у спектрі Фур'є (ratio={hf_ratio:.2f})"
    else:
        score = 0.25
        details = f"Природний спад частотного спектра (ratio={hf_ratio:.2f})"

    return {
        "name": "fft_frequency",
        "score": score,
        "weight": weight,
        "details": details,
    }


def run_forensics(image_bytes: bytes, image: Image.Image, weights: dict) -> tuple[list[dict], str]:
    ela_check, heatmap_base64 = check_ela(image, weight=weights["ela_compression"])
    checks = [
        check_exif(image_bytes, weight=weights["exif_metadata"]),
        ela_check,
        check_fft(image, weight=weights["fft_frequency"]),
    ]
    return checks, heatmap_base64