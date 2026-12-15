import io
from PIL import Image
from ai.ml_detector import check_ml
from ai.forensics import run_forensics

WEIGHTS = {
    "ml_detector": 0.50,
    "fft_frequency": 0.20,
    "ela_compression": 0.20,
    "exif_metadata": 0.10,
}
THRESHOLD = 0.55
MAX_IMAGE_SIZE = 1024


def analyze_image(image_bytes: bytes, deterministic_results: list[dict] | None = None) -> dict:
    try:
        image = Image.open(io.BytesIO(image_bytes)).convert("RGB")
    except Exception as e:
        raise ValueError(f"Не вдалося прочитати зображення: {e}")

    image.thumbnail((MAX_IMAGE_SIZE, MAX_IMAGE_SIZE))

    ela_heatmap_base64 = None
    if deterministic_results is not None:
        det_checks = deterministic_results
    else:
        det_checks, ela_heatmap_base64 = run_forensics(image_bytes, image, WEIGHTS)

    ml_check = check_ml(image, weight=WEIGHTS["ml_detector"])

    all_checks = det_checks + [ml_check]

    total_weight = sum(c["weight"] for c in all_checks)
    weighted_sum = sum(c["score"] * c["weight"] for c in all_checks)
    confidence_score = round(weighted_sum / total_weight, 3) if total_weight > 0 else 0.0

    return {
        "is_fake": confidence_score >= THRESHOLD,
        "confidence_score": confidence_score,
        "threshold": THRESHOLD,
        "ela_heatmap_base64": ela_heatmap_base64,
        "checks": all_checks,
    }