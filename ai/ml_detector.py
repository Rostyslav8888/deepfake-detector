from PIL import Image
from transformers import pipeline

MODEL_NAME = "Organika/sdxl-detector"
_classifier = None


def get_classifier():
    global _classifier
    if _classifier is None:
        print("Завантажую ML-модель...")
        _classifier = pipeline("image-classification", model=MODEL_NAME, device=-1)
    return _classifier


def check_ml(image: Image.Image, weight: float = 0.50) -> dict:
    clf = get_classifier()
    results = clf(image)

    fake_score = 0.0
    for item in results:
        label = item["label"].lower()
        if any(word in label for word in ("artificial", "fake", "ai", "generated")):
            fake_score = float(item["score"])
            break

    return {
        "name": "ml_detector",
        "score": round(fake_score, 3),
        "weight": weight,
        "details": (
            "Виявлено патерни генеративної моделі"
            if fake_score >= 0.5
            else "Візуальних патернів генерації не виявлено"
        ),
    }