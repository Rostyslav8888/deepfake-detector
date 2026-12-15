import os
from ai.scorer import analyze_image

SAMPLES_DIR = "test_samples"


def main():
    files = [f for f in os.listdir(SAMPLES_DIR) if f.lower().endswith((".jpg", ".jpeg", ".png", ".webp"))]
    if not files:
        print(f"Папка '{SAMPLES_DIR}' порожня! Закинь туди 2-3 картинки (jpg/png) і запусти ще раз.")
        return

    print(f"\n{'Файл':<30} | {'ML Score':<10} | {'Total':<8} | {'Вердикт'}")
    print("-" * 65)
    for fname in files:
        path = os.path.join(SAMPLES_DIR, fname)
        with open(path, "rb") as f:
            res = analyze_image(f.read())
        ml_score = next(c["score"] for c in res["checks"] if c["name"] == "ml_detector")
        verdict = "FAKE" if res["is_fake"] else "REAL"
        print(f"{fname[:28]:<30} | {ml_score:<10} | {res['confidence_score']:<8} | {verdict}")


if __name__ == "__main__":
    main()