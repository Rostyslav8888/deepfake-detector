import os
from ai.scorer import analyze_image

SAMPLES_DIR = "test_samples"


def main():
    files = [f for f in os.listdir(SAMPLES_DIR) if f.lower().endswith((".jpg", ".jpeg", ".png", ".webp"))]
    if not files:
        print(f"Папка '{SAMPLES_DIR}' порожня!")
        return

    print(f"\n{'Файл':<26} | {'EXIF':<6} | {'ELA':<6} | {'FFT':<6} | {'ML':<6} | {'Total':<6} | {'Вердикт'}")
    print("-" * 82)
    for fname in files:
        path = os.path.join(SAMPLES_DIR, fname)
        with open(path, "rb") as f:
            res = analyze_image(f.read())
        scores = {c["name"]: c["score"] for c in res["checks"]}
        verdict = "FAKE" if res["is_fake"] else "REAL"
        print(
            f"{fname[:24]:<26} | "
            f"{scores['exif_metadata']:<6} | "
            f"{scores['ela_compression']:<6} | "
            f"{scores['fft_frequency']:<6} | "
            f"{scores['ml_detector']:<6} | "
            f"{res['confidence_score']:<6} | {verdict}"
        )


if __name__ == "__main__":
    main()