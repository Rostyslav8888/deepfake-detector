import io
import pytest
import numpy as np
from PIL import Image, PngImagePlugin
from deterministic import check_exif, check_ela, check_fft


def _make_image_bytes(size=(128, 128), mode="RGB", fmt="JPEG", png_info=None) -> bytes:
    arr = np.random.randint(0, 255, (size[1], size[0], len(mode)), dtype=np.uint8)
    img = Image.fromarray(arr, mode=mode)
    buf = io.BytesIO()
    if fmt == "PNG" and png_info:
        meta = PngImagePlugin.PngInfo()
        for k, v in png_info.items():
            meta.add_text(k, v)
        img.save(buf, format="PNG", pnginfo=meta)
    else:
        img.save(buf, format=fmt)
    return buf.getvalue()


def _validate_contract(result: dict, expected_name: str):
    assert set(result.keys()) == {"name", "score", "details"}
    assert result["name"] == expected_name
    assert isinstance(result["score"], float)
    assert 0.0 <= result["score"] <= 1.0
    assert isinstance(result["details"], str) and len(result["details"]) > 0


def test_standard_rgb_images():
    img_bytes = _make_image_bytes(size=(256, 256), mode="RGB", fmt="JPEG")
    _validate_contract(check_exif(img_bytes), "exif_metadata")
    _validate_contract(check_ela(img_bytes), "ela_compression")
    _validate_contract(check_fft(img_bytes), "fft_frequency")


def test_png_with_alpha_transparency():
    rgba_bytes = _make_image_bytes(size=(128, 128), mode="RGBA", fmt="PNG")
    res_exif = check_exif(rgba_bytes)
    res_ela = check_ela(rgba_bytes)
    res_fft = check_fft(rgba_bytes)

    _validate_contract(res_exif, "exif_metadata")
    _validate_contract(res_ela, "ela_compression")
    _validate_contract(res_fft, "fft_frequency")


def test_tiny_images_edge_case():
    tiny_bytes = _make_image_bytes(size=(16, 16), mode="RGB", fmt="PNG")
    res_exif = check_exif(tiny_bytes)
    res_ela = check_ela(tiny_bytes)
    res_fft = check_fft(tiny_bytes)

    _validate_contract(res_exif, "exif_metadata")
    _validate_contract(res_ela, "ela_compression")
    _validate_contract(res_fft, "fft_frequency")
    assert res_ela["score"] == 0.50
    assert res_fft["score"] == 0.50


def test_exif_ai_signature_detection():
    ai_png = _make_image_bytes(
        size=(128, 128),
        mode="RGB",
        fmt="PNG",
        png_info={"Software": "ComfyUI / Stable Diffusion XL"}
    )
    res = check_exif(ai_png)
    _validate_contract(res, "exif_metadata")
    assert res["score"] >= 0.90
