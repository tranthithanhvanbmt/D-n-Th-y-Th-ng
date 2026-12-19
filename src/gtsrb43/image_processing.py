"""Safe in-memory image decoding and illustrative condition simulations for GTSRB43."""

from __future__ import annotations

from io import BytesIO
from pathlib import Path

import numpy as np
from PIL import Image, ImageEnhance, ImageFilter, ImageOps, UnidentifiedImageError


ALLOWED_IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png"}
MAX_UPLOAD_BYTES = 15 * 1024 * 1024
MAX_IMAGE_PIXELS = 20_000_000
CONDITION_KEYS = {"blur", "low_light", "noise"}


def decode_uploaded_image(payload: bytes, filename: str) -> Image.Image:
    """Validate upload type and size, decode it, and return a new RGB image."""

    suffix = Path(filename).suffix.lower()
    if suffix not in ALLOWED_IMAGE_SUFFIXES:
        raise ValueError("Chỉ hỗ trợ ảnh JPG, JPEG hoặc PNG.")
    if not payload:
        raise ValueError("Tệp ảnh rỗng.")
    if len(payload) > MAX_UPLOAD_BYTES:
        raise ValueError("Ảnh vượt quá giới hạn 15 MB.")

    try:
        with Image.open(BytesIO(payload)) as probe:
            if probe.format not in {"JPEG", "PNG"}:
                raise ValueError("Nội dung tệp không phải ảnh JPG/JPEG/PNG hợp lệ.")
            if probe.width * probe.height > MAX_IMAGE_PIXELS:
                raise ValueError("Ảnh có kích thước quá lớn; vui lòng chọn ảnh nhỏ hơn.")
            probe.verify()
        with Image.open(BytesIO(payload)) as source:
            if source.width * source.height > MAX_IMAGE_PIXELS:
                raise ValueError("Ảnh có kích thước quá lớn; vui lòng chọn ảnh nhỏ hơn.")
            image = ImageOps.exif_transpose(source).convert("RGB")
            return image.copy()
    except (UnidentifiedImageError, OSError, Image.DecompressionBombError) as exc:
        raise ValueError("Không thể đọc tệp ảnh. Hãy thử một ảnh JPG, JPEG hoặc PNG hợp lệ.") from exc


def simulate_image_condition(
    original: Image.Image,
    condition: str,
    intensity: float,
    seed: int = 42,
) -> Image.Image:
    """Return a distinct simulated image; never mutate the uploaded original."""

    if condition not in CONDITION_KEYS:
        raise ValueError(f"Loại mô phỏng không được hỗ trợ: {condition}")
    if not 0.0 <= float(intensity) <= 1.0:
        raise ValueError("Cường độ phải nằm trong khoảng 0..1.")

    source = original.convert("RGB").copy()
    strength = float(intensity)
    if condition == "blur":
        if strength == 0.0:
            return source.copy()
        return source.filter(ImageFilter.GaussianBlur(radius=0.25 + 5.75 * strength))
    if condition == "low_light":
        return ImageEnhance.Brightness(source).enhance(1.0 - 0.85 * strength)

    pixels = np.asarray(source, dtype=np.float32)
    rng = np.random.default_rng(seed)
    noise = rng.normal(loc=0.0, scale=60.0 * strength, size=pixels.shape)
    simulated = np.clip(pixels + noise, 0, 255).round().astype(np.uint8)
    return Image.fromarray(simulated, mode="RGB")
