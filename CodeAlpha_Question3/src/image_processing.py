"""Image processing, normalization, segmentation, and word-strip synthesis utilities."""

from __future__ import annotations

import numpy as np
from PIL import Image
from scipy import ndimage


def otsu_threshold(gray: np.ndarray) -> float:
    """Compute Otsu's optimal binarization threshold for a float image in [0, 255]."""
    hist, bin_edges = np.histogram(gray.ravel(), bins=256, range=(0, 256))
    total = gray.size
    if total == 0:
        return 127.0
    bin_centers = 0.5 * (bin_edges[:-1] + bin_edges[1:])
    weight1 = np.cumsum(hist).astype(np.float64)
    weight2 = total - weight1
    mean1 = np.cumsum(hist * bin_centers) / np.maximum(weight1, 1e-8)
    total_mean = np.sum(hist * bin_centers) / total
    mean2 = (total_mean * total - np.cumsum(hist * bin_centers)) / np.maximum(weight2, 1e-8)
    between_var = weight1 * weight2 * (mean1 - mean2) ** 2
    idx = int(np.argmax(between_var))
    return float(bin_centers[idx])


def to_white_ink_grayscale(img: Image.Image | np.ndarray) -> np.ndarray:
    """Convert an arbitrary image to float32 [0, 255] with bright foreground ink on dark background."""
    if isinstance(img, Image.Image):
        arr = np.array(img.convert("L"), dtype=np.float32)
    else:
        arr = np.asarray(img, dtype=np.float32)
        if arr.ndim == 3:
            arr = arr[..., :3].mean(axis=2)

    if arr.max() <= 1.0 and arr.max() > 0.0:
        arr = arr * 255.0

    # Auto-detect background polarity from image border median
    border = np.concatenate([arr[0, :], arr[-1, :], arr[:, 0], arr[:, -1]])
    if float(np.median(border)) > 127.0:
        arr = 255.0 - arr

    return np.clip(arr, 0.0, 255.0).astype(np.float32)


def preprocess_character_image(img: Image.Image | np.ndarray, size: int = 28) -> np.ndarray:
    """Clean, threshold, crop, aspect-pad, and center-of-mass align a character to 28x28 [0, 1]."""
    arr = to_white_ink_grayscale(img)
    thr = otsu_threshold(arr)
    mask = arr > max(thr * 0.65, 25.0)

    if not np.any(mask):
        resized = Image.fromarray(arr.astype(np.uint8)).resize((size, size), Image.Resampling.BILINEAR)
        return (np.array(resized, dtype=np.float32) / 255.0)

    ys, xs = np.where(mask)
    y0, y1 = int(ys.min()), int(ys.max()) + 1
    x0, x1 = int(xs.min()), int(xs.max()) + 1
    cropped = arr[y0:y1, x0:x1]

    # Zero out faint background noise outside thresholded foreground
    cropped = np.where(cropped > thr * 0.45, cropped, 0.0)

    # Fit foreground inside 20x20 box inside 28x28 frame (standard MNIST/EMNIST geometry)
    inner = max(12, int(round(size * 20 / 28)))
    h, w = cropped.shape
    scale = inner / max(h, w)
    new_h = max(1, int(round(h * scale)))
    new_w = max(1, int(round(w * scale)))
    pil_crop = Image.fromarray(cropped.astype(np.uint8)).resize((new_w, new_h), Image.Resampling.BILINEAR)
    scaled = np.array(pil_crop, dtype=np.float32)

    canvas = np.zeros((size, size), dtype=np.float32)
    top = (size - new_h) // 2
    left = (size - new_w) // 2
    canvas[top : top + new_h, left : left + new_w] = scaled

    # Center-of-mass shift so characters align with EMNIST centering
    if canvas.sum() > 0:
        cy, cx = ndimage.center_of_mass(canvas)
        shift_y = int(round(size / 2.0 - cy))
        shift_x = int(round(size / 2.0 - cx))
        canvas = ndimage.shift(canvas, shift=(shift_y, shift_x), mode="constant", cval=0.0)

    max_val = float(canvas.max())
    if max_val > 1e-5:
        canvas = canvas / max_val
    return np.clip(canvas, 0.0, 1.0).astype(np.float32)


def segment_word_characters(img: Image.Image | np.ndarray, min_area: int = 12) -> list[np.ndarray]:
    """Segment a handwritten word image into left-to-right 28x28 character crops via connected components."""
    arr = to_white_ink_grayscale(img)
    thr = otsu_threshold(arr)
    binary = arr > max(thr * 0.65, 25.0)
    # Connect tiny broken strokes vertically (e.g. dotted i) slightly before labeling
    labeled, num_features = ndimage.label(binary)
    if num_features == 0:
        return []

    boxes: list[tuple[int, int, int, int]] = []
    for comp_id in range(1, num_features + 1):
        ys, xs = np.where(labeled == comp_id)
        if len(ys) < min_area:
            continue
        boxes.append((int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1))

    # Merge horizontally overlapping boxes (e.g., i/j dots or broken vertical strokes)
    boxes.sort(key=lambda b: b[0])
    merged: list[list[int]] = []
    for x0, y0, x1, y1 in boxes:
        if merged and x0 <= merged[-1][2] - 1:
            merged[-1][0] = min(merged[-1][0], x0)
            merged[-1][1] = min(merged[-1][1], y0)
            merged[-1][2] = max(merged[-1][2], x1)
            merged[-1][3] = max(merged[-1][3], y1)
        else:
            merged.append([x0, y0, x1, y1])

    crops = []
    for x0, y0, x1, y1 in merged:
        crop = arr[y0:y1, x0:x1]
        crops.append(preprocess_character_image(crop, size=28))
    return crops


def preprocess_word_image(
    img: Image.Image | np.ndarray,
    target_height: int = 32,
    fixed_width: int | None = None,
) -> np.ndarray:
    """Normalize a handwritten word/sentence image to (target_height, W) float32 in [0, 1]."""
    arr = to_white_ink_grayscale(img)
    thr = otsu_threshold(arr)
    mask = arr > max(thr * 0.55, 20.0)
    if np.any(mask):
        ys, xs = np.where(mask)
        pad = 3
        y0 = max(0, int(ys.min()) - pad)
        y1 = min(arr.shape[0], int(ys.max()) + 1 + pad)
        x0 = max(0, int(xs.min()) - pad)
        x1 = min(arr.shape[1], int(xs.max()) + 1 + pad)
        arr = arr[y0:y1, x0:x1]

    h, w = arr.shape
    scale = target_height / max(h, 1)
    new_w = max(16, int(round(w * scale)))
    resized = Image.fromarray(arr.astype(np.uint8)).resize((new_w, target_height), Image.Resampling.BILINEAR)
    out = np.array(resized, dtype=np.float32) / 255.0

    if fixed_width is not None:
        if out.shape[1] < fixed_width:
            pad_right = fixed_width - out.shape[1]
            out = np.pad(out, ((0, 0), (0, pad_right)), mode="constant", constant_values=0.0)
        elif out.shape[1] > fixed_width:
            resized2 = Image.fromarray((out * 255).astype(np.uint8)).resize(
                (fixed_width, target_height), Image.Resampling.BILINEAR
            )
            out = np.array(resized2, dtype=np.float32) / 255.0

    max_v = float(out.max())
    if max_v > 1e-5:
        out = out / max_v
    return np.clip(out, 0.0, 1.0).astype(np.float32)


def synthesize_word_strip(
    text: str,
    char_to_indices: dict[str, np.ndarray],
    images: np.ndarray,
    rng: np.random.Generator,
    target_height: int = 32,
    fixed_width: int = 256,
) -> tuple[np.ndarray, str]:
    """Compose a realistic handwritten word/phrase strip from real EMNIST character crops."""
    pieces: list[np.ndarray] = []
    clean_chars: list[str] = []

    for ch in text:
        if ch == " ":
            gap = int(rng.integers(10, 18))
            pieces.append(np.zeros((28, gap), dtype=np.float32))
            clean_chars.append(" ")
            continue
        if ch not in char_to_indices:
            continue
        idx = int(rng.choice(char_to_indices[ch]))
        char_img = images[idx].astype(np.float32) / 255.0

        # Trim empty side columns slightly for realistic handwritten kerning
        col_sum = char_img.sum(axis=0)
        nz = np.where(col_sum > 0.15)[0]
        if len(nz) > 0:
            x0 = max(0, int(nz[0]) - 1)
            x1 = min(28, int(nz[-1]) + 2)
            char_img = char_img[:, x0:x1]

        # Subtle vertical baseline jitter (-2 to +2 px)
        v_shift = int(rng.integers(-2, 3))
        if v_shift != 0:
            char_img = ndimage.shift(char_img, shift=(v_shift, 0), mode="constant", cval=0.0)

        pieces.append(char_img)
        clean_chars.append(ch)
        kerning = int(rng.integers(0, 4))
        if kerning > 0:
            pieces.append(np.zeros((28, kerning), dtype=np.float32))

    if not pieces:
        return np.zeros((target_height, fixed_width), dtype=np.float32), ""

    strip = np.concatenate(pieces, axis=1)
    # Add small left/right margins
    margin = int(rng.integers(4, 10))
    strip = np.pad(strip, ((2, 2), (margin, margin)), mode="constant", constant_values=0.0)
    h, w = strip.shape
    scale = target_height / float(h)
    new_w = min(fixed_width, max(16, int(round(w * scale))))
    resized = Image.fromarray((np.clip(strip, 0, 1) * 255).astype(np.uint8)).resize(
        (new_w, target_height), Image.Resampling.BILINEAR
    )
    out = np.zeros((target_height, fixed_width), dtype=np.float32)
    out[:, :new_w] = np.array(resized, dtype=np.float32) / 255.0
    return out, "".join(clean_chars)
