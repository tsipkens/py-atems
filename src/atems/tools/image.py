"""
Raster (pixel) image utilities: normalisation, burned-in overlays, contrast.

Use these when you need an RGB *array* (e.g., writing PNGs or feeding a
model). For figures with editable vector annotations use ``tools.plot``.
"""

import numpy as np
import cv2

from .colors import PALETTE_RGB

# Default overlay colours (RGB, 0-255).
# PALETTE_RGB is tools.colors.PALETTE (same as tools.plot.PALETTE and the viewer).
# CHANGED: previously an Okabe-Ito subset, before that
# [(255,0,128), (30,144,255), (46,204,64), (162,89,255), (0,201,167), (255,94,58)].
MASK_RGB = PALETTE_RGB[0]  # binary masks (CHANGED: previously (255, 0, 128))


def to_uint8(img, percentiles=(1, 99)):
    """
    Convert an image to uint8.

    uint8 input is returned unchanged; bool becomes 0/255; anything else is
    scaled between the given percentiles of its finite values.
    """
    img = np.asarray(img)
    if img.dtype == np.uint8:
        return img
    if img.dtype == bool:
        return img.astype(np.uint8) * 255

    values = img.astype(np.float32)
    finite = np.isfinite(values)
    if not finite.any():
        raise ValueError("Image contains no finite values.")
    low, high = np.percentile(values[finite], percentiles)
    if high <= low:
        low, high = values[finite].min(), values[finite].max()
    if high <= low:
        return np.zeros(img.shape, dtype=np.uint8)
    values = 255 * (np.clip(values, low, high) - low) / (high - low)
    values[~finite] = 0
    return np.rint(values).astype(np.uint8)


def to_rgb(img):
    """Return a contiguous uint8 RGB copy of a grayscale/RGB/RGBA image."""
    img = np.asarray(img)
    if img.ndim == 3 and img.shape[2] == 1:
        img = img[:, :, 0]
    if img.ndim not in (2, 3) or (img.ndim == 3 and img.shape[2] not in (3, 4)):
        raise ValueError(f"Expected grayscale, RGB or RGBA image, got {img.shape}.")
    if not img.size:
        raise ValueError("Image must not be empty.")
    img = to_uint8(img)
    if img.ndim == 2:
        img = cv2.cvtColor(img, cv2.COLOR_GRAY2RGB)
    elif img.shape[2] == 4:
        img = img[:, :, :3]
    return np.ascontiguousarray(img)


def nice_length(target):
    """Largest 1, 2 or 5 x 10^n that is <= target (used for scale bars)."""
    if not np.isfinite(target) or target <= 0:
        return np.nan
    exp = np.floor(np.log10(target))
    for m in (5, 2, 1):
        if m * 10 ** exp <= target:
            return m * 10 ** exp
    return 10 ** exp


def scale_label(length_nm):
    """Format a length in nm as '200 nm' or '1 µm'."""
    if length_nm >= 1e3:
        return f'{length_nm / 1e3:g} µm'
    return f'{length_nm:g} nm'


def overlay_scale(img, pixsize, frac=0.3):
    """
    Burn a scale bar into a copy of the image (raster).

    CHANGED: the bar length is now the largest 1/2/5 x 10^n value below
    `frac` of the image width (previously a slightly different rounding rule).
    """
    img = img.copy()
    length = nice_length(pixsize * img.shape[1] * frac)
    if not np.isfinite(length):
        return img
    length_px = int(round(length / pixsize))

    margin = np.floor(np.array(img.shape[:2]) * 0.05).astype(int)
    bar_h = max(1, margin[1] // 5)
    y1, x1 = img.shape[0] - margin[1], img.shape[1] - margin[0]
    color = (0, 0, 0) if img.ndim == 3 else 0
    img[y1 - bar_h:y1, x1 - length_px:x1] = color

    font_scale = img.shape[0] / 650
    text = scale_label(length).replace('µ', 'u')  # Hershey fonts are ASCII only
    cv2.putText(img, text, (x1 - length_px, int(y1 - 2.5 * bar_h)),
                cv2.FONT_HERSHEY_SIMPLEX, font_scale, color,
                max(1, int(font_scale * 2.5)), cv2.LINE_AA)
    return img


def render(img, masks=None, labels=None, boxes=None, texts=None, pixsize=None,
           color=MASK_RGB, alpha=0.15, thickness=2):
    """
    Raster version of tools.show: returns an RGB uint8 array with overlays.

    masks  : binary mask (single colour).
    labels : integer label image (one colour per instance).
    boxes  : (N, 4) XYXY boxes; texts: optional list of strings per box.
    """
    out = to_rgb(img).copy()

    def _shade(mask, rgb):
        mask = np.asarray(mask, dtype=np.uint8)
        if mask.shape != out.shape[:2]:
            raise ValueError('Mask must match its source image.')
        sel = mask > 0
        out[sel] = ((1 - alpha) * out[sel] + alpha * np.asarray(rgb)).astype(np.uint8)
        contours, _ = cv2.findContours(mask, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_SIMPLE)
        cv2.drawContours(out, contours, -1, rgb, thickness)

    if masks is not None:
        _shade(masks, color)
    if labels is not None:
        for k in np.unique(labels):
            if k:
                _shade(labels == k, PALETTE_RGB[(int(k) - 1) % len(PALETTE_RGB)])
    if boxes is not None:
        for jj, box in enumerate(np.asarray(boxes, dtype=float).reshape(-1, 4)):
            x1, y1, x2, y2 = box.astype(int)
            cv2.rectangle(out, (x1, y1), (x2, y2), color, thickness)
            if texts is not None:
                cv2.putText(out, str(texts[jj]), (x1, max(20, y1 - 8)),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.55, color, thickness, cv2.LINE_AA)
    if pixsize is not None and np.isfinite(pixsize):
        out = overlay_scale(out, pixsize)
    return out


def draw_yolo_detections(img, detection, thickness=2):
    """RGB copy of an image with YOLO boxes, class names and confidences."""
    out = to_rgb(img).copy()
    for ii, box in enumerate(detection['boxes']):
        color = PALETTE_RGB[int(detection['classes'][ii]) % len(PALETTE_RGB)]
        x1, y1, x2, y2 = np.asarray(box).astype(int)
        cv2.rectangle(out, (x1, y1), (x2, y2), color, thickness)
        cv2.putText(out, f"{detection['class_names'][ii]} {float(detection['confidences'][ii]):.2f}",
                    (x1, max(20, y1 - 8)), cv2.FONT_HERSHEY_SIMPLEX, 0.55, color,
                    thickness, cv2.LINE_AA)
    return out


def draw_microsam_particles(img, particles=None, alpha=0.25):
    """RGB copy with individual (possibly overlapping) PP mask outlines."""
    if not 0 <= alpha <= 1:
        raise ValueError('alpha must be between 0 and 1.')
    out = to_rgb(img).copy()
    for record in particles or []:
        if record['status'] != 'accepted':
            continue
        x1, y1, x2, y2 = record['crop_box']
        mask = record['mask']
        roi = out[y1:y2, x1:x2]
        color = PALETTE_RGB[1 + record['detection_index'] % (len(PALETTE_RGB) - 1)]
        roi[mask] = ((1 - alpha) * roi[mask] + alpha * np.asarray(color)).astype(np.uint8)
        contours, _ = cv2.findContours(mask.astype(np.uint8), cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
        cv2.drawContours(roi, contours, -1, color, 2)
    return out


def enhance_contrast(imgs, contrast: float = 1.0, brightness: int = 0):
    """
    Adjust contrast and brightness of uint8 images.
    contrast:   (0.0,  inf) with 1.0 leaving the contrast as is
    brightness: [-255, 255] with 0 leaving the brightness as is

    CHANGED: returns a new list; the input list is no longer modified in place.
    """
    brightness += int(round(255 * (1 - contrast) / 2))
    return [cv2.addWeighted(img, contrast, img, 0, brightness) for img in imgs]


def bbox2mask(bboxs, img_size):
    """Binary mask that is True inside each (x, y, w, h) box."""
    mask = np.zeros(img_size, dtype=np.uint8)
    for x, y, w, h in bboxs:
        mask[y:y + h, x:x + w] = 1
    return mask
