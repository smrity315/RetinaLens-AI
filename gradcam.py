"""
FUNDUS AI - Grad-CAM++ (NumPy) for the EfficientNet-B3 classifier.

The map is computed on the last convolutional block (1536 channels, 10x10 for a 300px
input), upsampled, masked to the fundus and blended so that colour strength follows
attention (low-attention areas keep the retina visible).

Grad-CAM++ highlights image regions that contributed most strongly to the prediction.
It is qualitative interpretability, not lesion-level detection.
"""
import base64
import io

import numpy as np
from PIL import Image


def gradcam_plus_plus(acts: np.ndarray, grads: np.ndarray, out_size) -> np.ndarray:
    """acts, grads: [C, h, w] -> heatmap [H, W] (unnormalised, >= 0)."""
    import cv2

    g2, g3 = grads ** 2, grads ** 3
    sum_a = acts.sum(axis=(1, 2), keepdims=True)
    denom = 2 * g2 + sum_a * g3 + 1e-7
    alpha = np.where(grads != 0, g2 / denom, 0.0)
    weights = (alpha * np.maximum(grads, 0)).sum(axis=(1, 2), keepdims=True)
    cam = np.maximum((weights * acts).sum(axis=0), 0).astype(np.float32)
    # Bilinear upsampling with half-pixel centres (same as torch interpolate, align_corners=False)
    return cv2.resize(cam, (int(out_size[1]), int(out_size[0])), interpolation=cv2.INTER_LINEAR)


def _jet(x: np.ndarray) -> np.ndarray:
    """Jet colormap for values in [0, 1] -> RGB floats in [0, 1]."""
    r = np.clip(1.5 - np.abs(4 * x - 3), 0, 1)
    g = np.clip(1.5 - np.abs(4 * x - 2), 0, 1)
    b = np.clip(1.5 - np.abs(4 * x - 1), 0, 1)
    return np.stack([r, g, b], axis=-1)


def render_overlay_data_uri(display: np.ndarray, cam: np.ndarray, mask: np.ndarray, alpha: float = 0.6) -> str:
    cam = cam * mask
    if cam.max() > 0:
        cam = cam / cam.max()
    img = display.astype(np.float32) / 255.0
    a = (alpha * cam)[..., None]
    out = np.clip((1 - a) * img + a * _jet(cam), 0, 1)

    buf = io.BytesIO()
    Image.fromarray((out * 255).astype(np.uint8)).save(buf, format="PNG")
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode("utf-8")
