"""
FUNDUS AI - Inference engine for the EfficientNet-B3 DR classifier (ONNX Runtime).

The model was trained in PyTorch and exported with `export_onnx.py`; ONNX Runtime
reproduces the PyTorch outputs while using far less memory, so the app fits on
small free servers.

The preprocessing here is an exact copy of the full training pipeline:

  Stage 1 - Notebook 01 (how the APTOS "processed" images were made, OpenCV):
    crop black border (grey > 10) -> pad to square -> CLAHE on LAB lightness
    (clip 2.0, 8x8 tiles) -> resize 300x300 (INTER_AREA)

  Stage 2 - Notebook 02 v3 training cache + eval transform:
    crop to fundus -> pad to square -> resize to 345px -> Ben Graham filter
    -> resize to 300px -> ImageNet normalisation

Any change to these steps changes the model's predictions.
"""
import json
import logging
import os
import threading
from typing import Any, Dict, Optional

import numpy as np
from PIL import Image, ImageFilter

from gradcam import gradcam_plus_plus

logger = logging.getLogger("fundus_ai.inference")

DR_CLASSES = [
    "No DR",
    "Mild DR",
    "Moderate DR",
    "Severe DR",
    "Proliferative DR",
]

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODELS_DIR = os.path.join(BASE_DIR, "models")
MODEL_FILENAME = os.getenv("MODEL_FILENAME", "dr_classifier_b3.onnx")
MODEL_PATH = os.path.join(MODELS_DIR, MODEL_FILENAME)
META_PATH = os.path.splitext(MODEL_PATH)[0] + ".json"

IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)

# Locked APTOS 2019 test-set results of the final model (research reference only)
MODEL_INFO = {
    "name": "EfficientNet-B3, 300x300, APTOS 2019 + DDR Severe/PDR",
    "file": MODEL_FILENAME,
    "test_accuracy": 0.8306,
    "test_qwk": 0.9116,
    "test_macro_f1": 0.6617,
    "referral_sensitivity": 0.934,
    "referral_specificity": 0.917,
}


# ---------------- Stage 1: Notebook 01 preprocessing (copied verbatim) ----------------
NB1_IMAGE_SIZE = 300


def nb1_crop_and_pad_fundus(image: np.ndarray, threshold: int = 10) -> np.ndarray:
    import cv2

    mask = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY) > threshold
    # Same bounding box as the notebook's np.column_stack(np.where(mask)).min/max,
    # without building a coordinate list for every pixel (saves ~200 MB on large photos)
    rows = np.flatnonzero(mask.any(axis=1))
    if rows.size == 0:
        return image
    cols = np.flatnonzero(mask.any(axis=0))
    del mask
    y_min, y_max = rows[0], rows[-1]
    x_min, x_max = cols[0], cols[-1]
    cropped = image[y_min:y_max + 1, x_min:x_max + 1]
    h, w = cropped.shape[:2]
    size = max(h, w)
    square = np.zeros((size, size, 3), dtype=np.uint8)
    y_offset = (size - h) // 2
    x_offset = (size - w) // 2
    square[y_offset:y_offset + h, x_offset:x_offset + w] = cropped
    return square


def nb1_apply_clahe(image: np.ndarray) -> np.ndarray:
    import cv2

    lab = cv2.cvtColor(image, cv2.COLOR_RGB2LAB)
    l_channel, a_channel, b_channel = cv2.split(lab)
    del lab
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    l_channel = clahe.apply(l_channel)
    merged = cv2.merge([l_channel, a_channel, b_channel])
    del l_channel, a_channel, b_channel
    return cv2.cvtColor(merged, cv2.COLOR_LAB2RGB)


def nb1_preprocess(pil_image: Image.Image) -> Image.Image:
    """Raw fundus photo -> image identical to aptos2019/processed/*.png."""
    import cv2

    # Intermediates are released as soon as possible: large photos (e.g. 4288x2848)
    # must fit on 512 MB servers. The computation is unchanged.
    rgb = np.ascontiguousarray(np.asarray(pil_image, dtype=np.uint8))
    pil_image.close()  # the caller does not use the raw image afterwards
    square = nb1_crop_and_pad_fundus(rgb)
    del rgb
    enhanced = nb1_apply_clahe(square)
    del square
    out = cv2.resize(enhanced, (NB1_IMAGE_SIZE, NB1_IMAGE_SIZE), interpolation=cv2.INTER_AREA)
    del enhanced
    return Image.fromarray(out)


# ---------------- Stage 2: Notebook 02 training cache + eval transform ----------------
def crop_fundus(img: Image.Image, tol: int = 7) -> Image.Image:
    arr = np.asarray(img)
    mask = arr.mean(axis=2) > tol
    if mask.sum() < 0.05 * mask.size:
        return img
    rows = np.where(mask.any(axis=1))[0]
    cols = np.where(mask.any(axis=0))[0]
    return img.crop((cols[0], rows[0], cols[-1] + 1, rows[-1] + 1))


def pad_square(img: Image.Image) -> Image.Image:
    w, h = img.size
    side = max(w, h)
    canvas = Image.new("RGB", (side, side), (0, 0, 0))
    canvas.paste(img, ((side - w) // 2, (side - h) // 2))
    return canvas


def ben_graham(img: Image.Image, size: int) -> Image.Image:
    blur = img.filter(ImageFilter.GaussianBlur(radius=size / 30))
    out = 4 * np.asarray(img, np.float32) - 4 * np.asarray(blur, np.float32) + 128
    return Image.fromarray(np.clip(out, 0, 255).astype(np.uint8))


class DRInferenceEngine:
    """Loads the ONNX model and runs prediction + Grad-CAM++ for one image."""

    def __init__(self):
        self.session = None
        self.is_loaded = False
        self.load_error: Optional[str] = None
        self.img_size = 300
        self.cache_size = int(300 * 1.15)
        self.ben_graham_mode = "all"
        self.thresholds: Optional[np.ndarray] = None
        self.classifier_weight: Optional[np.ndarray] = None
        self._lock = threading.Lock()
        self._try_load_model()

    # ---------------- Loading ----------------
    def _try_load_model(self) -> bool:
        missing = [p for p in (MODEL_PATH, META_PATH) if not os.path.exists(p)]
        if missing:
            self.is_loaded = False
            self.load_error = (
                "Missing model file(s) in backend/models/: "
                + ", ".join(os.path.basename(p) for p in missing)
                + ". Create them with 'python export_onnx.py' (see README)."
            )
            return False
        try:
            import onnxruntime as ort

            opts = ort.SessionOptions()
            # Keep memory flat on small (512 MB) servers: no growing arena between requests
            opts.enable_cpu_mem_arena = False
            opts.enable_mem_pattern = False
            threads = int(os.getenv("ORT_THREADS", "0"))  # 0 = let ONNX Runtime decide
            if threads > 0:
                opts.intra_op_num_threads = threads
                opts.inter_op_num_threads = 1
            self.session = ort.InferenceSession(MODEL_PATH, sess_options=opts,
                                                providers=["CPUExecutionProvider"])
            with open(META_PATH) as f:
                meta = json.load(f)
            self.img_size = int(meta.get("img_size", 300))
            self.cache_size = int(self.img_size * 1.15)
            self.ben_graham_mode = meta.get("ben_graham_mode", "all")
            thr = meta.get("thresholds")
            self.thresholds = np.array(thr, dtype=np.float64) if thr is not None else None
            self.classifier_weight = np.array(meta["classifier_weight"], dtype=np.float32)  # [5, C]
            self.is_loaded = True
            self.load_error = None
            logger.info(
                "Loaded %s | img %d | Ben Graham '%s' | thresholds %s",
                MODEL_FILENAME, self.img_size, self.ben_graham_mode,
                None if self.thresholds is None else np.round(self.thresholds, 3).tolist(),
            )
            return True
        except Exception as e:
            self.is_loaded = False
            self.load_error = f"Error loading model: {str(e)}"
            logger.error(self.load_error)
            return False

    def reload_if_needed(self) -> bool:
        """Hot-load if the model files were placed while the server is running."""
        if not self.is_loaded:
            return self._try_load_model()
        return True

    # ---------------- Preprocessing ----------------
    def prepare(self, pil_image: Image.Image):
        """Returns (input array [1,3,H,W] float32, display RGB uint8 [H,W,3], fundus mask [H,W])."""
        if pil_image.mode != "RGB":
            pil_image = pil_image.convert("RGB")
        # Stage 1 (Notebook 01). Raw fundus photos are never 300x300; a 300x300 upload is
        # treated as an already-processed APTOS image so CLAHE is not applied twice.
        if pil_image.size != (NB1_IMAGE_SIZE, NB1_IMAGE_SIZE):
            pil_image = nb1_preprocess(pil_image)
        # Stage 2 (Notebook 02 training cache + eval transform)
        base = pad_square(crop_fundus(pil_image))
        model_img = base.resize((self.cache_size, self.cache_size), Image.BICUBIC)
        if self.ben_graham_mode == "all":
            model_img = ben_graham(model_img, self.cache_size)
        # torchvision Resize(img_size) + CenterCrop(img_size) on a square PIL image
        # == PIL bilinear resize to (img_size, img_size)
        model_img = model_img.resize((self.img_size, self.img_size), Image.BILINEAR)
        arr = (np.asarray(model_img, dtype=np.float32) / 255.0 - IMAGENET_MEAN) / IMAGENET_STD
        x = np.ascontiguousarray(arr.transpose(2, 0, 1)[None], dtype=np.float32)

        display = np.asarray(base.resize((self.img_size, self.img_size), Image.BICUBIC), dtype=np.uint8)
        mask = display.mean(axis=2) > 10
        return x, display, mask

    # ---------------- Prediction ----------------
    def analyze(self, pil_image: Image.Image, with_cam: bool = True) -> Dict[str, Any]:
        if not self.is_loaded and not self.reload_if_needed():
            raise RuntimeError(self.load_error)

        x, display, mask = self.prepare(pil_image)
        with self._lock:
            logits, feats = self.session.run(None, {"input": x})
        logits = logits[0].astype(np.float64)
        probs = np.exp(logits - logits.max())
        probs = probs / probs.sum()
        predicted = int(probs.argmax())

        cam = None
        if with_cam:
            try:
                # EfficientNet head: global average pool -> dropout (identity at inference) -> linear,
                # so d(logit_c)/d(feature_k at any position) = W[c, k] / (h * w), exactly.
                h, w = feats.shape[2], feats.shape[3]
                grads = np.broadcast_to(
                    (self.classifier_weight[predicted] / (h * w))[:, None, None], feats[0].shape
                )
                cam = gradcam_plus_plus(feats[0].astype(np.float32), grads.astype(np.float32),
                                        out_size=(self.img_size, self.img_size))
            except Exception as e:
                logger.warning("Grad-CAM++ failed: %s", e)

        expected_grade = float(probs @ np.arange(5))
        if self.thresholds is not None:
            screening_grade = int(np.digitize(expected_grade, self.thresholds))
            rule = "expected grade with validation-tuned ordinal thresholds"
        else:
            screening_grade = predicted
            rule = "argmax grade"

        return {
            "predicted_class": predicted,
            "grade": DR_CLASSES[predicted],
            "confidence": round(float(probs[predicted]), 4),
            "class_probabilities": {DR_CLASSES[i]: round(float(probs[i]), 4) for i in range(5)},
            "screening": {
                "refer": screening_grade >= 2,
                "screening_grade": screening_grade,
                "screening_grade_name": DR_CLASSES[screening_grade],
                "expected_grade": round(expected_grade, 3),
                "rule": f"Refer if screening grade >= Moderate DR ({rule})",
            },
            "_cam": cam,
            "_display": display,
            "_mask": mask,
        }


# Global singleton instance
engine = DRInferenceEngine()
