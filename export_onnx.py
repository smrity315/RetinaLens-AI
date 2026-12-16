"""
Convert the trained PyTorch checkpoint to ONNX for lightweight deployment.

Run once on a machine that has PyTorch installed:

    python export_onnx.py
    python export_onnx.py --pth "D:\\ML TRAINING\\models\\final\\dr_classifier_efficientnet_b3_300_FINAL.pth"

Creates in backend/models/:
    dr_classifier_b3.onnx     model with two outputs: logits [1,5] and last-conv features [1,1536,10,10]
    dr_classifier_b3.json     image size, preprocessing mode, screening thresholds, classifier weights

The script stops with an error if ONNX Runtime does not reproduce the PyTorch outputs.
"""
import argparse
import json
import os

import numpy as np
import torch
import torch.nn as nn
from torchvision import models

HERE = os.path.dirname(os.path.abspath(__file__))
DEFAULT_PTH = os.path.join(HERE, "models", "dr_classifier_efficientnet_b3_300_FINAL.pth")
OUT_ONNX = os.path.join(HERE, "models", "dr_classifier_b3.onnx")
OUT_META = os.path.join(HERE, "models", "dr_classifier_b3.json")


class WithFeatures(nn.Module):
    """Same computation as torchvision EfficientNet.forward, also returning the last conv features."""

    def __init__(self, net):
        super().__init__()
        self.net = net

    def forward(self, x):
        feats = self.net.features(x)
        pooled = torch.flatten(self.net.avgpool(feats), 1)
        return self.net.classifier(pooled), feats


def load_checkpoint(path):
    try:
        return torch.load(path, map_location="cpu", weights_only=True)
    except Exception:
        return torch.load(path, map_location="cpu", weights_only=False)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pth", default=DEFAULT_PTH)
    args = ap.parse_args()

    ckpt = load_checkpoint(args.pth)
    name = ckpt.get("model_name", "b3")
    net = models.efficientnet_b3(weights=None) if name == "b3" else models.efficientnet_b0(weights=None)
    net.classifier = nn.Sequential(nn.Dropout(0.3), nn.Linear(net.classifier[1].in_features, 5))
    net.load_state_dict(ckpt["state_dict"])
    net.eval()
    wrapped = WithFeatures(net).eval()

    img_size = int(ckpt.get("img_size", 300))
    dummy = torch.randn(1, 3, img_size, img_size)
    with torch.no_grad():
        ref_logits, ref_feats = wrapped(dummy)
        assert torch.allclose(ref_logits, net(dummy), atol=1e-6), "wrapper differs from model.forward"

    export_kwargs = dict(input_names=["input"], output_names=["logits", "features"], opset_version=17)
    try:
        torch.onnx.export(wrapped, (dummy,), OUT_ONNX, dynamo=False, **export_kwargs)
    except TypeError:  # older PyTorch without the dynamo flag
        torch.onnx.export(wrapped, (dummy,), OUT_ONNX, **export_kwargs)

    thresholds = ckpt.get("thresholds")
    meta = {
        "model_name": name,
        "img_size": img_size,
        "ben_graham_mode": ckpt.get("ben_graham_mode", "all"),
        "thresholds": None if thresholds is None else [float(t) for t in thresholds],
        "classifier_weight": net.classifier[1].weight.detach().cpu().numpy().astype(float).tolist(),
        "source_checkpoint": os.path.basename(args.pth),
        "best_epoch": str(ckpt.get("epoch", "")),
    }
    with open(OUT_META, "w") as f:
        json.dump(meta, f)

    # Verify with ONNX Runtime on several random inputs.
    # Probabilities are compared directly; features are compared relative to their size
    # (trained-model activations can be large, so tiny float32 rounding shows up in absolute terms).
    import onnxruntime as ort

    sess = ort.InferenceSession(OUT_ONNX, providers=["CPUExecutionProvider"])
    prob_diff, feat_rel, same_grade = 0.0, 0.0, True
    for seed in range(5):
        x = torch.randn(1, 3, img_size, img_size, generator=torch.Generator().manual_seed(seed))
        with torch.no_grad():
            pl, pf = wrapped(x)
        ol, of = sess.run(None, {"input": x.numpy()})
        p_t = torch.softmax(pl, 1).numpy()
        p_o = np.exp(ol - ol.max()) / np.exp(ol - ol.max()).sum()
        prob_diff = max(prob_diff, float(np.abs(p_t - p_o).max()))
        feat_rel = max(feat_rel, float(np.abs(pf.numpy() - of).max() / (np.abs(pf.numpy()).max() + 1e-12)))
        same_grade &= int(p_t.argmax()) == int(p_o.argmax())
    print(f"PyTorch vs ONNX Runtime: max probability difference {prob_diff:.2e} | "
          f"max relative feature difference {feat_rel:.2e} | same grade on all checks: {same_grade}")
    if prob_diff > 1e-3 or feat_rel > 1e-3 or not same_grade:
        raise SystemExit("ONNX output does not match PyTorch - do not deploy this file.")

    print(f"Saved {OUT_ONNX} ({os.path.getsize(OUT_ONNX) / 1e6:.1f} MB)")
    print(f"Saved {OUT_META}")
    print(f"Thresholds: {meta['thresholds']} | Ben Graham mode: {meta['ben_graham_mode']}")


if __name__ == "__main__":
    main()
