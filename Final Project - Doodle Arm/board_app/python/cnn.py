# Doodle Arm - the drawing classifier (a small CNN), run in plain numpy so the board needs no extra installs.
#
# Trained on the Mac (ME193/Final Project - Doodle Arm/train_cnn.py) on Google's Quick, Draw! doodles,
# 28x28 pixels, white lines on black. Weights live in doodle_cnn.npz next to this file.
#
# Network:  28x28 -> conv3x3(16) relu maxpool -> conv3x3(32) relu maxpool -> conv3x3(64) relu maxpool
#           -> dense 128 relu -> dense N classes -> softmax
import os

import cv2
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))


def _conv3x3_same(x, w, b):
    """x: (C, H, W), w: (O, C, 3, 3) -> (O, H, W). im2col + one matrix multiply."""
    C, H, W = x.shape
    p = np.pad(x, ((0, 0), (1, 1), (1, 1)))
    cols = np.empty((C, 3, 3, H, W), np.float32)
    for i in range(3):
        for j in range(3):
            cols[:, i, j] = p[:, i:i + H, j:j + W]
    out = w.reshape(w.shape[0], -1) @ cols.reshape(C * 9, H * W)
    return out.reshape(-1, H, W) + b[:, None, None]


def _maxpool2(x):
    C, H, W = x.shape
    H2, W2 = H // 2, W // 2
    return x[:, :H2 * 2, :W2 * 2].reshape(C, H2, 2, W2, 2).max(axis=(2, 4))


class DoodleCNN:
    def __init__(self, path=os.path.join(HERE, "doodle_cnn.npz")):
        d = np.load(path, allow_pickle=False)
        self.w = {k: d[k].astype(np.float32) for k in d.files if k != "classes"}
        self.classes = [str(c) for c in d["classes"]]

    def probs(self, img28):
        """img28: 28x28 float array, 0 = background, 1 = ink. Returns class probabilities."""
        x = img28.astype(np.float32)[None]
        for k in (1, 2, 3):
            x = _maxpool2(np.maximum(_conv3x3_same(x, self.w[f"c{k}.weight"], self.w[f"c{k}.bias"]), 0))
        x = x.reshape(-1)
        x = np.maximum(self.w["f1.weight"] @ x + self.w["f1.bias"], 0)
        z = self.w["f2.weight"] @ x + self.w["f2.bias"]
        e = np.exp(z - z.max())
        return e / e.sum()

    def top(self, img28, k=3):
        p = self.probs(img28)
        idx = np.argsort(p)[::-1][:k]
        return [(self.classes[i], float(p[i])) for i in idx]


def to_28(gray, dark_ink=True):
    """Any photo/crop of a drawing -> the 28x28 format Quick, Draw! uses (ink = 1, centered, scaled to fit).
    Returns None if there is (almost) no ink."""
    g = cv2.GaussianBlur(gray, (3, 3), 0)
    if dark_ink:                     # pen on white card: ink is dark
        ink = cv2.adaptiveThreshold(g, 255, cv2.ADAPTIVE_THRESH_MEAN_C, cv2.THRESH_BINARY_INV, 31, 12)
    else:
        _, ink = cv2.threshold(g, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    ink = cv2.morphologyEx(ink, cv2.MORPH_OPEN, np.ones((2, 2), np.uint8))
    ys, xs = np.nonzero(ink)
    if len(xs) < 30:
        return None
    x0, x1, y0, y1 = xs.min(), xs.max(), ys.min(), ys.max()
    crop = ink[y0:y1 + 1, x0:x1 + 1]
    # thicken lines so they survive shrinking (Quick, Draw! lines are ~1-2 px wide at 28x28)
    side = max(crop.shape)
    k = max(1, side // 40)
    crop = cv2.dilate(crop, np.ones((k, k), np.uint8))
    sq = np.zeros((side + 2, side + 2), np.uint8)
    oy, ox = (side + 2 - crop.shape[0]) // 2, (side + 2 - crop.shape[1]) // 2
    sq[oy:oy + crop.shape[0], ox:ox + crop.shape[1]] = crop
    small = cv2.resize(sq, (24, 24), interpolation=cv2.INTER_AREA)
    out = np.zeros((28, 28), np.float32)
    out[2:26, 2:26] = small / 255.0
    return np.clip(out * 1.5, 0, 1)


def render_path(points, size=256, width=None):
    """A drawing path (list of (x, y) in any units) -> 28x28 image, the way the robot's line would look."""
    pts = np.array(points, float)
    pts -= pts.min(0)
    s = (size - 1) / max(pts.max(), 1e-6)
    canvas = np.zeros((size, size), np.uint8)
    p = (pts * s).astype(np.int32)
    cv2.polylines(canvas, [p.reshape(-1, 1, 2)], False, 255, width or max(2, size // 40))
    return to_28(canvas, dark_ink=False)
