"""
Train the Doodle Arm drawing classifier (small CNN) on Quick, Draw! doodles.

Run (Mac terminal, from the ME193 folder):
    le-venv/bin/python "Final Project - Doodle Arm/train_cnn.py"
Needs the data first:  "Final Project - Doodle Arm/data/fetch.sh"

Writes the weights to ArduinoApps/doodle-arm/python/doodle_cnn.npz (the board runs them in numpy,
see cnn.py there) and prints test accuracy + the most-confused pairs. Results also go to
cnn_results.json for the writeup.
"""
import json
import os
import sys
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

HERE = os.path.dirname(os.path.abspath(__file__))
APP_PY = os.path.expanduser("~/Documents/GitHub/ArduinoApps/doodle-arm/python")
sys.path.insert(0, APP_PY)

CLASSES = ["apple", "cat", "cloud", "dog", "envelope", "fish", "flower", "house", "ice cream",
           "lightning", "moon", "mountain", "smiley face", "star", "sun", "tree", "umbrella"]
PER_CLASS = 15000
EPOCHS = 6
torch.manual_seed(0)
np.random.seed(0)


def load():
    X, y = [], []
    for i, c in enumerate(CLASSES):
        raw = open(os.path.join(HERE, "data", "bitmap", f"{c}.part"), "rb").read()
        hlen = int.from_bytes(raw[8:10], "little")
        data = np.frombuffer(raw[10 + hlen:], np.uint8)
        n = min(PER_CLASS, len(data) // 784)
        X.append(data[:n * 784].reshape(n, 28, 28))
        y.append(np.full(n, i))
    return np.concatenate(X), np.concatenate(y)


class Net(nn.Module):
    def __init__(self, n):
        super().__init__()
        self.c1 = nn.Conv2d(1, 16, 3, padding=1)
        self.c2 = nn.Conv2d(16, 32, 3, padding=1)
        self.c3 = nn.Conv2d(32, 64, 3, padding=1)
        self.f1 = nn.Linear(64 * 3 * 3, 128)
        self.f2 = nn.Linear(128, n)
        self.drop = nn.Dropout(0.3)

    def forward(self, x):
        for c in (self.c1, self.c2, self.c3):
            x = F.max_pool2d(F.relu(c(x)), 2)
        return self.f2(self.drop(F.relu(self.f1(x.flatten(1)))))


def augment(xb):
    """Random small rotation / scale / shift, and random line thickness, so photos of the robot's
    pen lines (a bit thicker or thinner, never perfectly centered) still look familiar."""
    n = xb.shape[0]
    ang = (torch.rand(n) - 0.5) * 0.35                      # +-10 degrees
    sc = 1 + (torch.rand(n) - 0.5) * 0.3                     # 0.85 .. 1.15
    tx, ty = (torch.rand(n) - 0.5) * 0.2, (torch.rand(n) - 0.5) * 0.2
    cos, sin = torch.cos(ang) * sc, torch.sin(ang) * sc
    theta = torch.stack([torch.stack([cos, -sin, tx], 1), torch.stack([sin, cos, ty], 1)], 1)
    grid = F.affine_grid(theta, xb.shape, align_corners=False)
    xb = F.grid_sample(xb, grid, align_corners=False)
    thick = torch.rand(n) < 0.3
    if thick.any():
        xb[thick] = F.max_pool2d(xb[thick], 3, 1, 1)           # thicker lines
    return xb


def main():
    t0 = time.time()
    X, y = load()
    print(f"{len(X)} drawings, {len(CLASSES)} classes, loaded in {time.time() - t0:.0f} s", flush=True)
    idx = np.random.permutation(len(X))
    n_test = n_val = len(X) // 10
    te, va, tr = idx[:n_test], idx[n_test:n_test + n_val], idx[n_test + n_val:]
    Xt = torch.tensor(X, dtype=torch.float32).unsqueeze(1) / 255.0
    yt = torch.tensor(y)
    net = Net(len(CLASSES))
    opt = torch.optim.Adam(net.parameters(), 2e-3)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, EPOCHS)

    def accuracy(ids):
        net.eval()
        with torch.no_grad():
            pred = torch.cat([net(Xt[ids[i:i + 4096]]).argmax(1) for i in range(0, len(ids), 4096)])
        return (pred == yt[ids]).float().mean().item(), pred

    for ep in range(EPOCHS):
        net.train()
        perm = np.random.permutation(tr)
        for i in range(0, len(perm), 256):
            b = perm[i:i + 256]
            loss = F.cross_entropy(net(augment(Xt[b])), yt[b])
            opt.zero_grad()
            loss.backward()
            opt.step()
        sched.step()
        print(f"epoch {ep + 1}: loss {loss.item():.3f}  val acc {accuracy(va)[0]:.3f}  ({time.time() - t0:.0f} s)", flush=True)

    acc, pred = accuracy(te)
    conf = np.zeros((len(CLASSES), len(CLASSES)), int)
    for a, b in zip(yt[te].numpy(), pred.numpy()):
        conf[a, b] += 1
    per_class = {c: round(conf[i, i] / conf[i].sum(), 3) for i, c in enumerate(CLASSES)}
    pairs = sorted(((conf[i, j], CLASSES[i], CLASSES[j]) for i in range(len(CLASSES))
                    for j in range(len(CLASSES)) if i != j), reverse=True)[:6]
    print(f"\nTEST accuracy {acc:.3f} on {len(te)} drawings it never saw")
    print("per class:", per_class)
    print("most confused (true -> predicted):", [(a, b, int(n)) for n, a, b in pairs])

    sd = {k: v.detach().numpy() for k, v in net.state_dict().items()}
    out = os.path.join(APP_PY, "doodle_cnn.npz")
    np.savez_compressed(out, classes=np.array(CLASSES), **sd)
    print("saved", out, f"({os.path.getsize(out) / 1024:.0f} KB)")

    # check the numpy version on the board gives the same answers as PyTorch
    from cnn import DoodleCNN
    m = DoodleCNN(out)
    net.eval()
    sample = te[:200]
    with torch.no_grad():
        tp = net(Xt[sample]).argmax(1).numpy()
    npred = np.array([np.argmax(m.probs(X[i] / 255.0)) for i in sample])
    t = time.time()
    for i in sample[:50]:
        m.probs(X[i] / 255.0)
    print(f"numpy vs torch agree on {np.mean(tp == npred):.1%} of 200; numpy inference {(time.time() - t) / 50 * 1000:.1f} ms each on the Mac")

    json.dump({"test_accuracy": round(acc, 4), "n_test": len(te), "n_train": len(tr), "classes": CLASSES,
               "per_class": per_class, "confused": [(a, b, int(n)) for n, a, b in pairs],
               "epochs": EPOCHS, "params": int(sum(p.numel() for p in net.parameters()))},
              open(os.path.join(HERE, "cnn_results.json"), "w"), indent=1)


if __name__ == "__main__":
    main()
