"""
Build the Doodle Arm shape library: one continuous pen line per thing it can draw.

For each class, take real people's Quick, Draw! doodles with few strokes, join the strokes into ONE line
(nearest stroke next, flipping strokes when that's shorter), and keep the one whose single-line version
the CNN still recognizes best (and that needs little extra "joining" line). "heart" is not a Quick, Draw!
class, so it's a hand-made curve.

Run (Mac terminal, from the ME193 folder), after train_cnn.py:
    le-venv/bin/python "Final Project - Doodle Arm/make_shapes.py"
Writes ArduinoApps/doodle-arm/python/shapes.json and shapes_preview.png (all shapes in their drawing areas).
"""
import json
import math
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
APP_PY = os.path.expanduser("~/Documents/GitHub/ArduinoApps/doodle-arm/python")
sys.path.insert(0, APP_PY)
import arm  # noqa: E402

CLASSES = ["apple", "cat", "cloud", "dog", "envelope", "fish", "flower", "house", "ice cream",
           "lightning", "moon", "mountain", "smiley face", "star", "sun", "tree", "umbrella"]
MAX_STROKES = {"cat": 6, "dog": 6, "smiley face": 5, "flower": 6, "sun": 9, "umbrella": 4, "tree": 4}
CANDIDATES = 120


def join_strokes(strokes):
    """strokes: list of [(x, y), ...]. Greedy: start with the first stroke, then repeatedly add the
    stroke (forwards or backwards) whose start is nearest the current pen position."""
    left = [list(s) for s in strokes]
    path = left.pop(0)
    jump = 0.0
    while left:
        best = None
        for i, s in enumerate(left):
            for rev in (False, True):
                p = s[::-1] if rev else s
                d = math.dist(path[-1], p[0])
                if best is None or d < best[0]:
                    best = (d, i, p)
        d, i, p = best
        jump += d
        path += p
        left.pop(i)
    return path, jump


def length(path):
    return sum(math.dist(a, b) for a, b in zip(path, path[1:]))


def heart():
    pts = []
    for k in range(0, 121):
        t = 2 * math.pi * k / 120
        x = 16 * math.sin(t) ** 3
        y = -(13 * math.cos(t) - 5 * math.cos(2 * t) - 2 * math.cos(3 * t) - math.cos(4 * t))
        pts.append((x, y))
    return pts


def main():
    cnn = None
    try:
        from cnn import DoodleCNN, render_path
        cnn = DoodleCNN()
        print("Using the CNN to pick the most recognizable single-line version of each class")
    except Exception as e:
        print("No CNN yet, picking by fewest strokes / least joining line only:", e)

    shapes, report = {}, {}
    for c in CLASSES:
        cands = []
        with open(os.path.join(HERE, "data", "strokes", f"{c}.ndjson")) as f:
            for line in f:
                try:
                    d = json.loads(line)
                except json.JSONDecodeError:
                    break                              # the range download cuts the last line
                if not d.get("recognized"):
                    continue
                strokes = [list(zip(s[0], s[1])) for s in d["drawing"]]
                if len(strokes) > MAX_STROKES.get(c, 3) or sum(len(s) for s in strokes) < 6:
                    continue
                path, jump = join_strokes(strokes)
                ink = length(path) - jump
                cands.append((jump / max(ink, 1), path))
                if len(cands) >= CANDIDATES * 4:
                    break
        cands.sort(key=lambda t: t[0])
        cands = cands[:CANDIDATES]
        best = None
        for jr, path in cands:
            score = -jr
            p = None
            if cnn is not None:
                img = render_path(path)
                probs = dict(cnn.top(img, k=len(cnn.classes)))
                p = probs.get(c, 0.0)
                score = p - 0.5 * jr
            try:
                arm.plan_motion(path)                  # must be drawable inside the safe area
            except ValueError:
                continue
            score -= arm.stem_length(path) / 60.0      # prefer drawings that start near the top
            if best is None or score > best[0]:
                best = (score, path, jr, p)
        _, path, jr, p = best
        shapes[c] = [[round(x, 1), round(y, 1)] for x, y in path]
        report[c] = {"points": len(path), "joining_line_ratio": round(jr, 2),
                     "cnn_prob_single_line": None if p is None else round(p, 2),
                     "draw_seconds": round(len(arm.plan_motion(path)[0]) / arm.RATE, 1)}
        print(f"{c:12s} {report[c]}")
    shapes["heart"] = [[round(x, 2), round(y, 2)] for x, y in heart()]
    report["heart"] = {"points": len(shapes["heart"]), "draw_seconds": round(len(arm.plan_motion(shapes["heart"])[0]) / arm.RATE, 1)}
    json.dump(shapes, open(os.path.join(APP_PY, "shapes.json"), "w"), separators=(",", ":"))
    json.dump(report, open(os.path.join(HERE, "shapes_report.json"), "w"), indent=1)
    preview(shapes)


def preview(shapes):
    """All shapes as the robot would draw them (stem included), 6 per row."""
    import cv2
    s = 3                                   # px per mm
    x0, y0, x1, y1 = arm.AREA
    W, H = int((x1 - x0 + 20) * s), int((y1 - arm.PARK[1] + 20) * s)
    tiles = []
    for name, pts in shapes.items():
        img = np.full((H, W, 3), 255, np.uint8)
        _, mm = arm.plan_motion(pts)
        to_px = lambda p: (int((p[0] - x0 + 10) * s), int((p[1] - arm.PARK[1] + 10) * s))
        cv2.rectangle(img, to_px((x0, y0)), to_px((x1, y1)), (230, 180, 230), 1)
        cv2.polylines(img, [np.array([to_px(p) for p in mm], np.int32)], False, (40, 40, 40), 2)
        cv2.circle(img, to_px(arm.PARK), 4, (0, 0, 255), -1)
        cv2.putText(img, name, (5, H - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (200, 0, 0), 2)
        tiles.append(img)
    while len(tiles) % 6:
        tiles.append(np.full_like(tiles[0], 255))
    rows = [np.hstack(tiles[i:i + 6]) for i in range(0, len(tiles), 6)]
    out = os.path.join(HERE, "shapes_preview.png")
    cv2.imwrite(out, np.vstack(rows))
    print("preview:", out)


if __name__ == "__main__":
    main()
