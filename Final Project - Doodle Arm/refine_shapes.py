"""
Refine the Doodle Arm shape library (run after make_shapes.py; Mac terminal, ME193 folder):
    python3 "Final Project - Doodle Arm/refine_shapes.py"

- reads  ArduinoApps/doodle-arm/python/shapes_raw.json   (make_shapes.py output, kept as a backup)
- drops shapes Mia didn't like (smiley face)
- adds simple hand-made one-line shapes (circle, square, triangle, ...)
- rounds every corner (Chaikin corner cutting), so the arm doesn't have to snap around sharp turns
- writes ArduinoApps/doodle-arm/python/shapes.json and shape_reference.png (what each one should look like)

Every shape is ONE continuous line (the pen never lifts). Coordinates are like an image: x right, y down;
the arm scales and centers them, so units don't matter.
"""
import json
import math
import os
import sys

APP_PY = os.path.expanduser("~/Documents/GitHub/ArduinoApps/doodle-arm/python")
HERE = os.path.dirname(os.path.abspath(__file__))
DROP = {"smiley face"}
SMOOTH_PASSES = 3          # each pass cuts every corner; 2 = clearly rounded but still recognizable


def arc(cx, cy, rx, ry, a0, a1, n=24):
    """Points on an ellipse from angle a0 to a1 (degrees; 0 = right, 90 = DOWN since y points down)."""
    return [(cx + rx * math.cos(math.radians(a0 + (a1 - a0) * k / n)),
             cy + ry * math.sin(math.radians(a0 + (a1 - a0) * k / n))) for k in range(n + 1)]


def new_shapes():
    s = {}
    s["circle"] = arc(0, 0, 1, 1, -90, 270, 48)
    s["square"] = [(0, 0), (1, 0), (1, 1), (0, 1), (0, 0)]
    s["triangle"] = [(0.5, 0), (1, 0.87), (0, 0.87), (0.5, 0)]
    s["diamond"] = [(0.5, 0), (0.85, 0.6), (0.5, 1.2), (0.15, 0.6), (0.5, 0)]
    spiral = []
    for k in range(121):                       # 2.5 turns from the middle out, ending at the TOP (a start point)
        a = -math.pi / 2 + 2.5 * 2 * math.pi * (k / 120 - 1)
        r = 0.08 + 0.92 * k / 120
        spiral.append((r * math.cos(a), r * math.sin(a)))
    s["spiral"] = spiral[::-1]                 # start at the outer top end
    s["wave"] = [(x / 20, -0.35 * math.cos(x / 20 * 2 * math.pi)) for x in range(61)]   # crest to crest
    s["boat"] = [(0.5, 0.0), (0.88, 0.52), (0.5, 0.52), (0.5, 0.62), (1.0, 0.62), (0.82, 0.88),
                 (0.18, 0.88), (0.0, 0.62), (0.5, 0.62)]                                   # mast top first
    balloon = arc(0.5, 0.36, 0.32, 0.36, 90, 450, 40)          # from the bottom, all the way round
    string = [(0.5 + 0.06 * math.sin(k / 10 * 2 * math.pi), 0.72 + 0.6 * k / 20) for k in range(21)]
    s["balloon"] = balloon + [(0.46, 0.76), (0.54, 0.76), (0.5, 0.72)] + string
    right = [(0.5 + 0.32 * math.sin(math.pi * k / 20), k / 20) for k in range(21)]      # top tip -> bottom tip
    left = [(0.5 - 0.32 * math.sin(math.pi * k / 20), 1 - k / 20) for k in range(21)]   # bottom tip -> top tip
    s["leaf"] = [(0.5, -0.25), (0.5, 0.0)] + right[1:] + left[1:] + [(0.5, 0.75)]       # stem down, outline, vein
    cap = arc(0.5, 0.5, 0.5, 0.45, 180, 360, 24)                # dome from left to right
    s["mushroom"] = cap + [(0.66, 0.5), (0.68, 0.95), (0.32, 0.95), (0.34, 0.5), (0.0, 0.5)]
    # cat: the Quick, Draw! cat was lopsided (one huge ear), so a symmetric head with two pointy ears
    jaw = arc(0.5, 0.55, 0.5, 0.42, 0, 180, 30)                  # right cheek, round chin, left cheek
    s["cat"] = [(0.12, 0.0), (0.36, 0.22), (0.64, 0.22), (0.88, 0.0), (1.0, 0.55)] + jaw + [(0.12, 0.0)]
    return s


def chaikin(pts, closed, passes=SMOOTH_PASSES):
    for _ in range(passes):
        out = [] if closed else [pts[0]]
        seq = pts if closed else pts
        n = len(seq) - 1
        for i in range(n):
            (x0, y0), (x1, y1) = seq[i], seq[i + 1]
            out.append((0.75 * x0 + 0.25 * x1, 0.75 * y0 + 0.25 * y1))
            out.append((0.25 * x0 + 0.75 * x1, 0.25 * y0 + 0.75 * y1))
        if closed:
            out.append(out[0])
        else:
            out.append(pts[-1])
        pts = out
    return pts


def densify(pts, parts=9):
    """Add points along long straight sides, so rounding only touches the corners (not whole sides)."""
    xs, ys = [p[0] for p in pts], [p[1] for p in pts]
    step = max(max(xs) - min(xs), max(ys) - min(ys)) / parts
    out = [pts[0]]
    for a, b in zip(pts, pts[1:]):
        n = max(1, int(math.dist(a, b) / step))
        out += [(a[0] + (b[0] - a[0]) * k / n, a[1] + (b[1] - a[1]) * k / n) for k in range(1, n + 1)]
    return out


def is_closed(pts):
    xs, ys = [p[0] for p in pts], [p[1] for p in pts]
    size = max(max(xs) - min(xs), max(ys) - min(ys)) or 1.0
    return math.dist(pts[0], pts[-1]) < 0.03 * size


def main():
    raw = json.load(open(os.path.join(APP_PY, "shapes_raw.json")))
    shapes = {k: [tuple(p) for p in v] for k, v in raw.items() if k not in DROP}
    shapes.update(new_shapes())
    out = {}
    for name, pts in shapes.items():
        closed = is_closed(pts)
        if closed:
            pts = pts[:-1] + [pts[0]]
        out[name] = [[round(x, 4), round(y, 4)] for x, y in chaikin(densify(pts), closed)]
    json.dump(out, open(os.path.join(APP_PY, "shapes.json"), "w"))
    print(f"{len(out)} shapes: {', '.join(out)}")
    return out


def reference(shapes):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import Rectangle
    sys.path.insert(0, APP_PY)
    import arm
    names = list(shapes)
    cols = 6
    rows = (len(names) + cols - 1) // cols
    fig, axs = plt.subplots(rows, cols, figsize=(cols * 3.2, rows * 2.3))
    for ax, n in zip(axs.flat, names):
        _, mm = arm.plan_motion(shapes[n])
        xs, ys = [p[0] for p in mm], [p[1] for p in mm]
        ax.add_patch(Rectangle((-62.5, 55), 125, 75, fc="white", ec="#bbb"))
        ax.add_patch(Rectangle((-57.5, 60), 115, 65, fill=False, ec="#e89", ls="--", lw=.8))
        ax.plot(xs[:2], ys[:2], color="#999", lw=1, ls=":")
        ax.plot(xs[1:], ys[1:], color="#d0306a", lw=2)
        ax.plot(xs[1], ys[1], "o", ms=4, color="#333")
        ax.set_xlim(-64, 64)
        ax.set_ylim(132, 53)
        ax.set_aspect("equal")
        ax.axis("off")
        ax.set_title(n, fontsize=12)
    for ax in list(axs.flat)[len(names):]:
        ax.axis("off")
    fig.suptitle("What each drawing should look like (seen from the front, robot at the top). "
                 "Card 125x75, dashed = cover window, dot = where the pen starts", fontsize=11)
    fig.tight_layout()
    path = os.path.join(HERE, "shape_reference.png")
    fig.savefig(path, dpi=110)
    print(path)


if __name__ == "__main__":
    reference(main())
