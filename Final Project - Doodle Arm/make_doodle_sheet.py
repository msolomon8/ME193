"""
Doodle sheet: every shape Doodle Arm can draw, as the one-line path it actually follows,
in a hand-drawn style for the Notion page and the stop-motion video.

Run (from the ME193 folder):
    python "Final Project - Doodle Arm/make_doodle_sheet.py"
Writes  Final Project - Doodle Arm/doodle_sheet.png
"""
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__))
SHAPES = os.path.join(HERE, "..", "..", "ArduinoApps", "doodle-arm", "python", "shapes.json")
CNN_KNOWS = {"apple", "cat", "cloud", "dog", "envelope", "fish", "flower", "house", "ice cream",
             "lightning", "moon", "mountain", "star", "sun", "tree", "umbrella"}
PINK, INK, GREY = "#d6336c", "#222222", "#9a9a9a"


def main():
    shapes = json.load(open(SHAPES))
    names = list(shapes)
    cols = 7
    rows = (len(names) + 1 + cols - 1) // cols
    with plt.xkcd(scale=0.6, length=120, randomness=2):
        fig, axes = plt.subplots(rows, cols, figsize=(cols * 2.3, rows * 2.5))
        for ax in axes.flat:
            ax.set_axis_off()
        for ax, name in zip(axes.flat, names):
            xs, ys = zip(*shapes[name])
            ax.plot(xs, ys, color=PINK, lw=2.6, solid_capstyle="round")
            ax.set_aspect("equal")
            ax.invert_yaxis()
            ax.margins(0.18)
            known = name in CNN_KNOWS
            ax.set_title(name + (" *" if known else ""), fontsize=13, color=INK if known else GREY, pad=4)
        legend = axes.flat[len(names)]
        legend.text(0.0, 0.85, "One pen line each\n(the pen never lifts)", fontsize=11, color=INK, va="top")
        legend.text(0.0, 0.45, "It starts wherever\nthe pen already is", fontsize=11, color=INK, va="top")
        legend.text(0.0, 0.12, "*  the camera's CNN\n    can check it\n    (grey = it can't)", fontsize=11, color=INK, va="top")
        fig.suptitle("Everything Doodle Arm can draw (27 doodles)", fontsize=20, color=INK)
        fig.tight_layout(rect=(0, 0, 1, 0.95))
        out = os.path.join(HERE, "doodle_sheet.png")
        fig.savefig(out, dpi=130, facecolor="white")
    print(out)


if __name__ == "__main__":
    main()
