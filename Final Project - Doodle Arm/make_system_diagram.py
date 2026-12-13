"""
System diagram for the Notion page (hand-drawn style, matches doodle_sheet.png).

Run (from the ME193 folder):
    python "Final Project - Doodle Arm/make_system_diagram.py"
Writes  Final Project - Doodle Arm/system_diagram.png
"""
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch

HERE = os.path.dirname(os.path.abspath(__file__))
PINK, INK, BLUE, GREEN, GOLD = "#d6336c", "#222222", "#3b6fd6", "#2b8a3e", "#c77d00"


def box(ax, x, y, w, h, title, lines, color):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.02,rounding_size=0.12",
                                fc="white", ec=color, lw=2.2))
    ax.text(x + w / 2, y + h - 0.16, title, ha="center", va="top", fontsize=13, color=color, weight="bold")
    ax.text(x + w / 2, y + h - 0.55, "\n".join(lines), ha="center", va="top", fontsize=9.5, color=INK,
            linespacing=1.35)


def arrow(ax, x0, y0, x1, y1, label="", color=INK, dy=0.12):
    ax.annotate("", xy=(x1, y1), xytext=(x0, y0), arrowprops=dict(arrowstyle="-|>", lw=1.8, color=color))
    if label:
        ax.text((x0 + x1) / 2, (y0 + y1) / 2 + dy, label, ha="center", va="bottom", fontsize=9, color=color)


def main():
    with plt.xkcd(scale=0.4, length=150, randomness=1.5):
        fig, ax = plt.subplots(figsize=(15, 8.6))
        ax.set_xlim(0, 15)
        ax.set_ylim(0, 9.0)
        ax.set_axis_off()
        fig.suptitle("How Doodle Arm works", fontsize=22, color=INK, y=1.0)

        box(ax, 0.2, 5.6, 2.9, 2.2, "You", ["doodle_console.html", "or any MQTT app", "", "sends to ME193/q/mia/cmd"], INK)
        box(ax, 3.9, 5.6, 2.6, 2.2, "MQTT brokers", ["test.mosquitto.org", "(the assignment's)", "+ broker.hivemq.com", "(backup)"], GOLD)

        # Linux side of the UNO Q
        ax.add_patch(FancyBboxPatch((7.2, 2.5), 7.6, 5.6, boxstyle="round,pad=0.02,rounding_size=0.15",
                                    fc="#fff5f8", ec=PINK, lw=1.5, ls="--"))
        ax.text(11.0, 7.95, "UNO Q  -  Linux side (Python, 4 GB, offline)", ha="center", fontsize=12, color=PINK)
        box(ax, 7.5, 5.3, 2.2, 2.3, "Fast rules", ["stop, /status,", 'type "Hi"', "", "instant, no LLM"], PINK)
        box(ax, 10.0, 5.3, 2.2, 2.3, "Small LLM", ["Qwen 3.5 0.8B", "llama.cpp, 4-bit", "few-shot + grammar", '-> "draw cat ; look"'], PINK)
        box(ax, 12.5, 5.3, 2.1, 2.3, "Plan check", ["fixes forced", "matches, refuses", "out-of-domain", "requests"], PINK)
        box(ax, 7.5, 2.8, 3.4, 2.1, "Skills", ["draw, write, look, guess, quiz,", "yaw, status, home, stop,", "recall, hello, help"], BLUE)
        box(ax, 11.3, 2.8, 3.3, 2.1, "Arm math + vision", ["inverse kinematics, one-line", "doodles, safety limits;", "camera crop -> CNN (92%)"], BLUE)

        # MCU + hardware
        box(ax, 7.5, 0.9, 7.1, 1.2, "UNO Q  -  MCU (STM32 sketch)", ["2 servos (D9 shoulder, D10 elbow)  |  MPU-6050 IMU on link 1  |  8x13 LED matrix"], GREEN)
        box(ax, 0.2, 0.9, 6.5, 4.2, "The station", ["2-link arm (80 mm + 80 mm) with a pen,", "robot's card under a cover window (left),",
                                                    "your card (right),", "webcam looking straight down,",
                                                    "servos on their own 6 V AA pack", "(shared ground)", "",
                                                    "Replies: ME193/q/mia", "Plan: .../plan   Status: .../status",
                                                    "Camera photos: .../cam"], GREEN)

        arrow(ax, 3.1, 6.9, 3.9, 6.9, "command", INK)
        arrow(ax, 6.5, 6.9, 7.5, 6.9, "", GOLD)
        arrow(ax, 9.7, 6.45, 10.0, 6.45)
        arrow(ax, 12.2, 6.45, 12.5, 6.45)
        arrow(ax, 13.5, 5.3, 10.5, 4.9, "plan", PINK, dy=0.02)
        arrow(ax, 8.6, 5.3, 8.6, 4.9)
        arrow(ax, 10.9, 3.85, 11.3, 3.85)
        arrow(ax, 11.0, 2.8, 11.0, 2.1, "Bridge", GREEN, dy=-0.05)
        arrow(ax, 7.5, 1.5, 6.7, 1.5, "", GREEN)
        arrow(ax, 6.7, 3.6, 7.5, 3.6, "webcam (USB)", BLUE)
        arrow(ax, 7.2, 8.45, 1.6, 8.45, "reply on ME193/q/mia:  \"I drew a cat ... I am done\"", GOLD, dy=0.05)
        ax.plot([1.6, 1.6], [8.45, 7.8], color=GOLD, lw=1.8)
        fig.savefig(os.path.join(HERE, "system_diagram.png"), dpi=130, facecolor="white", bbox_inches="tight")
    print(os.path.join(HERE, "system_diagram.png"))


if __name__ == "__main__":
    main()
