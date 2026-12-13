"""
Doodle Arm camera test: is the webcam high enough to see BOTH index cards?

SETUP
  1. Lay two blank index cards (125 x 75 mm) on the board (or a darker table), landscape,
     side by side with the planned gap (60 mm), like the real layout.
  2. Hold or clamp the webcam pointing straight DOWN over the middle of the gap, with the long side
     of the image running left to right. Measure the lens height above the cards.
  3. Run (Mac terminal, from the ME193 folder):
        le-venv/bin/python "Final Project - Doodle Arm/camera_test.py" --height 370
     --height is the lens height you measured, in mm (optional, but it lets the script tell you the
     ideal height). Add --cam 0 / 1 / 2 if it opens the Mac's built-in camera instead of the webcam.

WHAT YOU SEE
  - Green boxes around each card it finds, and the dashed 85 x 55 mm drawing area inside each.
    The outer edges of the cards may be cut off; only the two drawing areas need to be in view.
  - A verdict at the top:  OK  /  RAISE the camera  /  could LOWER the camera.
  - The ideal lens height (if you gave --height), and how sharp the image is.

KEYS:  s = save a snapshot    q = quit
"""
import argparse
import math
import time

import cv2
import numpy as np

CARD_MM = (125.0, 75.0)           # Mia's index cards, landscape
DRAW_MM = (85.0, 55.0)            # drawing area, centered on each card
NEEDED_WIDTH_MM = 340.0           # both drawing areas side by side + margin
EDGE_MARGIN = 0.03                # cards must stay this far (fraction of the frame) from the edges
MIN_SHARPNESS = 60                # Laplacian variance below this looks blurry


def open_camera(index):
    indexes = [index] if index is not None else [1, 0, 2]
    for i in indexes:
        cap = cv2.VideoCapture(i)
        if cap.isOpened():
            cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter.fourcc(*"MJPG"))
            cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1920)
            cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 1080)
            if cap.read()[0]:
                print(f"Using camera {i}. If this is the Mac's own camera, rerun with --cam <other number>.")
                return cap
        cap.release()
    raise SystemExit("No camera found. Plug in the webcam, or pass --cam 0/1/2.")


def find_cards(frame):
    """Find up to 2 bright index cards. A card may be cut off at the left/right edge of the image
    (that's fine: only the drawing areas need to be in view). Returns (x, y, w, h, cut) boxes, left to right."""
    H, W = frame.shape[:2]
    gray = cv2.GaussianBlur(cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY), (5, 5), 0)
    _, mask = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((9, 9), np.uint8))
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    target_ratio = CARD_MM[0] / CARD_MM[1]
    cards = []
    for c in contours:
        area = cv2.contourArea(c)
        x, y, w, h = cv2.boundingRect(c)
        if area < 0.01 * W * H or area / (w * h) < 0.85:      # too small, or not a solid rectangle
            continue
        cut = x <= 2 or x + w >= W - 2                        # touches the left or right edge
        ratio = w / h
        if abs(ratio - target_ratio) / target_ratio < 0.2 or (cut and 0.4 * target_ratio < ratio < 1.2 * target_ratio):
            cards.append((x, y, w, h, cut))
    cards = sorted(cards, key=lambda r: r[2] * r[3], reverse=True)[:2]
    return sorted(cards, key=lambda r: r[0])


def mm_per_px(card):
    """Scale from the card's short side (front to back), which is never cut off."""
    return CARD_MM[1] / card[3]


def drawing_area_box(card, side):
    """The 85 x 55 mm drawing area, measured from the card's INNER edge (the edge facing the gap),
    so it still works when the outer edge is cut off. side = "left" or "right". Returns (x0, y0, x1, y1)."""
    x, y, w, h, _ = card
    s = mm_per_px(card)
    margin_x = (CARD_MM[0] - DRAW_MM[0]) / 2 / s
    margin_y = (CARD_MM[1] - DRAW_MM[1]) / 2 / s
    dw = DRAW_MM[0] / s
    if side == "left":                         # inner edge = right edge of the left card
        x1 = x + w - margin_x
        x0 = x1 - dw
    else:                                      # inner edge = left edge of the right card
        x0 = x + margin_x
        x1 = x0 + dw
    return int(x0), int(y + margin_y), int(x1), int(y + h - margin_y)


def dashed_rect(img, box, color, dash=14):
    x0, y0, x1, y1 = box
    for (p, q) in (((x0, y0), (x1, y0)), ((x1, y0), (x1, y1)), ((x1, y1), (x0, y1)), ((x0, y1), (x0, y0))):
        p, q = np.array(p, float), np.array(q, float)
        n = max(1, int(np.linalg.norm(q - p) // dash))
        for k in range(0, n, 2):
            a = p + (q - p) * k / n
            b = p + (q - p) * min(k + 1, n) / n
            cv2.line(img, tuple(a.astype(int)), tuple(b.astype(int)), color, 2)


def areas(cards):
    return [drawing_area_box(c, side) for c, side in zip(cards, ("left", "right"))]


def analyse(frame, cards, height_mm):
    H, W = frame.shape[:2]
    lines = []
    if len(cards) < 2:
        lines.append((f"Found {len(cards)} of 2 cards -> RAISE the camera (or check lighting / use a darker background)", (0, 0, 255)))
        return lines
    boxes = areas(cards)
    mx, my = EDGE_MARGIN * W, EDGE_MARGIN * H
    inside = all(b[0] > mx and b[2] < W - mx and b[1] > my and b[3] < H - my for b in boxes)
    span = (boxes[1][2] - boxes[0][0]) / W
    scale = np.mean([mm_per_px(c) for c in cards])            # mm per pixel at the card surface
    visible_w = W * scale
    if not inside:
        lines.append(("A drawing area is cut off or too close to the edge -> RAISE the camera", (0, 0, 255)))
    elif span < 0.7:
        lines.append((f"OK, both drawing areas fit (they span {span:.0%} of the width) -> you could LOWER the camera", (0, 200, 255)))
    else:
        lines.append((f"OK - both drawing areas fit with margin (they span {span:.0%} of the width)", (0, 200, 0)))
    lines.append((f"Camera sees {visible_w:.0f} x {H * scale:.0f} mm; {1 / scale:.1f} px per mm", (255, 255, 255)))
    if height_mm:
        hfov = math.degrees(2 * math.atan(visible_w / (2 * height_mm)))
        ideal = height_mm * NEEDED_WIDTH_MM / visible_w
        lines.append((f"From {height_mm:.0f} mm: field of view {hfov:.0f} deg across -> ideal lens height {ideal:.0f} mm", (255, 255, 0)))
    else:
        lines.append(("Tip: pass --height <mm> to get the ideal lens height", (200, 200, 200)))

    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    sharp = []
    for x0, y0, x1, y1 in boxes:
        roi = gray[max(y0, 0):max(y1, 0), max(x0, 0):max(x1, 0)]
        if roi.size:
            sharp.append(cv2.Laplacian(roi, cv2.CV_64F).var())
    if sharp:
        s = min(sharp)
        lines.append((f"Sharpness {s:.0f} ({'sharp' if s >= MIN_SHARPNESS else 'BLURRY: draw a few lines on the cards, check focus / hold steady'})",
                      (0, 200, 0) if s >= MIN_SHARPNESS else (0, 0, 255)))
    return lines


def overlay(frame, cards, lines):
    view = frame.copy()
    H, W = view.shape[:2]
    cv2.line(view, (W // 2, 0), (W // 2, H), (255, 255, 255), 1)
    m = int(EDGE_MARGIN * W), int(EDGE_MARGIN * H)
    cv2.rectangle(view, m, (W - m[0], H - m[1]), (128, 128, 128), 1)
    names = ("robot card", "person card") if len(cards) == 2 else ("card",)
    for name, c, box in zip(names, cards, areas(cards) if len(cards) == 2 else [None]):
        x, y, w, h, _ = c
        cv2.rectangle(view, (x, y), (x + w, y + h), (0, 255, 0), 3)
        if box:
            dashed_rect(view, box, (255, 0, 255))
        cv2.putText(view, name, (x + 10, y + 35), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 140, 0), 3)
    for i, (text, color) in enumerate(lines):
        y = 40 + 38 * i
        cv2.putText(view, text, (15, y), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 0, 0), 5)
        cv2.putText(view, text, (15, y), cv2.FONT_HERSHEY_SIMPLEX, 0.9, color, 2)
    return view


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--cam", type=int, default=None, help="camera number (default: try 1, 0, 2)")
    ap.add_argument("--height", type=float, default=None, help="lens height above the cards, mm")
    args = ap.parse_args()

    cap = open_camera(args.cam)
    last_print = 0
    while True:
        ok, frame = cap.read()
        if not ok:
            print("Camera stopped sending frames.")
            break
        cards = find_cards(frame)
        lines = analyse(frame, cards, args.height)
        if time.time() - last_print > 2:                      # also print to the terminal every 2 s
            print(" | ".join(t for t, _ in lines))
            last_print = time.time()
        view = overlay(frame, cards, lines)
        small = cv2.resize(view, (view.shape[1] * 2 // 3, view.shape[0] * 2 // 3))
        cv2.imshow("Doodle Arm camera test (q = quit, s = snapshot)", small)
        key = cv2.waitKey(1) & 0xFF
        if key == ord("q"):
            break
        if key == ord("s"):
            name = f"camera_snapshot_{time.strftime('%H%M%S')}.png"
            cv2.imwrite(name, frame)
            print("saved", name)
    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
