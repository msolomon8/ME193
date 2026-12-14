# Doodle Arm - camera: find the two index cards, crop each drawing area, and classify it with the CNN.
#
# The webcam looks straight down, long side of the image left-right, top of the image = back of the board
# (toward the robot). Each card sits under a grey cover, so the camera finds the cover's white 115 x 65 mm
# WINDOW (bright against the grey). Left window = robot's card, right window = person's.
import glob
import json
import os
import threading
import time

import cv2
import numpy as np

import arm                        # the robot's drawing area (arm.AREA, mm)
from cnn import DoodleCNN, to_28

CARD_MM = (125.0, 75.0)           # Mia's index cards, landscape (under the cover)
WINDOW_MM = (115.0, 65.0)         # what the camera actually sees of a card: the cover's window (centered on the card)
ROBOT_PAD_MM = 3.0                # a little extra around the robot's area (jitter overshoots)
PERSON_BORDER_MM = 5.0            # person's card: the whole window minus a thin border (the cover's shadow)
WIN_X = 57.5                      # window edges in arm mm: x -57.5..57.5, y 60..125 (card centered at y 92.5)
WIN_Y0 = 60.0                     # (image after rotation: top = small y (robot side), LEFT = +x (elbow side))
ROTATE_180 = True                 # Mia's camera is mounted turned around (robot's tray showed up on the right, its box at the bottom)
SAVE_DIR = "/tmp/doodle"
WINDOWS_FILE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "cam_windows.json")   # saved by 'snap'          # last snapshots, for debugging


class CameraMissing(Exception):
    pass


def _camera_paths():
    # /dev/video0 and video1 on the UNO Q are the Qualcomm video codec, not cameras
    paths = sorted(glob.glob("/dev/video*"), key=lambda p: int(p.replace("/dev/video", "") or 0))
    return [p for p in paths if p not in ("/dev/video0", "/dev/video1")]


class Vision:
    def __init__(self):
        self.cnn = DoodleCNN()
        self.lock = threading.Lock()
        self.saved = None                     # card windows from the last good 'snap' (the camera doesn't move)
        try:
            self.saved = json.load(open(WINDOWS_FILE))
        except Exception:
            pass
        os.makedirs(SAVE_DIR, exist_ok=True)

    def snapshot(self):
        with self.lock:
            for p in _camera_paths():
                cap = cv2.VideoCapture(p, cv2.CAP_V4L2)
                if not cap.isOpened():
                    continue
                cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter.fourcc(*"MJPG"))
                cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1920)
                cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 1080)
                frame = None
                t = time.time()
                while time.time() - t < 3:          # let auto exposure settle, keep the last frame
                    ok, f = cap.read()
                    if ok:
                        frame = f
                cap.release()
                if frame is not None:
                    if ROTATE_180:
                        frame = cv2.rotate(frame, cv2.ROTATE_180)
                    cv2.imwrite(os.path.join(SAVE_DIR, "last.jpg"), frame)
                    return frame
        raise CameraMissing("no USB camera found")

    # ---- cards (the white windows in the grey covers) ----
    @staticmethod
    def find_cards(frame):
        """White windows, left to right: [robot's, person's]. Each is (x, y, w, h) in pixels."""
        H, W = frame.shape[:2]
        gray = cv2.GaussianBlur(cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY), (5, 5), 0)
        _, mask = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((15, 15), np.uint8))   # pen lines inside the card
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((9, 9), np.uint8))
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        target = WINDOW_MM[0] / WINDOW_MM[1]
        cards = []
        for c in contours:
            area = cv2.contourArea(c)
            x, y, w, h = cv2.boundingRect(c)
            if area < 0.005 * W * H or area / (w * h) < 0.7:     # the arm may cover a bit of the robot's window
                continue
            if abs(w / h - target) / target < 0.3:
                cards.append((x, y, w, h))
        cards = sorted(cards, key=lambda r: r[2] * r[3], reverse=True)[:2]
        return sorted(cards, key=lambda r: r[0])

    @staticmethod
    def area_box(win, who, box_mm=None):
        """The part of a window to classify, in pixels. box_mm = (x0, y0, x1, y1) in arm mm: just that box
        (the robot's last drawing), else the robot's whole area / the person's whole window."""
        x, y, w, h = win
        sx, sy = w / WINDOW_MM[0], h / WINDOW_MM[1]               # pixels per mm
        if who == "robot" and box_mm:
            bx0, by0, bx1, by1 = box_mm
            return (int(x + (WIN_X - bx1) * sx), int(y + (by0 - WIN_Y0) * sy),
                    int(x + (WIN_X - bx0) * sx), int(y + (by1 - WIN_Y0) * sy))
        if who == "robot":                                       # the arm's whole drawing area
            a0, b0, a1, b1 = arm.AREA
            p = ROBOT_PAD_MM
            return Vision.area_box(win, who, (a0 - p, b0 - p, a1 + p, b1 + p))
        b = PERSON_BORDER_MM
        return int(x + b * sx), int(y + b * sy), int(x + w - b * sx), int(y + h - b * sy)

    def save_windows(self, wins, shape):
        self.saved = {"windows": [list(map(int, w)) for w in wins], "size": [int(shape[1]), int(shape[0])]}
        json.dump(self.saved, open(WINDOWS_FILE, "w"))

    def windows(self, frame):
        """[robot's, person's] windows: the saved ones (the arm covers its own card), else found in this photo."""
        h, w = frame.shape[:2]
        found = self.find_cards(frame)
        if not (self.saved and self.saved["size"] == [w, h]):
            return found
        rob, per = [tuple(x) for x in self.saved["windows"]]
        # the person's card is never covered: if it's found, shift both saved windows by how far it moved
        # (the camera or the table got bumped since 'snap', 12/11)
        best = None
        for f in found:
            if abs(f[2] - per[2]) < 0.15 * per[2] and abs(f[3] - per[3]) < 0.15 * per[3]:
                d = abs(f[0] - per[0]) + abs(f[1] - per[1])
                if d < 0.5 * per[2] and (best is None or d < best[0]):
                    best = (d, f[0] - per[0], f[1] - per[1])
        if best:
            _, dx, dy = best
            return [(rob[0] + dx, rob[1] + dy, rob[2], rob[3]), (per[0] + dx, per[1] + dy, per[2], per[3])]
        return [rob, per]

    def window_for(self, frame, who):
        wins = self.windows(frame)
        if len(wins) < 2:
            raise ValueError(f"I can only see {len(wins)} card{'s' if len(wins) != 1 else ''}, so I can't tell whose is whose. "
                             "Send 'snap' with both cards fully in view (arm moved off its card) so I remember where they are")
        return wins[0] if who == "robot" else wins[1]

    def crop(self, frame, who, box_mm=None):
        x0, y0, x1, y1 = self.area_box(self.window_for(frame, who), who, box_mm)
        return frame[max(y0, 0):y1, max(x0, 0):x1]

    @staticmethod
    def ink_gray(roi):
        """Darkest color channel (pink ink is almost as bright as white paper in plain gray, but its green is
        dark), with everything that isn't drawing painted white: marks touching the crop's edge (the cover's
        edge/shadow when the card sits a bit crooked, 12/11) and specks. Nothing left -> all white = blank."""
        g = roi.min(axis=2)
        blur = cv2.GaussianBlur(g, (3, 3), 0)
        ink = cv2.adaptiveThreshold(blur, 255, cv2.ADAPTIVE_THRESH_MEAN_C, cv2.THRESH_BINARY_INV, 31, 12)
        ink = cv2.morphologyEx(ink, cv2.MORPH_OPEN, np.ones((2, 2), np.uint8))
        n, lab, stats, _ = cv2.connectedComponentsWithStats(ink, connectivity=8)
        H, W = g.shape
        min_px = max(25, int(0.0002 * H * W))
        keep = np.zeros(n, bool)
        for i in range(1, n):
            x, y, w, h, a = stats[i]
            touches = x <= 1 or y <= 1 or x + w >= W - 1 or y + h >= H - 1
            keep[i] = a >= min_px and not touches
        if stats[1:, 4][keep[1:]].sum() < 4 * min_px:            # a few specks only: blank card
            return np.full_like(g, 255)
        out = np.full_like(g, 255)
        mask = keep[lab]
        out[mask] = g[mask]
        return out

    def annotated(self, frame=None, box_mm=None):
        """Snapshot with the windows (green) and the areas the CNN looks at (robot red, person blue) drawn on.
        Saved to SAVE_DIR/annotated.jpg. Returns (windows found, annotated image)."""
        frame = self.snapshot() if frame is None else frame
        out = frame.copy()
        wins = self.windows(frame)
        for i, win in enumerate(wins):
            x, y, w, h = win
            cv2.rectangle(out, (x, y), (x + w, y + h), (0, 200, 0), 3)
            who = "robot" if i == 0 else "person"
            x0, y0, x1, y1 = self.area_box(win, who, box_mm)
            cv2.rectangle(out, (x0, y0), (x1, y1), (0, 0, 255) if who == "robot" else (255, 0, 0), 3)
            cv2.putText(out, f"{who} {w}x{h}px", (x, max(y - 10, 20)), cv2.FONT_HERSHEY_SIMPLEX, 1.2, (0, 200, 0), 3)
        cv2.imwrite(os.path.join(SAVE_DIR, "annotated.jpg"), out)
        return wins, out

    def jpeg(self, frame, width=960, quality=70, box_mm=None):
        """Annotated, shrunk JPEG bytes (~50-100 kB) for the console's camera view."""
        _, out = self.annotated(frame, box_mm)
        h, w = out.shape[:2]
        small = cv2.resize(out, (width, int(h * width / w)), interpolation=cv2.INTER_AREA)
        ok, buf = cv2.imencode(".jpg", small, [cv2.IMWRITE_JPEG_QUALITY, quality])
        return buf.tobytes() if ok else None

    def classify(self, who, frame=None, box_mm=None):
        """who = 'robot' or 'person'. Returns [(class, prob), ...] best first, or [] if the card is blank."""
        frame = self.snapshot() if frame is None else frame
        roi = self.crop(frame, who, box_mm)
        img = to_28(self.ink_gray(roi), dark_ink=True)
        cv2.imwrite(os.path.join(SAVE_DIR, f"{who}_crop.jpg"), roi)
        if img is None:
            return []
        cv2.imwrite(os.path.join(SAVE_DIR, f"{who}_28.png"), (img * 255).astype(np.uint8))
        return self.cnn.top(img, k=3)

    def card_blank(self, who, frame=None):
        frame = self.snapshot() if frame is None else frame
        roi = self.crop(frame, who)
        return to_28(self.ink_gray(roi), dark_ink=True) is None
