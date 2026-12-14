# Doodle Arm - arm geometry, inverse kinematics, and turning a drawing into servo commands.
#
# Coordinates (mm, seen from above): origin = shoulder servo shaft, +X = to the viewer's right,
# +Y = forward (toward the person standing in front of the board). The card tray (sized for a 152 x 102
# card) starts 41.5 mm in front of the shaft; Mia's 125 x 75 mm cards sit centered in it, long side
# left-right: X -62.5..62.5, Y 55..130 (card center 92.5 mm out).
# The robot's 85 x 55 mm drawing area is centered on the card: X -42.5..42.5, Y 65..120.
#
# The pen never lifts, so every move draws. The arm waits at PARK (on the card margin just above
# the drawing area); each drawing starts at its top point, so the only extra line is a short "stem"
# from PARK down to the drawing, which the camera crops away.
import json
import math
import os

L1 = 80.0                      # shoulder shaft -> elbow shaft
L2 = 80.0                      # elbow shaft -> pen center (72 mm link + 8 mm into the pen holder)
# The tray's cover has a 115 x 65 mm window (assumed centered on the card: X -57.5..57.5, Y 60..125), and the
# pen (11.5 mm) must not touch its edge, so the robot draws in a 72 x 37 mm area well inside it (12/9).
AREA = (-33.5, 82.0, 6.5, 116.0)   # 12/11: IMU shows link 1 touches the box at shoulder servo ~34 deg, so shoulder >= 36 (LIMITS); this is the 40x34 area closest to the card center that keeps it (13.5 mm to Mia's right, 6.5 mm below center)
CARD_CENTER = (0.0, 92.5)      # the card's (and cover window's) center: 'middle' goes here, 'here' calibrates to it
DRAW_BOX = (32.0, 30.0)        # every drawing fits in this box (w, h mm) = the cat's size (Mia 12/11: "all the size of a cat")
MARGIN = 2.0                   # keep drawings this far inside the area
PARK = (-13.5, 85.0)           # just inside the top of the drawing area
SPEED = 8.0                    # mm/s while drawing (30 -> 15 -> 8 on 12/9-10: slower = less jitter); console: 'speed 8'
RATE = 50.0                    # servo updates per second
ELBOW_SIGN = 1                 # Mia's build: link 1 points forward-RIGHT, the elbow bends LEFT (12/9)

# ---- Calibration (fill in after building; see calibrate notes in OVERNIGHT_LOG.md) ----
# Servo angle (0..180) = CENTER + SIGN * (joint angle - JOINT_AT_CENTER)
# Assembly: with both servos at 90, link 1 points 45 deg forward-LEFT, and link 2 is at a right angle
# to it, bent back to the right (the pen then sits near the middle of the drawing area).
SHOULDER = {"center": 90.0, "sign": 1.0, "joint_at_center": 80.3}    # link 1 angle from +X, degrees
#   Measured 12/9: servo angles 65 / 115 put the pen on the card's center (0, 92.5) -> link 1 at ~60 deg
#   (forward-RIGHT) and link 2 ~84 deg counterclockwise from it, when both servos are at 90.
ELBOW = {"center": 90.0, "sign": 1.0, "joint_at_center": 69.1}       # link 2 relative to link 1
# Servo-angle limits ("edges"): parts of the arm hit the frame beyond these. Drawings shrink to stay inside.
# Set from the console: 'limit shoulder min 50' (saved in calibration.json with the cal values).
LIMITS = {"shoulder": [36.0, 180.0], "elbow": [0.0, 180.0]}   # link 1 touches the box at shoulder ~34 deg (IMU, 12/11)
PULSE_US = (500.0, 2500.0)     # servo pulse at 0 and 180 degrees (MG90S / SG90)


def ik(x, y):
    """Pen at (x, y) -> (shoulder angle, elbow angle) in degrees, or None if out of reach."""
    r2 = x * x + y * y
    c = (r2 - L1 * L1 - L2 * L2) / (2 * L1 * L2)
    if not -1.0 <= c <= 1.0:
        return None
    t2 = ELBOW_SIGN * math.acos(c)
    t1 = math.atan2(y, x) - math.atan2(L2 * math.sin(t2), L1 + L2 * math.cos(t2))
    return math.degrees(t1), math.degrees(t2)


def fk(t1, t2):
    a, b = math.radians(t1), math.radians(t1 + t2)
    return L1 * math.cos(a) + L2 * math.cos(b), L1 * math.sin(a) + L2 * math.sin(b)


def servo_angles(t1, t2):
    s = SHOULDER["center"] + SHOULDER["sign"] * (t1 - SHOULDER["joint_at_center"])
    e = ELBOW["center"] + ELBOW["sign"] * (t2 - ELBOW["joint_at_center"])
    return s, e


def joints_from_servos(s, e):
    t1 = SHOULDER["joint_at_center"] + (s - SHOULDER["center"]) / SHOULDER["sign"]
    t2 = ELBOW["joint_at_center"] + (e - ELBOW["center"]) / ELBOW["sign"]
    return t1, t2


def pulse(angle):
    angle = min(180.0, max(0.0, angle))
    return int(round(PULSE_US[0] + (PULSE_US[1] - PULSE_US[0]) * angle / 180.0))


LOOK = (46.0, 108.0)                 # where the pen waits while the camera checks the robot's card: the bottom corner on
                                     # the ELBOW side (Mia sees it as bottom LEFT). The top corners don't work: upper left
                                     # swings the elbow back into the box, upper right puts link 2 across the drawing.
ELBOW_MIN_Y = -999.0                 # (replaced by the shoulder limit: only LINK 1 hits the box, at shoulder servo 31; LIMITS shoulder min 33)


def elbow_y(x, y):
    j = ik(x, y)
    return None if j is None else L1 * math.sin(math.radians(j[0]))


SAFE = (-49.0, 66.0, 49.0, 117.0)   # pen positions that are safely inside the cover window (8 mm from its edges)


def inside_safe(x, y):
    return SAFE[0] <= x <= SAFE[2] and SAFE[1] <= y <= SAFE[3]


def inside_area(x, y, extra=0.0):
    x0, y0, x1, y1 = AREA
    return x0 - extra <= x <= x1 + extra and y0 - extra <= y <= y1 + extra


def fit_to_area(points, scale=1.0):
    """Drawing points (any units, y pointing DOWN like an image) -> mm in the drawing area,
    keeping the shape's proportions, centered, top of the drawing near the top of the area.
    Picture 'up' points toward the robot, so the drawing is upright for the person in front."""
    xs = [p[0] for p in points]
    ys = [p[1] for p in points]
    w, h = max(xs) - min(xs) or 1.0, max(ys) - min(ys) or 1.0
    x0, y0, x1, y1 = AREA
    s = min(min(x1 - x0 - 2 * MARGIN, DRAW_BOX[0]) / w, min(y1 - y0 - 2 * MARGIN, DRAW_BOX[1]) / h) * scale
    cx = (x0 + x1) / 2 - s * (min(xs) + w / 2)
    if scale < 1.0:                           # shrunk to respect the limits: keep it centered on the card
        oy = (y0 + y1) / 2 - s * (min(ys) + h / 2)
    else:
        oy = y0 + MARGIN - s * min(ys)
    return [(cx + s * px, oy + s * py) for px, py in points]


def with_stem(path_mm, pen=None):
    """Place the drawing so it STARTS WHERE THE PEN ALREADY IS (no stem line), and end where it finishes
    (no line back to park). The start is the drawing's point nearest the pen (rotating a closed path,
    or reversing an open one); the drawing is shifted so that point sits under the pen, but never out of
    the area: if it would leave it, it shifts only as far as it can and a short stem line remains.
    pen=None starts from PARK. Returns (path, n): path = pen -> drawing; all n points are ink."""
    pen = pen or PARK
    near = min(range(len(path_mm)), key=lambda i: math.dist(path_mm[i], pen))
    closed = math.dist(path_mm[0], path_mm[-1]) < 2.0
    if closed:
        p = path_mm[near:] + path_mm[1:near + 1]
    elif math.dist(path_mm[-1], pen) < math.dist(path_mm[0], pen):
        p = path_mm[::-1]
    else:
        p = path_mm
    x0, y0, x1, y1 = AREA
    lo_x, hi_x, lo_y, hi_y = x0 + MARGIN, x1 - MARGIN, y0 + MARGIN, y1 - MARGIN
    # Try every possible start (any point of a closed line, either end of an open one) and sizes 100%..70%.
    # Each one is shifted as close to the pen as the area allows; keep the one with the shortest stem line
    # (0 = starts right under the pen). Shrinking costs a little, so the drawing stays big when it can.
    lo_x, hi_x, lo_y = min(lo_x, pen[0]), max(hi_x, pen[0]), min(lo_y, pen[1])   # never pulled DOWN past the area (12/11)
    if closed:
        ring = path_mm[:-1]
        starts = [ring[i:] + ring[:i + 1] for i in range(len(ring))]
    else:
        starts = [p, p[::-1]]
    cx = sum(x for x, _ in path_mm) / len(path_mm)
    cy = sum(y for _, y in path_mm) / len(path_mm)
    xs, ys = [x for x, _ in path_mm], [y for _, y in path_mm]
    best = None
    for k in (1.0, 0.9, 0.8, 0.7):           # no smaller: a tiny drawing is worse than a short line
        # scaled about the centroid; bbox is the same for every start, only the start point differs
        bx0, bx1 = cx + (min(xs) - cx) * k, cx + (max(xs) - cx) * k
        by0, by1 = cy + (min(ys) - cy) * k, cy + (max(ys) - cy) * k
        for i, c in enumerate(starts):
            sx, sy = cx + (c[0][0] - cx) * k, cy + (c[0][1] - cy) * k
            dx = min(max(pen[0] - sx, lo_x - bx0), hi_x - bx1)
            dy = min(max(pen[1] - sy, lo_y - by0), hi_y - by1)
            line = math.hypot(sx + dx - pen[0], sy + dy - pen[1])
            score = line + 8.0 * (1.0 - k)
            if best is None or score < best[0] - 1e-9:
                best = (score, k, i, dx, dy)
    _, k, i, dx, dy = best
    q = [(cx + (x - cx) * k + dx, cy + (y - cy) * k + dy) for x, y in starts[i]]
    if math.dist(q[0], pen) < 0.5:
        q[0] = pen
    return [pen] + q, 1 + len(q)


def stem_length(points):
    """How long the extra line from PARK to the drawing would be (mm)."""
    path, _ = with_stem(fit_to_area(points))
    return math.dist(path[0], path[1])


def _dist_to_segment(q, a, b):
    ax, ay = b[0] - a[0], b[1] - a[1]
    t = max(0.0, min(1.0, ((q[0] - a[0]) * ax + (q[1] - a[1]) * ay) / (ax * ax + ay * ay or 1.0)))
    return math.dist(q, (a[0] + t * ax, a[1] + t * ay))


def resample(path, step):
    out = [path[0]]
    for a, b in zip(path, path[1:]):
        d = math.dist(a, b)
        n = max(1, int(d / step))
        for k in range(1, n + 1):
            out.append((a[0] + (b[0] - a[0]) * k / n, a[1] + (b[1] - a[1]) * k / n))
    return out


SCALES = (1.0, 0.85, 0.7, 0.55, 0.4)
last_scale = 1.0


def within_limits(s, e):
    return LIMITS["shoulder"][0] <= s <= LIMITS["shoulder"][1] and LIMITS["elbow"][0] <= e <= LIMITS["elbow"][1]


def plan_motion(points, speed=None, rate=RATE, pen=None):
    """Picture points -> list of (shoulder_us, elbow_us) servo pulses, one per 1/rate s.
    Shrinks the drawing (down to 40%) if needed to stay inside the servo limits.
    Raises ValueError if it still can't stay in the safe area / reach / limits."""
    global last_scale
    speed = speed or SPEED
    for k in SCALES:
        try:
            r = _plan_motion(points, speed, rate, k, pen)
            last_scale = k
            return r
        except ValueError as e:
            err = e
    raise err


def _plan_motion(points, speed, rate, scale, pen=None):
    mm, n_ink = with_stem(fit_to_area(points, scale), pen)
    stem_from, start = mm[0], mm[1]
    fine = resample(mm, speed / rate)
    out = []
    for x, y in fine:
        # SAFETY: the pen may only be in the drawing area, or on the stem line (pen or PARK) -> start
        if not (inside_area(x, y) or inside_safe(x, y) and inside_safe(*stem_from)
                or _dist_to_segment((x, y), stem_from, start) < 0.5):
            raise ValueError(f"point ({x:.1f}, {y:.1f}) is outside the drawing area")
        j = ik(x, y)
        if j is None:
            raise ValueError(f"point ({x:.1f}, {y:.1f}) is out of reach")
        if elbow_y(x, y) < ELBOW_MIN_Y:
            raise ValueError(f"point ({x:.1f}, {y:.1f}) would swing the elbow into the box")
        s, e = servo_angles(*j)
        if not within_limits(s, e):
            raise ValueError(f"point ({x:.1f}, {y:.1f}) needs servo angles {s:.0f}, {e:.0f} (outside the limits "
                             f"shoulder {LIMITS['shoulder'][0]:.0f}-{LIMITS['shoulder'][1]:.0f}, "
                             f"elbow {LIMITS['elbow'][0]:.0f}-{LIMITS['elbow'][1]:.0f})")
        out.append((pulse(s), pulse(e)))
    return out, mm


def park_pulses():
    return tuple(pulse(a) for a in servo_angles(*ik(*PARK)))


# ---- live calibration overrides (set from the console: 'cal shoulder 118', saved across restarts) ----
CAL_FILE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "calibration.json")


def load_cal():
    try:
        c = json.load(open(CAL_FILE))
        SHOULDER["joint_at_center"] = float(c.get("shoulder", SHOULDER["joint_at_center"]))
        ELBOW["joint_at_center"] = float(c.get("elbow", ELBOW["joint_at_center"]))
        global SPEED
        SPEED = float(c.get("speed", SPEED))
        for j in ("shoulder", "elbow"):
            if f"{j}_limits" in c:
                LIMITS[j] = [float(v) for v in c[f"{j}_limits"]]
    except (OSError, ValueError):
        pass


def save_cal():
    json.dump({"shoulder": SHOULDER["joint_at_center"], "elbow": ELBOW["joint_at_center"],
               "shoulder_limits": LIMITS["shoulder"], "elbow_limits": LIMITS["elbow"], "speed": SPEED},
              open(CAL_FILE, "w"))


load_cal()


def path_pulses(points, speed=None, rate=RATE):
    """A path in mm (pen moves in straight lines between the points) -> servo pulses. Pen stays inside SAFE."""
    speed = speed or SPEED
    out = []
    for x, y in resample(points, speed / rate):
        j = ik(x, y)
        if j is None or not inside_safe(x, y) or elbow_y(x, y) < ELBOW_MIN_Y:
            raise ValueError(f"point ({x:.1f}, {y:.1f}) is outside the safe area")
        s, e = servo_angles(*j)
        if not within_limits(s, e):
            raise ValueError(f"point ({x:.1f}, {y:.1f}) is outside the servo limits")
        out.append((pulse(s), pulse(e)))
    return out
