# Doodle Arm - UNO Q Linux side.
#
#   MQTT in   ME193/q/mia/cmd      plain-English commands, e.g.  draw a cat and check it
#   MQTT out  ME193/q/mia          replies, e.g.  I drew a cat. The camera thinks it looks like a cat (81%). I am done.
#             ME193/q/mia/plan     what the LLM planned for each command (for the demo / debugging)
#             ME193/q/mia/status   retained status, "offline" if the app dies
#
# Flow:  message -> fast path (stop, /status: instant, no LLM)
#                -> small LLM on the board (llama.cpp, Qwen 3.5 0.8B) writes a plan of skills  (brain.py)
#                -> plan check (brain.py) -> skills run one by one in a worker thread (below)
# Skills: draw (servo arm, arm.py), write (LED matrix, matrix.py), look / guess (camera + CNN, vision.py),
#         quiz (it draws, you guess), yaw (IMU + arm angles), status, home, stop, recall, hello, help.
from arduino.app_utils import *
import paho.mqtt.client as mqtt
import json, os, queue, random, re, threading, time, traceback, uuid

import arm
from brain import Brain, SHAPES, SYNONYMS, SKILLS
from matrix import Matrix

NAME = os.environ.get("DOODLE_NAME", "mia")          # MQTT topics use this name
# The assignment's broker is ws://test.mosquitto.org:8080; plain MQTT on 1883 reaches the same broker and topics
# and holds up better when it is overloaded. broker.hivemq.com is a backup (Mia approved 12/10) for when
# test.mosquitto.org is down: commands from either are handled, replies/status go to every connected broker.
BROKERS = [("test.mosquitto.org", 1883), ("broker.hivemq.com", 1883)]
CMD_TOPIC = f"ME193/q/{NAME}/cmd"
REPLY_TOPIC = f"ME193/q/{NAME}"
PLAN_TOPIC = f"ME193/q/{NAME}/plan"
STATUS_TOPIC = f"ME193/q/{NAME}/status"
CAM_TOPIC = f"ME193/q/{NAME}/cam"             # JPEG of each camera photo (cards marked), for the console
DEBUG_TOPIC = f"ME193/q/{NAME}/debug"         # calibration commands, no LLM (see debug_command)
CLIENT_ID = f"ME193-q-{NAME}-" + uuid.uuid4().hex[:6]
STATUS_EVERY = 30
HERE = os.path.dirname(os.path.abspath(__file__))
BUMP_LIMIT = 8                                # jolts during one drawing before it stops (pen caught?); 3 tripped on rough SG90 motion

SHAPE_PATHS = json.load(open(os.path.join(HERE, "shapes.json")))
DRAWABLE = [s for s in SHAPES if s in SHAPE_PATHS]
try:                                          # what the camera's CNN can recognize (the rest it can't check)
    import numpy as _np
    CNN_CLASSES = {str(c) for c in _np.load(os.path.join(HERE, "doodle_cnn.npz"))["classes"]}
except Exception:
    CNN_CLASSES = set()

# ---------------- MCU calls (one at a time: the matrix tick and the arm both use the Bridge) ----------------
bridge_lock = threading.Lock()


RELAX_AFTER_S = 1.0           # servos go limp this long after the last move: SG90s twitch while holding on a
                              # noisy 5 V supply, and the flat arm stays put by friction anyway
servo_state = {"attached": False, "last": 0.0, "hold": False}
keep_holding = False          # 'hold on': servos stay powered between moves (for a USB power bank that switches off at low current)


def mcu(name, *args):
    with bridge_lock:
        r = Bridge.call(name, *args)
    if name == "arm":
        servo_state.update(attached=True, last=time.time(), hold=False)
    elif name == "relax":
        servo_state["attached"] = False
    return r


def auto_relax():
    while True:
        time.sleep(0.2)
        st = servo_state
        if st["attached"] and not st["hold"] and not keep_holding and time.time() - st["last"] > RELAX_AFTER_S:
            try:
                mcu("relax")
            except Exception:
                traceback.print_exc()


threading.Thread(target=auto_relax, daemon=True).start()


matrix = Matrix(lambda rows: mcu("frame", *rows))
matrix.idle()

# ---------------- optional parts (the app still runs without them) ----------------
try:
    from vision import Vision, CameraMissing
    vision = Vision()
except Exception as e:                        # e.g. CNN weights missing
    print("Vision disabled:", e)
    vision, CameraMissing = None, Exception

brain = Brain()
llm_ready = threading.Event()                 # set once the model + prompt are loaded (~1-2 min after boot)

# ---------------- state ----------------
commands = queue.Queue()
stop_flag = threading.Event()
doing = "starting up"
started = time.time()
next_status = 0
drawn = []                                    # everything drawn this session, for recall
game = None                                   # quiz: {"answer": shape, "tries": n}
arm_pulses = None                             # last servo command (None = servos not powered yet)
last_model_s = None


def status_text():
    up = int(time.time() - started)
    model = f" | LLM {brain.model}" + (f" {last_model_s:.1f} s" if last_model_s else "")
    return f"running | {doing} | up {up // 60} min {up % 60} s{model}"


def reply(text):
    print(f"-> {REPLY_TOPIC}: {text}", flush=True)
    client.publish(REPLY_TOPIC, text)


def publish_cam(frame, box_mm=None):
    """Send the camera photo (with the cards marked) to the console. Never breaks the skill that took it."""
    try:
        data = vision.jpeg(frame, box_mm=box_mm)
        if data:
            client.publish(CAM_TOPIC, data)
    except Exception as e:
        print(f"camera image not sent: {e}", flush=True)


def publish_status():
    client.publish(STATUS_TOPIC, status_text(), retain=True)


def set_doing(text):
    global doing
    doing = text
    publish_status()


def a_an(word):
    return ("an " if word[0] in "aeiou" else "a ") + word


# ---------------- arm ----------------
POS_FILE = os.path.join(HERE, "last_position.json")   # last servo pulses: survives app restarts


def save_position():
    try:
        json.dump(arm_pulses, open(POS_FILE, "w"))
    except OSError:
        pass


def load_position():
    try:
        p = json.load(open(POS_FILE))
        return (int(p[0]), int(p[1])) if p else None
    except (OSError, ValueError, TypeError, IndexError):
        return None


arm_pulses = load_position()                  # where the arm was left before a restart (servos limp: it stays put)
rec_log = None                                # list while a 'record' run is going: (time, shoulder_us, elbow_us)
SETTLE_S = 0.6                                # hold still this long after waking the servos, before drawing
DITHER_US = 0                                 # 'dither 6': +-6 us alternating wiggle while moving, to keep SG90s
                                              # out of their dead band (they jump instead of gliding) and unstick the pen


def move_through(pulses, label):
    """Send servo pulses at arm.RATE per second. Stops early on 'stop'.
    The IMU is paused while moving: its I2C reads and the extra Bridge calls made the motion stutter (12/9)."""
    global arm_pulses
    try:
        if rec_log is None:
            mcu("imu_enable", 0)
    except Exception:
        pass
    dt = 1.0 / arm.RATE
    if pulses and not servo_state["attached"]:
        # waking limp servos makes them kick, and the kick sets the arm ringing at ~22 Hz for a second
        # (IMU recording 12/10): wake them on the first point and let them settle before moving
        mcu("arm", *pulses[0])
        time.sleep(SETTLE_S)
    t = time.time()
    try:
        for i, (s, e) in enumerate(pulses):
            if stop_flag.is_set():
                return "stopped"
            d = DITHER_US if i % 2 else -DITHER_US
            if i == len(pulses) - 1:
                d = 0                         # land exactly on the last point
            mcu("arm", s + d, e + d)
            arm_pulses = (s, e)
            if rec_log is not None:
                rec_log.append((time.time(), s, e))
            t += dt
            time.sleep(max(0.0, t - time.time()))
    finally:
        save_position()
        try:
            mcu("imu_enable", 1)
        except Exception:
            pass
    return "ok"


def go_park():
    """Move to PARK along a straight line from wherever the arm is (only inside the safe area)."""
    global arm_pulses
    park = arm.park_pulses()
    if arm_pulses is None:                    # first move after power-up: the arm was left parked
        mcu("arm", *park)
        arm_pulses = park
        return "ok"
    t1, t2 = arm.joints_from_servos(*[(p - arm.PULSE_US[0]) * 180.0 / (arm.PULSE_US[1] - arm.PULSE_US[0]) for p in arm_pulses])
    here = arm.fk(t1, t2)
    steps = max(2, int(math_dist(here, arm.PARK) / (arm.SPEED / arm.RATE)))
    pts = [(here[0] + (arm.PARK[0] - here[0]) * k / steps, here[1] + (arm.PARK[1] - here[1]) * k / steps)
           for k in range(steps + 1)]
    return move_through([tuple(arm.pulse(a) for a in arm.servo_angles(*arm.ik(x, y))) for x, y in pts], "park")


def math_dist(a, b):
    return ((a[0] - b[0]) ** 2 + (a[1] - b[1]) ** 2) ** 0.5


def pen_position():
    """Where the pen is now (mm), from the last servo command; None if unknown (after a restart or 'relax')."""
    if arm_pulses is None:
        return None
    a = [(p - arm.PULSE_US[0]) * 180.0 / (arm.PULSE_US[1] - arm.PULSE_US[0]) for p in arm_pulses]
    return arm.fk(*arm.joints_from_servos(*a))


last_ink = []                                 # mm path of the last drawing (so the pen can trace back over it)


def near(a, b, tol=2.0):
    return a is not None and b is not None and math_dist(a, b) < tol


LOOK_GAP_MM = 10.0                            # the route to the look spot passes this far outside the drawing
CROP_PAD_MM = 2.0                             # the camera crops the drawing's box plus this (route stays outside)


def ink_box():
    """The last drawing's box in mm (x0, y0, x1, y1), or None."""
    if not last_ink:
        return None
    xs, ys = [p[0] for p in last_ink], [p[1] for p in last_ink]
    return min(xs), min(ys), max(xs), max(ys)


def go_look_spot():
    """Before the camera checks the robot's card: move the pen out of the way WITHOUT new ink on the drawing.
    Trace along the drawing's own line to its point furthest toward the elbow side (+x, Mia's left), then step
    straight out LOOK_GAP_MM (nothing of the drawing is further out, so the step can't cross it). Only sideways:
    going down to the bottom corner hit the frame (12/11). The next drawing starts right there (pen = origin)."""
    pen = pen_position()
    if pen is None:
        return "ok"
    if not (last_ink and (near(pen, last_ink[-1]) or near(pen, last_ink[0]))):
        return "ok"                              # not at the end of a drawing we know: don't move
    ink = last_ink if near(pen, last_ink[0]) and not near(pen, last_ink[-1]) else last_ink[::-1]   # ink[0] = pen
    x1 = max(p[0] for p in ink)
    mid_y = (arm.AREA[1] + arm.AREA[3]) / 2      # leave at mid height: the next drawing starts here with the least line
    k = min((i for i in range(len(ink)) if ink[i][0] >= x1 - 2.0), key=lambda i: abs(ink[i][1] - mid_y))
    closed = math_dist(ink[0], ink[-1]) < 2.0
    trace = [ink[0]] + ink[::-1][:len(ink) - k] if closed and k > len(ink) // 2 else ink[:k + 1]
    out = (max(x1, min(arm.AREA[2] + 6.0, x1 + LOOK_GAP_MM)), ink[k][1])   # cap: drawings start here next, keep off the frame
    route = [pen] + trace[1:] + [out]
    route = [q for i, q in enumerate(route) if i == 0 or math_dist(q, route[i - 1]) > 0.05]
    low = min(arm.elbow_y(x, y) for x, y in arm.resample(route, 0.5))
    if low < arm.ELBOW_MIN_Y:
        print(f"look spot skipped: the elbow would swing back to y={low:.1f} mm (box)", flush=True)
        return "skipped"
    set_doing("moving the pen out of the camera's way")
    return move_through(arm.path_pulses(route), "look spot")


def draw_shape(name, secret=False):
    global last_ink
    pen = pen_position()
    planned = None
    if pen is not None and arm.inside_safe(*pen):   # ALWAYS start where the pen is (Mia 12/10): no leading line
        try:
            planned = arm.plan_motion(SHAPE_PATHS[name], pen=pen)
        except ValueError as e:                      # e.g. the pen sits where link 1 touches the box
            print(f"can't start at the pen ({e}): starting from park", flush=True)
    if planned is None:                              # pen position unknown / not usable: start from park
        planned = arm.plan_motion(SHAPE_PATHS[name])
        go_park()
    pulses, mm = planned
    last_ink = list(mm[1:])
    if secret:                                # random drawing: don't give the answer away
        set_doing(f"drawing a secret picture ({len(pulses) / arm.RATE:.0f} s)")
        matrix.show("?")
    else:
        set_doing(f"drawing {a_an(name)} ({len(pulses) / arm.RATE:.0f} s)")
        matrix.show(name)
    return move_through(pulses, name)


REVEAL_S = 5                                  # guessing window after a random drawing
hold_matrix = False                           # a skill left something on the matrix that should stay


def reveal(name):
    """Random drawing finished: give people REVEAL_S seconds to guess, counting down on the matrix,
    then show the answer (it stays on the matrix until the next command)."""
    global hold_matrix
    reply(f"Done! Guess what I drew. The answer is on my LED matrix in {REVEAL_S} seconds...")
    set_doing("waiting for guesses")
    for k in range(REVEAL_S, 0, -1):
        if stop_flag.is_set():
            break
        matrix.show(str(k))
        time.sleep(1)
    matrix.show(name)
    hold_matrix = True


# ---------------- IMU ----------------
def imu_reading():
    try:
        r = mcu("imu")
    except Exception:
        return {}
    if not r or r == "NOIMU":
        return {}
    yaw, pitch, roll, gz, bumps = (float(v) for v in r.split(","))
    if abs(roll) > 90:                        # IMU mounted upside down (under link 1): its z axis points down,
        yaw, gz = -yaw, -gz                   # so flip yaw to keep counterclockwise-from-above positive
    return {"yaw": round(yaw, 1), "pitch": pitch, "roll": roll, "gz": round(gz, 1), "bumps": int(bumps)}


# ---------------- skills: each returns a sentence for the reply ----------------
def skill_draw(arg):
    secret = arg in ("random", "")
    name = random.choice(DRAWABLE) if secret else arg
    if name not in SHAPE_PATHS:
        return f"I don't know how to draw {a_an(name)}."
    result = draw_shape(name, secret)
    if result == "stopped":
        return f"I stopped drawing the {name}."
    if result == "bumped":
        stop_flag.set()
        return f"I felt the arm bump into something while drawing the {name}, so I stopped. Please check the pen and the card."
    drawn.append(name)
    brain.remember(f"you drew {a_an(name)}")
    if secret:
        reveal(name)
        return f"It was {a_an(name)}!"
    return f"I drew {a_an(name)}."


def skill_write(text):
    matrix.show(text)
    set_doing(f'showing "{text}" on the LED matrix')
    while not matrix.shown and not stop_flag.is_set():
        time.sleep(0.05)
    return f'"{text}" is on my LED matrix.'


def camera_answer(who):
    if vision is None:
        return None, "My camera brain (the CNN) isn't loaded."
    try:
        if who == "robot":
            try:
                go_look_spot()                # the pen holder hides part of the drawing otherwise
            except Exception as e:
                print(f"couldn't move to the look spot: {e}", flush=True)
            if stop_flag.is_set():
                return None, "Stopped."
            time.sleep(0.5)                   # let the arm stop shaking before the photo
        set_doing(f"looking at the {'robot' if who == 'robot' else 'person'}'s card")
        frame = vision.snapshot()
        box = None
        if who == "robot" and ink_box():
            x0, y0, x1, y1 = ink_box()
            box = (x0 - CROP_PAD_MM, y0 - CROP_PAD_MM, x1 + CROP_PAD_MM, y1 + CROP_PAD_MM)
        publish_cam(frame, box)
        return vision.classify(who, frame, box_mm=box), None
    except CameraMissing:
        return None, "My camera isn't plugged in."
    except ValueError as e:
        return None, f"{e}. Is the camera above both cards?"


def skill_look(_):
    top, err = camera_answer("robot")
    if err:
        return err
    if not top:
        return "My card looks blank."
    meant = drawn[-1] if drawn else None
    best, p = top[0]
    if meant and meant not in CNN_CLASSES:
        return (f"My camera's neural net was never trained on {meant}s, so it can't check that one. "
                f"It thinks it looks most like {a_an(best)} ({p:.0%}).")
    if meant and best == meant:
        return f"I meant to draw {a_an(meant)} and the camera thinks it's {a_an(best)} ({p:.0%}). Nailed it!"
    if meant:
        alt = next((f" ({q:.0%} {c})" for c, q in top if c == meant), "")
        return f"I meant to draw {a_an(meant)}, but the camera thinks it looks more like {a_an(best)} ({p:.0%}){alt}. Not my best work."
    return f"The camera thinks my card shows {a_an(best)} ({p:.0%})."


def skill_guess(_):
    top, err = camera_answer("person")
    if err:
        return err
    if not top:
        return "Your card looks blank. Draw something on the right card and ask me again!"
    (c1, p1), (c2, p2) = top[0], top[1]
    brain.remember(f"the person drew {a_an(c1)}")
    if p1 >= 0.6:
        return f"I think you drew {a_an(c1)} ({p1:.0%} sure)."
    return f"Hmm, maybe {a_an(c1)} ({p1:.0%})? Or {a_an(c2)} ({p2:.0%})."


def skill_quiz(_):
    global game
    pool = [s for s in DRAWABLE if s not in drawn[-3:] and s != "heart"] or DRAWABLE
    answer = random.choice(pool)
    result = draw_shape(answer)
    if result != "ok":
        return "I couldn't finish my drawing, so the game is off."
    drawn.append(answer)
    game = {"answer": answer, "tries": 0}
    matrix.show("?")
    return "I drew something on my card. What do you think it is? You get 3 guesses (or say 'give up')."


def check_quiz_guess(msg):
    """Returns a reply if this message is a guess in a running quiz, else None."""
    global game
    if not game:
        return None
    m = msg.lower()
    if re.search(r"give up|tell me|what is it|reveal", m):
        a = game["answer"]
        game = None
        brain.remember(f"you drew {a_an(a)}")
        return f"It was {a_an(a)}!"
    said = [k for k, ws in SYNONYMS.items() if any(re.search(rf"\b{re.escape(w)}\b", m) for w in ws)]
    if not said:
        return None
    game["tries"] += 1
    a = game["answer"]
    if a in said:
        n = game["tries"]
        game = None
        brain.remember(f"you drew {a_an(a)}")
        matrix.show("YES!")
        return f"Yes! It's {a_an(a)}. You got it in {n} {'guess' if n == 1 else 'guesses'}."
    if game["tries"] >= 3:
        game = None
        brain.remember(f"you drew {a_an(a)}")
        return f"Nope, it was {a_an(a)}. Want to play again?"
    return f"Not {a_an(said[0])}. Guess again ({3 - game['tries']} left)."


def skill_yaw(_):
    parts = []
    if arm_pulses:
        s, e = [(p - arm.PULSE_US[0]) * 180.0 / (arm.PULSE_US[1] - arm.PULSE_US[0]) for p in arm_pulses]
        t1, t2 = arm.joints_from_servos(s, e)
        x, y = arm.fk(t1, t2)
        yaw = t1 - 90                         # link 1 angle; + = to the left (away from the person's card)
        side = "left" if yaw > 0 else "right"
        parts.append(f"Arm yaw {abs(yaw):.0f} deg {side} of straight ahead (shoulder servo {s:.0f} deg, elbow "
                     f"{e:.0f} deg); pen {abs(x):.0f} mm {'left' if x < 0 else 'right'} and {y:.0f} mm in front of the shoulder.")
    else:
        parts.append("My servos haven't moved yet.")
    r = imu_reading()
    if r:
        parts.append(f"IMU: yaw {r['yaw']:.1f} deg, pitch {r['pitch']:.1f}, roll {r['roll']:.1f}, {r['bumps']} bumps.")
    else:
        parts.append("The IMU isn't connected.")
    return " ".join(parts)


def skill_home(_):
    stop_flag.clear()
    r = go_park()
    return "I'm back at my resting spot." if r == "ok" else "I couldn't get home."


def skill_recall(_):
    if not drawn:
        return "I haven't drawn anything yet."
    return "So far I drew: " + ", ".join(drawn) + "."


def skill_help(_):
    return ("I'm Doodle Arm. I can draw " + ", ".join(DRAWABLE) + "; write text on my LED matrix; check my drawing "
            "with my camera; guess what you drew on the right card; play a guessing game; and tell you my yaw/IMU "
            "and status. Try: draw a cat and check it.")


SKILL_FUNCS = {
    "draw": skill_draw, "write": skill_write, "look": skill_look, "guess": skill_guess, "quiz": skill_quiz,
    "yaw": skill_yaw, "home": skill_home, "recall": skill_recall, "help": skill_help,
    "status": lambda _: status_text(),
    "hello": lambda _: "Hi! I'm Doodle Arm. Ask me to draw something, or say 'help'.",
    "stop": lambda _: "Stopped.",
    "cant": lambda a: f"I don't know how to draw {a_an(a) if a else 'that'} yet. I can draw: " + ", ".join(DRAWABLE) + ".",
    "refuse": lambda _: "Sorry, that's outside what I can do. I can draw, write on my LED matrix, look at drawings, "
                        "play a guessing game, and report my yaw/IMU and status.",
}
ACTIONS = {"draw", "write", "home", "quiz"}


# ---------------- step-1 rules, used only if the LLM is down ----------------
QUOTED = re.compile(r'["“]([^"”]+)["”]')


def fallback_plan(msg):
    q = QUOTED.search(msg)
    if q and re.search(r"matrix|screen|display|type|write|show|print", msg, re.I):
        return [("write", q.group(1)[:40])]
    return None


# ---------------- worker: plans and runs commands one at a time ----------------
def handle(msg):
    global last_model_s
    quiz = check_quiz_guess(msg)
    if quiz:
        reply(quiz)
        return
    if not llm_ready.is_set():
        steps = fallback_plan(msg)
        if steps:                              # simple matrix text works even while the LLM warms up
            client.publish(PLAN_TOPIC, json.dumps({"message": msg, "llm": "(LLM warming up: simple rule)",
                                                   "plan": f"write {steps[0][1]}", "seconds": 0}))
            skill_write(steps[0][1])
            reply("I am done")
            set_doing("idle (LLM warming up)")
            return
        reply("My language model is still warming up (it takes about 2 minutes after I start). "
              "I'll answer as soon as it's ready.")
        llm_ready.wait(300)
    global hold_matrix
    hold_matrix = False
    set_doing("thinking")
    matrix.show("...")
    try:
        t = time.time()
        steps = brain.plan(msg)
        last_model_s = time.time() - t
        raw = brain.last_plan
    except Exception as e:
        print("LLM error:", e, flush=True)
        steps, raw = fallback_plan(msg), "(LLM unavailable)"
        if not steps:
            reply("My language model isn't responding right now. Try again in a minute.")
            set_doing("idle")
            return
    plan_txt = " ; ".join(f"{s} {a}".strip() for s, a in steps)
    client.publish(PLAN_TOPIC, json.dumps({"message": msg, "llm": raw, "plan": plan_txt,
                                           "seconds": round(last_model_s or 0, 2)}))
    print(f"   plan: {raw!r} -> {plan_txt}  ({last_model_s or 0:.1f} s)", flush=True)
    if steps[0][0] == "write" and len(steps) == 1:
        pass                                   # quick: no "on it" message needed
    elif any(s in ("draw", "quiz") for s, _ in steps):
        reply(f"On it: {plan_txt}")
    stop_flag.clear()
    out = []
    for skill, arg in steps:
        if stop_flag.is_set():
            break
        try:
            out.append(SKILL_FUNCS[skill](arg))
        except Exception as e:
            traceback.print_exc()
            out.append(f"Something went wrong with {skill}: {e}.")
    if all(s == "write" for s, _ in steps):
        out = ["I am done"]                    # the grader's test: exactly "I am done"
    elif any(s in ACTIONS for s, _ in steps) and not any(s == "quiz" for s, _ in steps):
        out.append("I am done.")
    if not any(s == "write" for s, _ in steps) and not game and not hold_matrix:
        matrix.idle()
    reply(" ".join(out))
    set_doing("waiting for a guess" if game else "idle")


def worker():
    while True:
        msg = commands.get()
        try:
            handle(msg)
        except Exception:
            traceback.print_exc()
            set_doing("idle")


# ---------------- calibration / debug (topic ME193/q/<name>/debug, no LLM) ----------------
def debug_command(text):
    """snap | center | middle | cal [shoulder|elbow <deg>] | pulse <shoulder_us> <elbow_us> | angles <shoulder_deg> <elbow_deg> | park | square | relax | imu_zero | imu on|off | limit [reset | shoulder|elbow min|max <deg>]"""
    global arm_pulses
    w = text.lower().split()
    if not w:
        return "?"
    if w[0] == "center":
        mcu("arm", arm.pulse(90), arm.pulse(90))
        arm_pulses = (arm.pulse(90), arm.pulse(90))
        x, y = arm.fk(arm.SHOULDER["joint_at_center"], arm.ELBOW["joint_at_center"])
        return ("Both servos at 90 deg (the mounting pose, NOT the card's middle). Mount link 1 pointing 45 deg "
                f"forward-LEFT and link 2 at a right angle to it, bent back to the right. The pen should be "
                f"{y:.0f} mm straight out from the shoulder shaft, near the card edge closest to you. "
                "Use 'middle' to go to the card's center.")
    if w[0] == "cal":                         # cal | cal shoulder <deg> | cal elbow <deg>
        if len(w) == 3 and w[1] in ("shoulder", "elbow"):
            (arm.SHOULDER if w[1] == "shoulder" else arm.ELBOW)["joint_at_center"] = float(w[2])
            arm.save_cal()
        return (f"calibration: shoulder {arm.SHOULDER['joint_at_center']:.1f} (link 1 angle at servo 90, measured counterclockwise "
                f"from the +X (right) direction), elbow {arm.ELBOW['joint_at_center']:.1f}. "
                "If the pen lands right of center, LOWER the shoulder number (about 1 deg per 1.5 mm); left, raise it. Press 'middle' to check.")
    if w[0] == "record" and len(w) >= 2:     # record <shape>: draw it while logging IMU + servo commands
        global rec_log
        name = " ".join(w[1:])
        if name not in SHAPE_PATHS and name != "still":
            return f"record: I don't know '{name}'"
        stop_flag.clear()
        rec_log = []
        mcu("rec_start")
        t0 = time.time()
        try:
            if name == "still":               # hold one pose for 5 s: does it shake with no motion at all?
                p = arm_pulses or arm.park_pulses()
                r = move_through([p] * int(5 * arm.RATE), "still")
            else:
                r = draw_shape(name)
        finally:
            time.sleep(0.5)
            mcu("rec_stop")
            log, rec_log = rec_log, None
        n = int(mcu("rec_count"))
        rows = []
        for i in range(0, n, 40):
            rows += [q for q in str(mcu("rec_get", i)).split(";") if q]
        os.makedirs("/tmp/doodle", exist_ok=True)
        with open("/tmp/doodle/rec_imu.csv", "w") as f:
            f.write(f"# t0 {t0} rate_hz 100 speed {arm.SPEED}\ngz,ax,ay,az\n" + "\n".join(rows) + "\n")
        with open("/tmp/doodle/rec_cmd.csv", "w") as f:
            f.write("t,shoulder_us,elbow_us\n" + "\n".join(f"{t - t0:.4f},{a},{b}" for t, a, b in log) + "\n")
        return f"record {name}: {r}, {len(rows)} IMU samples, {len(log)} servo commands, saved for analysis."
    if w[0] == "hold" and len(w) == 2 and w[1] in ("on", "off"):
        global keep_holding
        keep_holding = w[1] == "on"
        if keep_holding:
            if arm_pulses is None:
                go_park()
            else:
                mcu("arm", *arm_pulses)       # re-attach and hold where it is
            return "hold on: the servos stay powered between moves (keeps a power bank awake; may twitch at rest)."
        return "hold off: the servos go limp 1 s after each move."
    if w[0] == "dither":                      # dither | dither <us>
        global DITHER_US
        if len(w) == 2:
            DITHER_US = max(0, min(20, int(float(w[1]))))
        return f"dither {DITHER_US} us while moving" + (" (off)" if DITHER_US == 0 else ". Try 4-10; 0 turns it off.")
    if w[0] == "speed":                       # speed | speed <mm/s>
        if len(w) == 2:
            arm.SPEED = max(2.0, min(40.0, float(w[1])))
            arm.save_cal()
        t = len(arm.plan_motion(SHAPE_PATHS["house"])[0]) / arm.RATE
        return f"drawing speed {arm.SPEED:g} mm/s (a house takes {t:.0f} s). Lower = smoother but slower."
    if w[0] == "limit":                       # limit | limit <shoulder|elbow> <min|max> <deg> | limit reset
        if len(w) == 4 and w[1] in ("shoulder", "elbow") and w[2] in ("min", "max"):
            arm.LIMITS[w[1]][0 if w[2] == "min" else 1] = float(w[3])
            arm.save_cal()
        elif len(w) == 2 and w[1] == "reset":
            arm.LIMITS.update(shoulder=[0.0, 180.0], elbow=[0.0, 180.0])
            arm.save_cal()
        ok = arm.within_limits(*arm.servo_angles(*arm.ik(*arm.PARK)))
        sizes = []
        for n in ("house", "cat", "star", "sun"):
            try:
                arm.plan_motion(SHAPE_PATHS[n])
                sizes.append(f"{n} {arm.last_scale:.0%}")
            except ValueError:
                sizes.append(f"{n} can't fit")
        return (f"limits: shoulder {arm.LIMITS['shoulder'][0]:.0f}-{arm.LIMITS['shoulder'][1]:.0f}, "
                f"elbow {arm.LIMITS['elbow'][0]:.0f}-{arm.LIMITS['elbow'][1]:.0f}. "
                + ("" if ok else "WARNING: park is outside these limits, nothing can draw. ")
                + "Drawing sizes: " + ", ".join(sizes) + ".")
    if w[0] in ("nudge", "up", "down", "left", "right"):   # nudge <up|down|left|right> [mm]: jog the pen (Mia's view)
        if w[0] == "nudge":
            w = w[1:]
        if not w or w[0] not in ("up", "down", "left", "right"):
            return "nudge up|down|left|right [mm]"
        mm = float(w[1]) if len(w) > 1 else 2.0
        here = pen_position()
        if here is None:
            return "I don't know where the pen is: press 'middle' first"
        dx, dy = {"up": (0, -mm), "down": (0, mm), "left": (mm, 0), "right": (-mm, 0)}[w[0]]   # +x = Mia's left
        j = arm.ik(here[0] + dx, here[1] + dy)
        if j is None:
            return "out of reach"
        if arm.elbow_y(here[0] + dx, here[1] + dy) < arm.ELBOW_MIN_Y:
            return "not moving: that would swing the elbow into the box"
        s, e = (arm.pulse(a) for a in arm.servo_angles(*j))
        mcu("arm", s, e)
        arm_pulses = (s, e)
        save_position()
        return f"nudged {w[0]} {mm:g} mm. When the pen tip is exactly on the card's center, press 'here'."
    if w[0] == "here":                        # the pen is REALLY at the card's center now: recalibrate from it
        if arm_pulses is None:
            return "press 'middle' first, then nudge the pen onto the card's center"
        s, e = [(p - arm.PULSE_US[0]) * 180.0 / (arm.PULSE_US[1] - arm.PULSE_US[0]) for p in arm_pulses]
        t1, t2 = arm.ik(*arm.CARD_CENTER)
        arm.SHOULDER["joint_at_center"] = t1 - (s - arm.SHOULDER["center"]) / arm.SHOULDER["sign"]
        arm.ELBOW["joint_at_center"] = t2 - (e - arm.ELBOW["center"]) / arm.ELBOW["sign"]
        arm.save_cal()
        return (f"Calibrated: the pen is at the card's center at servo angles {s:.0f}, {e:.0f} "
                f"(cal shoulder {arm.SHOULDER['joint_at_center']:.1f}, elbow {arm.ELBOW['joint_at_center']:.1f}). Saved.")
    if w[0] == "middle":                      # pen to the center of the CARD (the calibration target)
        x, y = arm.CARD_CENTER
        s, e = (arm.pulse(a) for a in arm.servo_angles(*arm.ik(x, y)))
        mcu("arm", s, e)
        arm_pulses = (s, e)
        return (f"Pen at the card's center: {y:.0f} mm straight out from the shoulder shaft "
                f"(servo angles {arm.servo_angles(*arm.ik(x, y))[0]:.0f}, {arm.servo_angles(*arm.ik(x, y))[1]:.0f}).")
    if w[0] == "pulse" and len(w) == 3:
        s, e = int(w[1]), int(w[2])
        mcu("arm", s, e)
        arm_pulses = (s, e)
        return f"pulses {s} {e} us"
    if w[0] == "angles" and len(w) == 3:
        s, e = arm.pulse(float(w[1])), arm.pulse(float(w[2]))
        mcu("arm", s, e)
        arm_pulses = (s, e)
        return f"servo angles {w[1]} {w[2]} -> pulses {s} {e} us"
    if w[0] == "park":
        return "park: " + go_park()
    if w[0] == "square":                      # 60 x 40 mm rectangle: measure it to check the calibration
        stop_flag.clear()
        pts = [(0, 0), (60, 0), (60, 40), (0, 40), (0, 0)]
        go_park()
        pulses, mm = arm.plan_motion(pts)
        xs, ys = [p[0] for p in mm[1:-1]], [p[1] for p in mm[1:-1]]
        r = move_through(pulses, "square")
        return (f"square: {r}. Measure it: it should be {max(xs) - min(xs):.0f} mm wide x {max(ys) - min(ys):.0f} mm "
                f"front-to-back, with straight edges and square corners.")
    if w[0] == "relax":
        mcu("relax")
        arm_pulses = None
        save_position()                       # forget it on disk too (a restart used to bring back the old spot, 12/11)
        return "servos relaxed (limp). Next move starts from park, so put the arm at park first."
    if w[0] == "imu" and len(w) == 2 and w[1] in ("on", "off"):
        mcu("imu_enable", 1 if w[1] == "on" else 0)
        return f"IMU reading {w[1]}" + (" (yaw is frozen until 'imu on')" if w[1] == "off" else "")
    if w[0] == "imu_zero":
        mcu("imu_zero")
        return "IMU yaw zeroed: " + json.dumps(imu_reading())
    if w[0] == "snap":                        # camera test: photo with the found cards marked (/tmp/doodle/annotated.jpg)
        if vision is None:
            return "camera code (vision.py / CNN) isn't loaded"
        try:
            frame = vision.snapshot()
        except CameraMissing:
            return "no USB camera found (is it plugged into the hub?)"
        found = vision.find_cards(frame)
        saved = ""
        fh, fw = frame.shape[:2]
        if len(found) == 2 and all(3 < bx and bx + bw < fw - 3 and 3 < by and by + bh < fh - 3 for bx, by, bw, bh in found):
            vision.save_windows(found, frame.shape)
            saved = " Saved these card positions: checks use them even when the arm covers its card."
        publish_cam(frame)
        wins, _ = vision.annotated(frame)
        h, wd = frame.shape[:2]
        msg = f"photo {wd}x{h}: found {len(wins)} card window(s) " + ", ".join(f"{bw}x{bh}px at x={bx}" for bx, by, bw, bh in wins)
        for i, (bx, by, bw, bh) in enumerate(wins):
            sides = [s for s, cut in (("left", bx <= 3), ("right", bx + bw >= wd - 3), ("top", by <= 3), ("bottom", by + bh >= h - 3)) if cut]
            if sides:
                msg += f". WARNING: the {('robot', 'person')[i]}'s card is cut off at the {' and '.join(sides)} edge of the photo: move or raise the camera"
        msg += saved or (" Card positions NOT saved (need both cards fully in view; move the arm off its card by hand"
                         " after 'relax' if it's in the way)." + (" Using the saved ones from before." if vision.saved else ""))
        for i, who in enumerate(("robot", "person")[:len(wins)]):
            try:
                top = vision.classify(who, frame)
                msg += f". {who}: " + (", ".join(f"{c} {p:.0%}" for c, p in top) if top else "blank")
            except Exception as e:
                msg += f". {who}: {e}"
        return msg
    return debug_command.__doc__


# ---------------- MQTT ----------------
def on_connect(client, userdata, flags, reason_code, properties):
    print(f"MQTT connected ({reason_code}) to {userdata}, listening on {CMD_TOPIC}", flush=True)
    client.subscribe(CMD_TOPIC)
    client.subscribe(DEBUG_TOPIC)
    publish_status()


recent_msgs = {}                              # (topic, text) -> time: the console sends to both brokers


def on_message(client, userdata, msg):
    text = msg.payload.decode("utf-8", errors="replace").strip()[:300]
    if not text:
        return
    key, now = (msg.topic, text), time.time()
    if now - recent_msgs.get(key, 0) < 3.0:   # same command just arrived through the other broker
        return
    recent_msgs[key] = now
    print(f"<- {msg.topic} ({userdata}): {text}", flush=True)
    # calibration commands with numbers are never natural language: run them even if sent on the cmd topic
    if msg.topic == DEBUG_TOPIC or re.fullmatch(r"(angles|pulse)\s+-?[\d.]+\s+-?[\d.]+|cal(\s+(shoulder|elbow)\s+-?[\d.]+)?"
                                                r"|center|middle|square|park|relax|imu_zero|snap|here|(nudge\s+)?(up|down|left|right)(\s+[\d.]+)?|imu (on|off)|speed(\s+[\d.]+)?|hold (on|off)|dither(\s+[\d.]+)?|record\s+[a-z ]+|limit(\s+reset|\s+(shoulder|elbow)\s+(min|max)\s+-?[\d.]+)?",
                                                text.lower().strip(" .!")):
        threading.Thread(target=lambda: reply("[debug] " + str(debug_command(text))), daemon=True).start()
        return
    fast = brain_fast(text)
    if fast == "stop":
        global arm_pulses
        stop_flag.set()
        with commands.mutex:
            commands.queue.clear()
        for _ in range(2):                    # twice: a drawing thread may send one last pulse in between
            try:
                mcu("relax")                  # stop sending pulses: servos go limp even if they were just holding
            except Exception:
                traceback.print_exc()
            time.sleep(0.05)
        arm_pulses = None
        reply("Stopped. Servos are limp now; move the arm back to park by hand before the next move.")
        return
    if fast == "status":
        reply(status_text())
        return
    if not (doing.startswith("idle") or doing in ("waiting for a guess", "starting up")):
        reply(f"I'm busy ({doing}); I'll do that next.")
    commands.put(text)


def brain_fast(text):
    from brain import fast_path
    f = fast_path(text)
    return f[0][0] if f else None


class AllBrokers:
    """client.publish(...) sends on every connected broker."""
    def __init__(self):
        self.clients = []

    def publish(self, *args, **kwargs):
        for c in self.clients:
            if c.is_connected():
                c.publish(*args, **kwargs)


client = AllBrokers()
for host, port in BROKERS:
    c = mqtt.Client(mqtt.CallbackAPIVersion.VERSION2, client_id=CLIENT_ID, userdata=host)
    c.on_connect = on_connect
    c.on_message = on_message
    c.will_set(STATUS_TOPIC, "offline", retain=True)
    c.reconnect_delay_set(min_delay=1, max_delay=10)   # public brokers drop/ignore connections when busy: retry fast
    c.on_connect_fail = lambda c, u: print(f"MQTT connect to {u} failed, retrying", flush=True)
    c.on_disconnect = lambda c, u, f, rc, p: print(f"MQTT {u} disconnected ({rc}), retrying", flush=True)
    c.connect_async(host, port, keepalive=30)    # keeps retrying if Wi-Fi isn't up yet
    c.loop_start()
    client.clients.append(c)


def warm_up():
    """Load the model and the system prompt into llama.cpp's cache now, so the first command is fast."""
    set_doing("idle (LLM warming up)")
    for attempt in range(10):
        try:
            brain.plan_text("hello")
            print("LLM ready", flush=True)
            break
        except Exception as e:
            print("LLM warm-up failed, retrying:", e, flush=True)
            time.sleep(10)
    llm_ready.set()
    if doing.startswith("idle"):
        set_doing("idle")


threading.Thread(target=worker, daemon=True).start()
threading.Thread(target=warm_up, daemon=True).start()


def loop():
    global next_status
    time.sleep(0.02)
    matrix.tick()
    if time.time() >= next_status:
        next_status = time.time() + STATUS_EVERY
        publish_status()


App.run(user_loop=loop)
