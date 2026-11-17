"""Walk the real LEGO beam walker in a straight line, using the Double Motor's own IMU.

This is the real-robot version of the MuJoCo drive-straight policy. Like the simulated policy it looks at
  * its heading (the Double Motor's yaw), and
  * how far it has drifted sideways from its starting line (estimated from heading and walking speed),
and 20 times a second it sets one speed for each leg. If it turns right it speeds up the right leg and slows the
left one, and the further it has drifted the more it steers back toward the line. (The simulated policy is a
trained neural network. This one is a hand-tuned rule built from the same reward idea, because the LEGO motor can't
measure the body speeds the network needs.)

Run it from the ME193 folder on your laptop, Bluetooth on, robot on the floor pointing where it should go.
Keep the robot STILL while it connects (the yaw is zeroed then).

    le-venv/bin/python MuJoCo/real_robot/walk_straight.py                  # walk straight for 10 s
    le-venv/bin/python MuJoCo/real_robot/walk_straight.py --open-loop      # same speed, no steering (to compare)
    le-venv/bin/python MuJoCo/real_robot/walk_straight.py --speed 40 --seconds 20
    le-venv/bin/python MuJoCo/real_robot/walk_straight.py --fake           # no robot: test with a pretend one

Before steering, it spins briefly left and back to learn which way the legs turn it, so it works whichever way
the Double Motor is mounted. Every run saves a CSV in MuJoCo/real_robot/logs/ (time, heading, drift estimate,
leg speeds) and prints a once-a-second table like the simulation's policy_walk_table.txt.
Ctrl+C stops the motors.
"""
import argparse
import csv
import math
import random
import sys
import time
from datetime import datetime
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent.parent))          # ME193/, where lelib.py lives

# ---- settings you may want to tune --------------------------------------------------------------------
SPEED = 50            # base leg speed, -100..100 (negative walks the other way)
SECONDS = 10.0        # how long to walk (the simulation's videos are 10 s)
LOOP_HZ = 20          # how often it reads the IMU and sets new speeds
WALK_MPS = 0.04       # roughly how fast it walks (m/s); only used to estimate the sideways drift
KP = 1.2              # leg-speed difference (out of 100) per degree of heading error
KD = 0.15             # ... per degree/second of turning (damps the wobble)
K_LINE = 400.0        # degrees of heading to aim back toward the line, per metre of sideways drift
MAX_AIM = 20.0        # never aim more than this many degrees off straight to get back to the line
MAX_TURN = 40         # never make the two leg speeds differ by more than 2x this
SMOOTH = 0.3          # heading smoothing, 0..1 (the legs make the body rock; higher = smoother but slower)
SPIN_SPEED = 40       # leg speed for the short spin that learns the steering direction
SPIN_SECONDS = 0.8
IMU_INTERVAL_MS = 20  # how often the Double Motor sends IMU readings
# -------------------------------------------------------------------------------------------------------


def wrap(deg):
    """Any angle -> -180..180."""
    return (deg + 180.0) % 360.0 - 180.0


class RealRobot:
    def __init__(self, card):
        from lelib import doubleMotor
        print("Connecting to the Double Motor (keep the robot still)...")
        self.m = doubleMotor()
        self.m.connect(card_serial=card, device_notification_delay=IMU_INTERVAL_MS)
        t0 = time.time()
        while math.isnan(self._raw_yaw()):
            if time.time() - t0 > 5:
                raise RuntimeError("no IMU readings from the Double Motor")
            time.sleep(0.05)
        time.sleep(0.5)
        self.m.reset_heading()
        time.sleep(0.3)
        print("Connected. Heading zeroed.")

    def _raw_yaw(self):
        try:
            return self.m.yaw()        # degrees, + = clockwise
        except Exception:
            return float("nan")

    def yaw(self):
        return self._raw_yaw()

    def drive(self, left, right):
        self.m.movement_move_tank(int(round(left)), int(round(right)), blocking=False)

    def stop(self):
        try:
            self.m.movement_move_tank(0, 0, blocking=False)
            self.m.stop()
        except Exception:
            pass


class FakeRobot:
    """A pretend robot for testing without hardware: legs that are not quite equal (so it drifts), body rocking,
    and IMU noise. The steering direction is random, like a motor mounted either way round."""

    def __init__(self, card=None):
        self.h, self.t = 0.0, time.time()
        self.left = self.right = 0.0
        self.sign = random.choice([-1, 1])
        self.bias = random.uniform(-6, 6)          # deg/s of drift at full speed: unequal legs
        print(f"Fake robot (steering sign {self.sign:+d}, drift {self.bias:+.1f} deg/s at full speed)")

    def _step(self):
        now = time.time()
        dt, self.t = now - self.t, now
        turn = self.sign * (self.left - self.right) * 0.9 + self.bias * (self.left + self.right) / 200
        self.h += turn * dt

    def yaw(self):
        self._step()
        rock = 8 * math.sin(2 * math.pi * 1.5 * time.time()) if (self.left or self.right) else 0
        return wrap(self.h + rock + random.gauss(0, 1))

    def drive(self, left, right):
        self._step()
        self.left, self.right = left, right

    def stop(self):
        self.drive(0, 0)


def learn_steering(robot):
    """Spin a little to the robot's left with (-S, +S) and back. Returns +1 if that spin makes the yaw go DOWN
    (counter-clockwise, as lelib says), so 'speed up the right leg' turns left, else -1."""
    print("Learning which way the legs steer: short spin and back...")

    def spin(left, right):
        start = robot.yaw()
        t_end = time.time() + SPIN_SECONDS
        while time.time() < t_end:
            robot.drive(left, right)
            time.sleep(1 / LOOP_HZ)
        robot.drive(0, 0)
        time.sleep(0.4)
        return wrap(robot.yaw() - start)

    change = spin(-SPIN_SPEED, SPIN_SPEED)
    spin(SPIN_SPEED, -SPIN_SPEED)                  # undo it
    if abs(change) < 5:
        print(f"  The spin only changed the heading {change:+.1f} deg, so the direction is a guess. If the robot "
              "steers the WRONG way, run again with --flip.")
    sign = 1 if change < 0 else -1
    print(f"  (-{SPIN_SPEED}, +{SPIN_SPEED}) changed the heading {change:+.1f} deg -> steering sign {sign:+d}")
    return sign


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--speed", type=float, default=SPEED, help=f"base leg speed -100..100 (default {SPEED})")
    ap.add_argument("--seconds", type=float, default=SECONDS)
    ap.add_argument("--open-loop", action="store_true", help="no steering: both legs at --speed (for comparison)")
    ap.add_argument("--flip", action="store_true", help="steer the other way (if the spin test guessed wrong)")
    ap.add_argument("--card", type=int, default=None, help="Double Motor connection card serial (default: first found)")
    ap.add_argument("--fake", action="store_true", help="no hardware: drive a pretend robot")
    a = ap.parse_args()

    robot = (FakeRobot if a.fake else RealRobot)(a.card)
    log_rows = []
    try:
        sign = 1
        if not a.open_loop:
            sign = learn_steering(robot)
            if a.flip:
                sign = -sign
            time.sleep(0.5)
        start_yaw = robot.yaw()                    # "straight" = the way it points now
        print(f"Walking {'with NO steering' if a.open_loop else 'straight'} for {a.seconds:.0f} s at speed {a.speed:.0f}.")
        print("  second   heading (deg)   sideways drift est. (m)   left   right")

        heading = 0.0
        prev_heading, drift = 0.0, 0.0
        t0 = time.time()
        next_print = 1.0
        while True:
            t = time.time() - t0
            if t >= a.seconds:
                break
            dt = 1 / LOOP_HZ
            raw = wrap(robot.yaw() - start_yaw)
            if not math.isnan(raw):
                heading += (1 - SMOOTH) * wrap(raw - heading)
            rate = wrap(heading - prev_heading) / dt
            prev_heading = heading

            # sideways drift from the start line, + = to the right (heading + = clockwise = right)
            drift += math.copysign(1, a.speed) * WALK_MPS * math.sin(math.radians(heading)) * dt

            if a.open_loop:
                turn = 0.0
            else:
                aim = max(-MAX_AIM, min(MAX_AIM, -K_LINE * drift))          # head back toward the line
                err = heading - aim                                          # + = pointing too far right
                turn = max(-MAX_TURN, min(MAX_TURN, KP * err + KD * rate))
            # turn > 0: the robot needs to turn LEFT (counter-clockwise). With sign +1 that means the right leg faster.
            ramp = min(1.0, t / 0.5)                                         # ease in over the first half second
            left = max(-100, min(100, ramp * a.speed - sign * turn))
            right = max(-100, min(100, ramp * a.speed + sign * turn))
            robot.drive(left, right)

            log_rows.append((round(t, 3), round(raw, 2), round(heading, 2), round(drift, 4), round(left), round(right)))
            if t >= next_print:
                print(f"  {next_print:5.0f}   {heading:+12.1f}   {drift:+20.3f}        {left:5.0f}  {right:5.0f}")
                next_print += 1
            time.sleep(max(0.0, t0 + t + dt - time.time()))
    except KeyboardInterrupt:
        print("\nStopped.")
    finally:
        robot.stop()

    if log_rows:
        (HERE / "logs").mkdir(exist_ok=True)
        name = f"{'fake-' if a.fake else ''}{'open' if a.open_loop else 'straight'}-{datetime.now():%Y%m%d-%H%M%S}.csv"
        path = HERE / "logs" / name
        with open(path, "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["t_s", "yaw_deg", "heading_smoothed_deg", "drift_est_m", "left", "right"])
            w.writerows(log_rows)
        hs = [r[2] for r in log_rows]
        print(f"\nHeading stayed between {min(hs):+.1f} and {max(hs):+.1f} deg; "
              f"estimated drift at the end {log_rows[-1][3]:+.3f} m.")
        print(f"Saved {path.relative_to(HERE.parent.parent)}  (measure the real distance and drift with a tape measure too)")


if __name__ == "__main__":
    main()
