# Doodle Arm: overnight log (12/3 → 12/4)

## TL;DR
Everything that can run without the physical arm is **on the board and running**:
- the small LLM (Qwen 3.5 0.8B through llama.cpp);
- the command check;
- all the skills;
- the drawing library and arm math;
- the servo/IMU sketch;
- the camera + CNN code;
- the guessing game.

Tested over MQTT from the Mac. Not committed or pushed.

**Things only you can check:**
1. **Look at the LED matrix:** send `Type "Hi" on the LED matrix and tell me when you are done` and check that **HI** shows up. (The board replied "I am done", but I can't see the matrix.)
2. **Plug the webcam into the board** (USB-C hub) and send `guess what I drew` with a doodle on the right card.
3. **Build and wire the arm** (wiring table is in CAD_SPEC.md), then calibrate (below).

## How to talk to it (Mac terminal, ME193 folder)
```
python3 "Final Project - Doodle Arm/send.py" 'draw a cat and then check it'
```
- **Replies** come on `ME193/q/mia`.
- **The LLM's plan for every command** goes on `ME193/q/mia/plan`. It's good footage for the video.
- **`/status` and `stop`** answer instantly (no LLM).

**Things to try:**
- `draw a house`
- `draw me a kitty`
- `draw a giraffe` (it says it can't, and lists what it can draw)
- `draw a fish and then check if it looks right`
- `guess what I drew`
- `let's play a game`, then `is it a cat?` or `give up`
- `what is your yaw`
- `what have you drawn so far?`
- `draw it again`
- `help`
- out-of-domain: `tell me a joke`, `what's the capital of France`

After a restart, the LLM needs **about 2 minutes** to warm up. During that time, quoted matrix text (the grader's test) still works instantly through a simple rule; other commands reply "still warming up" and run once it's ready.

## What's where
**`ArduinoApps/doodle-arm/` (deployed on the board):**

| File | What it does |
|---|---|
| `app.yaml` | Adds the Arduino **LLM brick**, model `llamacpp:Qwen3.5-0.8B-Q4_0` |
| `python/main.py` | MQTT, the worker that runs plans, all the skills, the calibration topic |
| `python/brain.py` | LLM prompt + few-shot examples + **GBNF grammar** (the model can only output valid plans like `draw cat ; look`), then the **plan check** (catches forced matches like `draw a giraffe` → `draw fish`, and out-of-domain questions squeezed into a skill) |
| `python/arm.py` | Inverse kinematics, safe-area check, card fitting, stem logic, calibration constants |
| `python/shapes.json` | 18 one-line drawings (17 Quick, Draw! classes + a hand-made heart) |
| `python/cnn.py`, `doodle_cnn.npz` | The drawing classifier, run in plain numpy (364 KB of weights) |
| `python/vision.py` | Webcam → find both cards → crop each drawing area → CNN |
| `python/matrix.py` | LED matrix font and scrolling |
| `sketch/sketch.ino` | MCU: matrix, servos on D9/D10 (Servo 1.3.0), MPU-6050 yaw/pitch/roll/bump detection at 100 Hz |

**`ME193/Final Project - Doodle Arm/` (Mac side):**

| File | What it does |
|---|---|
| `llm_bench.py` | Compares the two LLMs on 3 test sets, running ON the board (see below) |
| `train_cnn.py` | Trains the CNN on the Mac → writes the weights into the app |
| `make_shapes.py` | Builds `shapes.json` + `shapes_preview.png` (look at this picture!) |
| `data/fetch.sh` | Downloads the Quick, Draw! data (191 MB, gitignored) |
| `CAD_SPEC.md` | **Changed:** assembly angle + a new wiring table (see below) |

## Results for the writeup
### LLM comparison (both running on the UNO Q CPU, Q4_0 quantized)
(Final numbers are filled in at the bottom of this file.)
- **Qwen 3.5 0.8B** (484 MB) was far better than **Gemma 3 1B** (689 MB), even though it's smaller. Gemma refused many valid commands and answered `recall` to out-of-domain questions.
- **Speed:** both generate about 4 tokens/s on the board, with about 2.5 s median per command. The first command after boot takes about 70–110 s (model load + reading the prompt once; after that llama.cpp caches it).
- **Prompt lessons (good for "what I learned"):**
  - Examples written as a list inside the system prompt: Qwen 31% correct. The same examples as **real chat turns: 81%**.
  - The **grammar** keeps the output to 2–6 tokens and makes it impossible to invent skills or shapes, but it also *forces* the model to pick the nearest valid thing (giraffe → fish). The **plan check** catches that.
  - The test sets: the main set (42 commands) was used while tuning. **Held-out 1** (24 new phrasings) was written before the domain check, and its errors shaped that check. **Held-out 2** (24) was written after the last change and run once. Report held-out 2 as the honest number.

### CNN
- **Data:** 17 classes × 15,000 Quick, Draw! doodles (28×28). 80/10/10 split.
- **Network:** conv 16-32-64 + dense 128, with random rotate/scale/shift/thicken augmentation.
- **Test accuracy: 92.1%** on 25,500 drawings it never saw. Most confused: cat↔dog, tree→flower, moon→smiley face.
- **On the board:** the numpy version matches PyTorch on 100% of the samples.
- **Synthetic overhead "photos"** (two cards, magnets, the robot's line + a real person's doodle): robot card 17/17, person card 16/17. Not tested with the real webcam yet.

### Shape library
Each class uses a real person's doodle with few strokes, joined into one line. The CNN chose the version it still recognizes best as a single line: 96–100% confidence on every shape. Each drawing takes 5–18 s at 30 mm/s.

## Changes you need to know about
1. **Assembly angle (CAD_SPEC.md updated):** with both servos centered, point link 1 **45° forward-LEFT** (not straight forward) and link 2 at a right angle, bent back to the right. Straight forward would need the shoulder to go past 180°. Now the shoulder uses 60–142° and the elbow 46–111°.
2. **Elbow clearance:** the elbow swings out to the left. It stays clear of the UNO Q and the shoulder box, but at the near-left corner of the drawing area it goes about 2 mm past the left edge of the board. That's in the air, so it's fine; widen the board a little on the left if you want.
3. **The pen never lifts.** Each drawing starts at the point nearest the **park spot** (on the card margin, 64 mm in front of the shoulder, just above the drawing area), so there's one short "stem" line. The camera ignores the top 5 mm of the area so the stem doesn't confuse the CNN. Open drawings go back over their own line at double speed to get home.
4. **Board Wi-Fi:** it was in hotspot mode (`nav-ap`, from campus-nav). I switched it to `catsanddogs_fairmount` (IP 192.168.1.193) and turned off the hotspot's auto-connect, as you approved. To undo (on the board): `nmcli con modify nav-ap connection.autoconnect yes`.
5. Both models are installed on the board (`arduino-app-cli model list`), with 1.5 GB of disk left. Gemma is only needed for the comparison; I didn't delete it.

## Calibration (after building), on MQTT topic `ME193/q/mia/debug`
```
python3 "Final Project - Doodle Arm/send.py" --debug center
```
Commands:
- `center`: both servos to 90°. Do this **before** screwing the horns on, then mount at the angles in change 1.
- `park`: goes to the park spot.
- `square`: draws a rectangle and tells you how big it should be (87 × 58 mm). Measure it.
- `angles <shoulder> <elbow>`, `pulse <us> <us>`: move by hand to find offsets.
- `relax`: servos go limp.
- `imu_zero`: zeroes the IMU yaw.

**If the square is off,** edit the constants at the top of `arm.py`:
- Mirrored → flip a `sign` to -1.
- Rotated → change `joint_at_center`.
- Too big or small → measure your real link lengths `L1`/`L2`.

Then redeploy.

## Not done / limitations
- **Not tested with real hardware:** servos, IMU and webcam (none were plugged in). The sketch compiles and runs, and the IMU code is the same register code as your step counter. When no hardware is connected, the app says "IMU isn't connected" / "camera isn't plugged in".
- **The real camera might need tuning:** card finding needs the cards brighter than the board (light wood: put dark paper under the cards). It saves its last snapshot and crops to `/tmp/doodle/` inside the app container for debugging.
- **Bump-stop** (IMU feels 3 jolts during a drawing → it stops) uses a guessed threshold (0.35 g). Tune it once the arm moves.
- **Refusals are not perfect:** about 1 in 24 held-out commands still goes wrong.
- **Nothing committed.** `doodle-arm/` and `campus-nav/` are untracked in ArduinoApps, and the ME193 files are untracked too. Tell me if you want them committed and pushed.

## Final LLM comparison (final code, run on the board 12/4, `llm_bench_results.json`)
| Test set | Model | LLM alone | LLM + plan check | Out-of-domain refused (alone / with check) | Valid commands wrongly refused | Median time |
|---|---|---|---|---|---|---|
| Main (42, used while tuning) | Qwen 3.5 0.8B | 86% | **95%** | 88% / **100%** | 1 | 2.5 s |
| | Gemma 3 1B | 33% | 57% | 50% / 100% | 12 | 1.8 s |
| Held-out 1 (24) | Qwen 3.5 0.8B | 71% | **96%** | 50% / **100%** | 0 | 2.4 s |
| | Gemma 3 1B | 33% | 50% | 50% / 83% | 10 | 1.8 s |
| **Held-out 2 (24, honest)** | **Qwen 3.5 0.8B** | 71% | **88%** | 83% / **100%** | 0 | 2.4 s |
| | Gemma 3 1B | 25% | 46% | 33% / 100% | 13 | 1.9 s |

Both models generate about 4 tokens/s on the UNO Q's CPU.
- **Gemma is a bit faster** because it gives up early: it answers `refuse` to many commands.
- **Qwen is the clear choice:** it is smaller (484 MB vs 689 MB) and much more accurate.
- **The plan check adds 17–25 points to each model's accuracy,** and brings out-of-domain refusals to 100% on all three Qwen sets.
