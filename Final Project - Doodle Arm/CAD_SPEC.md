# Doodle Arm: CAD requests

The new arm is a smaller version of the ME 35 2-DOF arm, with a pen at the tip. The pen never
lifts: every drawing is one continuous line. Everything sits on one wooden board, **390 mm wide ×
220 mm deep**, so the depth fits the 300 mm short side of the material and the width runs along the
long side: the robot side on the left, the person side on the right, the camera between them, and the
UNO Q on top of the shoulder box, tilted toward the viewer.

## Key numbers

| Item | Value | Why |
|---|---|---|
| Link 1 (shoulder shaft → elbow shaft) | **90 mm** | Short links wobble less, and a 1° servo error moves the pen only ~1.5 mm |
| Link 2 (elbow shaft → pen tip) | **90 mm** | Equal links keep the inverse kinematics simple and the reach even |
| Drawing area | **100 mm wide × 70 mm deep**, centered in front of the shoulder, its near edge **70 mm** from the shoulder shaft | Every corner is reachable, and the servos only use about half their 180° travel |
| Shoulder shaft → paper (horizontal) | **70 mm** to the near edge of the drawing area, **54 mm** to the card edge; the box front stays **≥ 8 mm** behind the card | Inside 70 mm the elbow would have to fold too tightly |
| Heights above the paper | link 1 ≈ **50 mm**, link 2 ≈ **60 mm** (on top of link 1), lowest point of the arm (bottom of the elbow servo) ≈ **30 mm** | Clears the paper and the 3 mm magnets; the pen reaches down from link 2; slide it under its rubber bands to set the height |
| Shoulder box height | about **30 mm** (with the servo sunk into the top so only ~20 mm sticks up) | Puts link 1 at ~50 mm; leaves room inside for a 4×AA pack |
| Paper (both sides) | **4×6 inch index card (152 × 102 mm), landscape** (long side left to right), blank side up | Stiff and white. The 100 × 70 drawing area fits inside with margins for the corner magnets |
| Person card | Same size and orientation, to the **right** of the robot card, **60 mm gap** between the cards | The software never moves the arm outside the robot area |
| Board | **390 mm wide × 220 mm deep** | The 220 mm depth fits the 300 mm short side of the material |
| Camera lens height | **about 370 mm** above the board (adjustable 325–400) | Mia's 1080p webcam sees ~277 mm wide from 300 mm up (~50° wide), and it must see ~340 mm wide |
| Material | 3 mm plywood or acrylic (as in ME 35), links 15–18 mm wide | Light and stiff enough at 90 mm |

Measure link lengths **shaft center to shaft center**. The servo shaft is not in the middle of the
servo body; it sits near one end.

## Top view (side-by-side layout)

```
   x = 0                                                                390 mm
   ┌───────────────────────────────────────────────────────────────────────┐ y = 0 (back)
   │      ┌──────────────┐               ▣ camera   ┌──────────────────┐   │
   │      │ shoulder box │               │ tower    │ storage tray     │   │
   │      │[UNO Q tilted]│               │ (arm     │ cards + pens     │   │
   │      │ ⊙ shaft      │               │ leans    └──────────────────┘   │ y = 95
   │      └──────────────┘               │ forward)                       │
   │ ┌──────────────────────┐                  ┌──────────────────────┐   │ y = 104
   │ │ ●  ROBOT CARD      ● │                  │ ●  PERSON CARD     ● │   │
   │ │   ┌─ ─ ─ ─ ─ ─ ─┐    │ ◄──── 60 mm ───► │   ┌─ ─ ─ ─ ─ ─ ─┐    │   │ y = 120
   │ │     draw 100×70      │                  │     draw 100×70      │   │
   │ │   └─ ─ ─ ─ ─ ─ ─┘    │                  │   └─ ─ ─ ─ ─ ─ ─┘    │   │ y = 190
   │ │ ●                  ● │                  │ ●                  ● │   │
   │ └──────────────────────┘                  └──────────────────────┘   │ y = 206
   └───────────────────────────────────────────────────────────────────────┘ y = 220 (front)
     x: 12 ──── card ──── 164        gap        224 ──── card ──── 376
```

| Part | Position (x from the left edge, y from the back edge) |
|---|---|
| Shoulder servo shaft | x 88, y 50 (centered on the robot card) |
| Shoulder box | about x 33–143, y 0–95 (servo near the front, UNO Q at the back of the top) |
| Robot card | x 12–164, y 104–206 |
| Robot drawing area | x 38–138, y 120–190 (70–140 mm in front of the shoulder shaft) |
| Person card | x 224–376, y 104–206 |
| Person drawing area | x 250–350, y 120–190 |
| Camera tower foot | in the gap at the back, around x 194, y 0–20; lens above x 194, y 155 |
| Storage tray | x 230–370, y 10–95 |
| UNO Q | on top of the shoulder box, back-left corner (about x 35–105, y 2–30), tilted ~60° so the matrix faces the viewer |
| Servo battery | inside the shoulder box (hollow, like the ME 35 boxes) |

- **Robot card:** landscape, centered on the shoulder. Its 100 × 70 mm drawing area starts **70 mm**
  in front of the shoulder shaft. The ● magnets sit at the corners, outside the drawing area.
- **Person card:** same size and line on the board, 60 mm to the right. The arm could physically
  reach part of it, so the software keeps the arm inside the robot area.
- **Storage:** a shallow tray behind the person card for spare cards and pens.
- **Camera:** on a tower at the back of the gap, with an arm leaning forward so the lens sits over the
  middle of the gap, looking straight down.

### Magnets on a wooden board

Magnets don't stick to wood. Under each card corner, glue a **steel washer or a small steel plate**
into a shallow pocket in the board (flush with the surface), then place a small round magnet on top of
the card at each corner. Keep the magnets **outside the 100 × 70 mm drawing area** and low (≤ 3 mm
thick), so the pen never runs into one. Alternative: one thin steel sheet under the whole card.

## Side view

```
                   camera ▣ (between the two cards) lens ~370 mm above the board, looking straight down
                          │
                          │ tower
   shoulder servo         │
                                                    ┃ ← pen
                                              ┌─────┃┐ ← upright plate on the end of link 2
                       ╔═══════ link 2 (on top) ══╪══╪╪══ ← rubber band #1
   ┌────┐ ⊙═══ link 1 ════╬═╗                     │  ┃│
   │    │                 █  ← elbow servo hangs  │══╪╪══ ← rubber band #2
   │box │                 █    under link 1,      └──┃┘
   │    │                      shaft up            ┃ ← slide the pen to set its height
 ══╧════╧══════════════════════════════════════════✎══  card on the board
```

## Parts to design

1. **Shoulder mount:** a pocket in the top of the base box for the shoulder servo, shaft up. The
   servo's tabs screw down onto the box top.
2. **Link 1 (90 mm):** one end screws to the shoulder servo horn. The other end has a pocket for the
   elbow servo: the servo goes in **from below**, body hanging under link 1, tabs screwed to the
   underside, **shaft pointing up** through the link.
3. **Link 2 (90 mm), on top of link 1:** one end screws to the elbow servo horn (above link 1). The
   other end has the pen clamp.
4. **Pen holder: an upright plate + 2 rubber bands. No lift servo.** The robot draws every picture
   in one continuous line, so the pen always stays down.
   - Cut a small plate, about **40 mm tall × 20 mm wide**, with a tab on its bottom edge.
   - Cut a slot in the end of link 2 so the tab pushes in and the plate **stands straight up**. Glue it.
   - Cut a notch or hole in link 2 right beside the plate so the pen can pass down through the link.
   - Hold the pen flat against the plate with **2 rubber bands (or 2 zip ties)**, one near the top and
     one near the bottom. Cut small notches in the plate's edges so the bands can't slide off.
   - **To set the height:** slide the pen under the bands until the tip just touches the card. The
     bands hold it in place while drawing. (With zip ties: cut and re-tie.)
5. **IMU pad (optional, if it goes on the forearm):** a flat spot on link 2 near the elbow for the
   MPU-6050 (about 21 × 16 mm), with 2 small screw holes or room for double-sided tape. Keep the 4
   wires short and tie them along the link.
6. **UNO Q mount on the shoulder box (removable plate, so the screws are easy):**
   - **Mounting plate**, about 85 × 70 mm. The UNO Q screws onto it **while the plate lies flat on the
     table**, so every screw is easy to reach. Only then does the plate go onto the box.
   - **Holes:** 4 × 3.2 mm holes in the UNO footprint. Measured from the corner of the board nearest
     the USB-C port, with x along the long (68.6 mm) side: (14.0, 2.5), (15.2, 50.8), (66.0, 7.6),
     (66.0, 35.6) mm. This is the classic UNO pattern; check it against your board with calipers
     before cutting.
   - **Standoffs:** M3 × 8–10 mm nylon or brass standoffs between plate and board, so the parts on
     the back of the UNO Q clear the plate. Screws go in from the back of the plate into the
     standoffs; the top screws hold the board.
   - **Clearance:** keep at least **8 mm of empty plate around each hole** so a screwdriver and your
     fingers fit, and keep the plate edge **10 mm** past the board on the USB-C side for the cable plug.
   - **Attaching it to the box:** two tabs on the bottom edge of the plate drop into two slots in the
     box top (back-left corner). Two **triangular side gussets** (glued or slotted into the box top)
     hold the plate at the tilt. The gussets set the angle, so the plate itself never has to be
     screwed at an angle.
   - **Tilt:** 20–30° back from vertical, so the matrix faces the person in front. If gussets are a
     hassle, a **straight vertical plate** works too; the box is low, so the matrix is still easy to see.
   - The arm only swings forward and the software bends the elbow to the right, so neither ever
     reaches the plate. Leave room above the header pins for the jumper wires.
7. **Two card spots:** engraved rectangles for the two 152 × 102 mm landscape cards (see top view),
   with the steel-washer pockets at the corners. Engrave the 100 × 70 mm drawing area inside each,
   plus small **corner marks** (dark L shapes) just outside each drawing area so the camera can find
   and straighten it.
8. **Camera tower:** at the back of the gap between the cards, with an arm leaning forward so the
   lens sits over the middle of the gap (about x 194, y 155), looking straight down. The camera has
   to see about **340 mm wide** (both drawing areas, x 38–350, plus margin). That needs:
   - Mia's 1080p webcam sees about **277 mm wide from 300 mm up** (about 50° across), so the lens
     needs to be about **370 mm** above the board (340 × 300 / 277 ≈ 368).
   Cut the tower along the **long** direction of the material so it can be that tall. Make the height
   adjustable (holes every 25 mm from 325 to 400 mm). The tower is tall and its arm reaches ~140 mm
   forward, so give it a wide foot and **two triangular gussets** at the base so it doesn't wobble
   or tip. Turn the camera so the **long side of the
   image runs left to right**.
9. **Battery holder:** make the shoulder box hollow (like the ME 35 boxes) with a removable side, and
   put the servo power pack (4×AA, or a USB power bank) inside it.

## Servo pockets

| Servo | Body (about) | Tab width (about) | Use |
|---|---|---|---|
| MG90S / SG90 (micro) | 23 × 12.5 mm | 32.5 mm | Shoulder + elbow (MG90S) |
| Standard (e.g. MG996R) | 40.5 × 20 mm | 54 mm | Only if reusing the old ME 35 servos |

Measure your actual servos with calipers before cutting; sizes vary between brands.

If you reuse the big standard servos from ME 35 instead of micro servos, they work, but the heavy
elbow servo at the end of link 1 makes the arm sag. Then add the skid under the elbow and keep the
links at least 100 mm.

## Assembly notes

- Before screwing a horn onto a link, set the servo to its middle position (90°): send `center` on the
  MQTT topic `ME193/q/mia/debug` (the app is already on the board). Then calibrate in software.
- **Updated 12/4:** with both servos centered, mount link 1 pointing **45° forward-LEFT** (toward the
  left edge of the board, away from the person's card), and link 2 at a **right angle** to it, bent
  back to the right. The pen then sits near the middle of the drawing area. (Pointing link 1 straight
  forward would need the shoulder to turn past 180° to reach the near-left corner. With the 45° mount
  the shoulder only uses 60–142° and the elbow 46–111°.) The exact pose doesn't need to be perfect.
- Because the elbow swings out to the LEFT of the drawing, leave ~110 mm of clear space to the left
  of the shoulder at link height (the UNO Q plate sits lower, at the back, so it's fine).
- Keep the horn screws tight. Any wobble at a joint shows up directly as a wobbly line.

## Wiring

| From | To |
|---|---|
| Shoulder servo signal (orange/yellow) | UNO Q **D9** |
| Elbow servo signal | UNO Q **D10** |
| Both servos + (red) and − (brown) | Servo battery + and − (5–6 V, at least 2 A). **Not** the UNO Q 5 V pin |
| Servo battery − | UNO Q **GND** (shared ground, or the signals don't work) |
| MPU-6050 | Qwiic connector, or VCC→3.3 V, GND→GND, SDA→SDA, SCL→SCL |
| Webcam | UNO Q USB-C through a hub (the hub also powers the board) |

## Changes from the ME 35 arm

| ME 35 arm | Doodle Arm |
|---|---|
| Two input boxes (yellow wheels, green encoder knobs) | **Remove.** The UNO Q decides the angles |
| Links roughly 150–200 mm | **Shorten to 90 mm** for accuracy and less sag; **link 2 on top of link 1** |
| Standard-size servo pockets | **Micro servo (MG90S) pockets**, unless reusing the old servos |
| Nothing at the tip | **Upright plate + 2 rubber bands holding the pen** (adjustable height; no lift servo; one-line drawings) |
| ESP32 on the base | **UNO Q on top of the shoulder box**, tilted so the matrix faces the viewer; short servo wires |
| No paper area | **390 × 220 mm board with two landscape card spots side by side** (robot left, person right), magnets on steel washers |
| No camera | **Camera tower** between the two cards, lens about 370 mm up, with gussets |
| No IMU | **IMU pad** on link 2 (or IMU in the base) |
| Servo power from the ESP32 board | **Separate servo battery** (5–6 V, at least 2 A), ground shared with the UNO Q |
