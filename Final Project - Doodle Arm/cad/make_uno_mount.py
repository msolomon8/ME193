"""UNO Q mount for the Doodle Arm: one printed bracket.

A flat 91 x 30 mm base (glued to the top of the servo box) + a plate leaning back 25 degrees + two side gussets.
The UNO Q screws onto 4 printed standoffs on the front of the plate, so the LED matrix faces the person.

Coordinates (same as the STEP file): x = left-right, y = toward the BACK of the box, z = up.
The base's front edge is y = 0 and its underside is z = 0. Print it as it sits: base flat on the bed.

Run (Mac terminal, ME193 folder):
    <venv with cadquery>/bin/python "Final Project - Doodle Arm/cad/make_uno_mount.py"
Writes uno_mount.step next to this file.
"""
import math
import os

import cadquery as cq

HERE = os.path.dirname(os.path.abspath(__file__))

# ---- UNO Q (classic UNO footprint), mm, origin = board corner nearest the USB-C port ----
BOARD = (68.6, 53.3)
HOLES = [(14.0, 2.5), (15.2, 50.8), (66.0, 7.6), (66.0, 35.6)]

# ---- plate ----
T = 3.0                    # plate thickness
USB_MARGIN = 10.0          # plate edge past the board on the USB-C side (left)
FAR_MARGIN = 6.4           # other short side   -> plate 85 mm wide
BOTTOM_MARGIN = 8.0        # below the board
TOP_MARGIN = 8.7           # above the board    -> plate 70 mm tall
PLATE_W = USB_MARGIN + BOARD[0] + FAR_MARGIN
PLATE_H = BOTTOM_MARGIN + BOARD[1] + TOP_MARGIN
TILT = 25.0                # plate leans back this many degrees from vertical

# ---- standoffs: an M3 screw from the front self-taps into the 2.6 mm hole ----
STANDOFF_H = 8.0
STANDOFF_OD = 7.0
PILOT_D = 2.6              # drill out to 3.2 if you'd rather put a nut on the back

# ---- base ----
BASE_T = 4.0
BASE_W = 91.0              # left to right (fits Mia's 91 x 30 spot on the servo box; glue or press it in)
BASE_D = 30.0              # front to back
GUSSET_T = 3.0
GUSSET_UP = 45.0           # how far up the plate's back the gussets reach
FILLET = 3.0


def plate_flat():
    """Plate lying in XY: front face at z = 0 (standoffs on +z), back face at z = -T."""
    p = cq.Workplane("XY").box(PLATE_W, PLATE_H, T, centered=False).translate((0, 0, -T))
    p = p.edges("|Z").fillet(FILLET)
    ox, oy = USB_MARGIN, BOTTOM_MARGIN
    for hx, hy in HOLES:
        p = p.union(cq.Workplane("XY").center(ox + hx, oy + hy)
                    .circle(STANDOFF_OD / 2).extrude(STANDOFF_H))
    for hx, hy in HOLES:
        p = p.cut(cq.Workplane("XY").workplane(offset=-T).center(ox + hx, oy + hy)
                  .circle(PILOT_D / 2).extrude(T + STANDOFF_H))
    return p


def bracket():
    up = 90.0 - TILT
    # stand the plate up (its y -> up and back), front face toward -y, bottom front edge on top of the base
    plate = plate_flat().rotate((0, 0, 0), (1, 0, 0), up).translate((0, 0, BASE_T))

    base = (cq.Workplane("XY").center(-(BASE_W - PLATE_W) / 2, 0)
            .rect(BASE_W, BASE_D, centered=False).extrude(BASE_T))

    # gussets: triangle in the YZ plane under the plate's back face
    a = math.radians(up)
    def back_face(s):                    # point on the plate's back face, s mm up the plate
        return (s * math.cos(a) + T * math.sin(a), BASE_T + s * math.sin(a) - T * math.cos(a))
    y_top, z_top = back_face(GUSSET_UP)
    y_low = back_face(T * math.cos(a) / math.sin(a))[0]
    tri = [(y_low - 1.0, BASE_T - 0.5), (BASE_D - 2.0, BASE_T - 0.5), (y_top - 0.8, z_top)]
    body = base.union(plate)
    for x in (0.0, PLATE_W - GUSSET_T):
        g = cq.Workplane("YZ", origin=(x, 0, 0)).polyline(tri).close().extrude(GUSSET_T)
        body = body.union(g)
    return body


if __name__ == "__main__":
    b = bracket()
    bb = b.val().BoundingBox()
    print(f"plate {PLATE_W:.1f} x {PLATE_H:.1f} mm, tilt {TILT} deg; "
          f"bracket {bb.xlen:.1f} x {bb.ylen:.1f} x {bb.zlen:.1f} mm, "
          f"z from {bb.zmin:.2f}, solids {len(b.solids().vals())}, valid {b.val().isValid()}")
    cq.exporters.export(b, os.path.join(HERE, "uno_mount.step"))
    cq.exporters.export(b, os.path.join(HERE, "uno_mount.stl"))
    print("wrote uno_mount.step and uno_mount.stl")
