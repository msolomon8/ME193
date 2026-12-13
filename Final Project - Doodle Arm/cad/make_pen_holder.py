"""Pen holder for the Doodle Arm: a cap that slides over the end of link 2, with a vertical tube the pen drops through.

The pen rests on the paper under its own weight (it never lifts), so there's no height to set.
Attach: push the cap onto link 2 and put one M3 screw down through the cap and the link (or glue it).

Coordinates (same as the STEP file): x = along link 2 (toward the pen), y = across the link, z = up.
The link's end face sits at x = 0 inside the cap; the cap's underside is z = 0. Print it as it sits.

Run (Mac terminal, ME193 folder):
    <venv with cadquery>/bin/python "Final Project - Doodle Arm/cad/make_pen_holder.py"
Writes pen_holder.step and pen_holder.stl next to this file.
"""
import os

import cadquery as cq

HERE = os.path.dirname(os.path.abspath(__file__))

# ---- measure these ----
PEN_D = 11.5               # pen barrel diameter where it sits in the tube (a Sharpie is ~11.5 mm)
LINK_W = 15.0              # link 2 width
LINK_T = 5.0               # link 2 thickness

# ---- fit ----
PEN_CLEAR = 0.5            # tube hole = pen + this: slides freely, barely wobbles
LINK_CLEAR = 0.4           # socket = link + this: snug push fit for a 3D print
WALL = 2.0
SOCKET_L = 20.0            # how far the link goes into the cap
TUBE_H = 25.0              # taller = pen stands straighter
SCREW_D = 3.2              # M3 clearance, straight down through cap and link
SCREW_X = -SOCKET_L / 2    # screw hole 10 mm back from the link's end

SOCK_W = LINK_W + LINK_CLEAR
SOCK_T = LINK_T + LINK_CLEAR
HOLE_R = (PEN_D + PEN_CLEAR) / 2
TUBE_R = HOLE_R + WALL
TUBE_X = WALL + HOLE_R     # pen center, measured from the link's end face


def holder():
    outer_w = SOCK_W + 2 * WALL
    outer_t = SOCK_T + 2 * WALL
    cap = (cq.Workplane("XY")
           .center(-SOCKET_L + (SOCKET_L + TUBE_X) / 2, 0)
           .rect(SOCKET_L + TUBE_X, outer_w).extrude(outer_t))
    tube = cq.Workplane("XY").center(TUBE_X, 0).circle(TUBE_R).extrude(TUBE_H)
    body = cap.union(tube)
    # socket for the link: open at the back end
    body = body.cut(cq.Workplane("XY").workplane(offset=WALL)
                    .center(-SOCKET_L / 2 - 0.5, 0).rect(SOCKET_L + 1, SOCK_W).extrude(SOCK_T))
    # pen hole straight through
    body = body.cut(cq.Workplane("XY").center(TUBE_X, 0).circle(HOLE_R).extrude(TUBE_H))
    # screw hole straight down through the cap (and, once drilled, the link)
    body = body.cut(cq.Workplane("XY").center(SCREW_X, 0).circle(SCREW_D / 2).extrude(outer_t))
    return body


if __name__ == "__main__":
    b = holder()
    bb = b.val().BoundingBox()
    print(f"pen hole {2 * HOLE_R:.1f} mm, socket {SOCK_W:.1f} x {SOCK_T:.1f} mm; "
          f"part {bb.xlen:.1f} x {bb.ylen:.1f} x {bb.zlen:.1f} mm; "
          f"pen center is {TUBE_X:.1f} mm past the link's end; screw hole {-SCREW_X:.0f} mm back from the end; "
          f"solids {len(b.solids().vals())}, valid {b.val().isValid()}")
    cq.exporters.export(b, os.path.join(HERE, "pen_holder.step"))
    cq.exporters.export(b, os.path.join(HERE, "pen_holder.stl"))
    print("wrote pen_holder.step and pen_holder.stl")
