"""Facts about the arena, the ball and the car that the rules and features rely on.

Distances are in Unreal units (uu); the frame table has one row per 1/FPS s.
"""

from __future__ import annotations

import numpy as np

FPS = 30
CEILING = 2044  # uu
CEILING_Z = 1990  # uu: car centre this high = on the ceiling
GROUND_Z = 40  # uu: car centre this low = on the ground (17 when resting)
UPSIDE_DOWN = 2.5  # rad: |rotation_x| above this = wheels up (pi on the ceiling)
BALL_RADIUS = 92  # uu
BOOST_MAX = 255  # raw replay units for a full tank
# the wheels' footprint: Octane hitbox in the car's frame, from the car's centre
FOOTPRINT_FORWARD = (-45, 73)  # uu
FOOTPRINT_LEFT = 42  # uu, to either side


def on_ground(z):
    """Car centre heights -> on the ground (works on arrays and Series)."""
    return z < GROUND_Z


def on_ceiling(z, rotation_x):
    """Car centre heights and rotations -> riding the ceiling on its wheels."""
    return (z > CEILING_Z) & (np.abs(rotation_x) > UPSIDE_DOWN)


def car_column(slot: int, name: str) -> str:
    """Frame-table column of one car, e.g. car_column(2, "position_z") -> "p2_position_z"."""
    return f"p{slot}_{name}"


def car_axes(rx, ry, rz) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Forward, left and up unit vectors, each (n, 3). The parser's rotation is
    Rx @ Ry @ Rz (checked against its quaternions), not the usual roll/pitch/yaw."""
    cx, sx = np.cos(rx), np.sin(rx)
    cy, sy = np.cos(ry), np.sin(ry)
    cz, sz = np.cos(rz), np.sin(rz)
    forward = np.stack([cy * cz, cx * sz + sx * sy * cz, sx * sz - cx * sy * cz], axis=1)
    left = np.stack([-cy * sz, cx * cz - sx * sy * sz, sx * cz + cx * sy * sz], axis=1)
    up = np.stack([sy, -sx * cy, cx * cy], axis=1)
    return forward, left, up
