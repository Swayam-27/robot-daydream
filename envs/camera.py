"""Camera geometry: where a 3D point on the table lands in the picture, for MuJoCo's free camera.

Used to choose a zoomed camera without rendering (does the can stay in the window?) and to measure how many pixels
the can moves per frame. Checked against rendered frames in data/zoom_check.py.
"""
from __future__ import annotations

import numpy as np


def project(points: np.ndarray, lookat, distance: float, azimuth: float, elevation: float,
            fovy: float = 45.0, size: int = 64) -> np.ndarray:
    """Pixel (x, y) of world points (..., 3) seen by a MuJoCo free camera (angles in degrees, as in CAMERA_CONFIG).

    The camera sits `distance` metres back from `lookat` along its viewing direction; x grows to the right and
    y grows downwards, like image rows.
    """
    az, el = np.radians(azimuth), np.radians(elevation)
    forward = np.array([np.cos(el) * np.cos(az), np.cos(el) * np.sin(az), np.sin(el)])
    right = np.cross(forward, [0.0, 0.0, 1.0])
    right /= np.linalg.norm(right)
    up = np.cross(right, forward)
    rel = np.asarray(points, float) - (np.asarray(lookat, float) - distance * forward)
    depth = rel @ forward
    f = (size / 2) / np.tan(np.radians(fovy) / 2)
    return np.stack([size / 2 + f * (rel @ right) / depth, size / 2 - f * (rel @ up) / depth], axis=-1)
