"""Pinhole camera.

Camera frame follows the OpenCV convention: x right, y down, z forward (optical
axis). Pixels are square and the principal point is the image centre.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class Camera:
    position: np.ndarray  # (3,) world
    rotation: np.ndarray  # (3, 3), rows are the camera x, y, z axes in world coords
    hfov_deg: float
    width: int
    height: int

    @classmethod
    def look_at(
        cls,
        position,
        target,
        hfov_deg: float = 66.0,
        width: int = 4608,
        height: int = 2592,
        up=(0.0, 0.0, 1.0),
    ) -> "Camera":
        """Camera at ``position`` with the optical axis through ``target``.

        Defaults match a Raspberry Pi Camera Module 3 (standard lens) at full
        resolution. If the view direction is parallel to ``up`` (looking straight
        up or down), world +y is used as the up hint instead.
        """
        position = np.asarray(position, dtype=float)
        forward = np.asarray(target, dtype=float) - position
        norm = np.linalg.norm(forward)
        if norm == 0:
            raise ValueError("position and target coincide")
        forward /= norm
        up = np.asarray(up, dtype=float)
        if np.linalg.norm(np.cross(forward, up)) < 1e-6:
            up = np.array([0.0, 1.0, 0.0])
        right = np.cross(forward, up)
        right /= np.linalg.norm(right)
        down = np.cross(forward, right)
        return cls(position, np.stack([right, down, forward]), hfov_deg, width, height)

    @property
    def focal_px(self) -> float:
        return (self.width / 2) / np.tan(np.radians(self.hfov_deg) / 2)

    @property
    def forward(self) -> np.ndarray:
        return self.rotation[2]

    def to_camera(self, points: np.ndarray) -> np.ndarray:
        return (np.asarray(points, dtype=float) - self.position) @ self.rotation.T

    def project(self, points: np.ndarray):
        """World points -> (pixel coords (N, 2), depth along the optical axis (N,)).

        Pixel coords are meaningless where depth <= 0; use ``in_image``.
        """
        pc = self.to_camera(points)
        depth = pc[:, 2]
        safe = np.where(depth > 0, depth, 1.0)
        f = self.focal_px
        uv = np.column_stack(
            [f * pc[:, 0] / safe + self.width / 2, f * pc[:, 1] / safe + self.height / 2]
        )
        return uv, depth

    def in_image(self, points: np.ndarray) -> np.ndarray:
        uv, depth = self.project(points)
        return (
            (depth > 0)
            & (uv[:, 0] >= 0)
            & (uv[:, 0] < self.width)
            & (uv[:, 1] >= 0)
            & (uv[:, 1] < self.height)
        )

    def describe(self) -> dict:
        return {
            "position": [float(x) for x in self.position],
            "forward": [float(x) for x in self.forward],
            "hfov_deg": self.hfov_deg,
            "width": self.width,
            "height": self.height,
        }

    def pixel_rays(self, nu: int, nv: int) -> np.ndarray:
        """Unit world directions through the centres of an nu x nv grid of image cells."""
        u = (np.arange(nu) + 0.5) / nu * self.width - self.width / 2
        v = (np.arange(nv) + 0.5) / nv * self.height - self.height / 2
        uu, vv = np.meshgrid(u, v)
        d = np.stack([uu, vv, np.full_like(uu, self.focal_px)], axis=-1).reshape(-1, 3)
        d = d @ self.rotation
        return d / np.linalg.norm(d, axis=1, keepdims=True)


# --------------------------------------------------------------------------- view sets
#
# Each builder returns a list of cameras. ``intrinsics`` are the keyword
# arguments of Camera.look_at (hfov_deg, width, height in pixels). Camera height
# above ground is always called ``camera_height`` to keep the two apart. Azimuth 0 is world +x.


def _azimuths(n: int) -> np.ndarray:
    return 2 * np.pi * np.arange(n) / n


def aerial_views(target, altitude: float = 10.0, n_oblique: int = 4,
                 oblique_deg: float = 45.0, **intrinsics) -> list[Camera]:
    """One nadir view above the tree plus obliques, all at the same altitude.

    Obliques look down at ``oblique_deg`` below the horizon, aimed at ``target``.
    """
    target = np.asarray(target, dtype=float)
    views = [Camera.look_at([target[0], target[1], altitude], target, **intrinsics)]
    offset = (altitude - target[2]) / np.tan(np.radians(oblique_deg))
    for az in _azimuths(n_oblique):
        pos = [target[0] + offset * np.cos(az), target[1] + offset * np.sin(az), altitude]
        views.append(Camera.look_at(pos, target, **intrinsics))
    return views


def exterior_views(target, crown_radius: float, standoff: float = 2.5, camera_height: float = 1.5,
                   n_views: int = 8, **intrinsics) -> list[Camera]:
    """Ring outside the drip line, at a fixed camera height, looking at ``target``."""
    r = crown_radius + standoff
    return [
        Camera.look_at([r * np.cos(az), r * np.sin(az), camera_height], target, **intrinsics)
        for az in _azimuths(n_views)
    ]


def upward_camera(x: float, y: float, camera_height: float, **intrinsics) -> Camera:
    """Camera looking straight up, with the top of the image pointing away from the trunk."""
    radial = np.array([x, y, 0.0])
    norm = np.linalg.norm(radial)
    radial = radial / norm if norm > 1e-9 else np.array([1.0, 0.0, 0.0])
    return Camera.look_at([x, y, camera_height], [x, y, camera_height + 1.0], up=radial, **intrinsics)


def undercanopy_views(crown_radius: float, camera_height: float = 0.3, spacing: float = 0.6,
                      edge_margin: float = 0.2, trunk_clearance: float = 0.3,
                      **intrinsics) -> list[Camera]:
    """Square grid of upward-looking cameras inside the drip line.

    Positions closer than ``trunk_clearance`` to the trunk axis, or closer than
    ``edge_margin`` to the drip line, are dropped.
    """
    n = int(np.floor(crown_radius / spacing))
    ticks = spacing * np.arange(-n, n + 1)
    views = []
    for x in ticks:
        for y in ticks:
            rho = np.hypot(x, y)
            if trunk_clearance <= rho <= crown_radius - edge_margin:
                views.append(upward_camera(x, y, camera_height, **intrinsics))
    return views


def trunk_upward_views(distance: float = 0.3, camera_height: float = 0.3, n_azimuth: int = 4,
                       **intrinsics) -> list[Camera]:
    """Upward-looking cameras next to the trunk, for the gap-fraction calibration photo."""
    return [
        upward_camera(distance * np.cos(az), distance * np.sin(az), camera_height, **intrinsics)
        for az in _azimuths(n_azimuth)
    ]
