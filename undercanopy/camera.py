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
