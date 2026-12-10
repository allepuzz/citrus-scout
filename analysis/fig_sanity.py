"""Sanity figure: one tree, one camera, fruit coloured by visibility.

    uv run python analysis/fig_sanity.py [configs/sanity.yaml]

Writes analysis/figures/fig_sanity.png. Side view (x-z) and top view (x-y) of
the same scene, so that depth along the hidden axis can be checked too.
"""

from __future__ import annotations

import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Ellipse, Rectangle

from undercanopy.run import build, evaluate, load_config

ROOT = Path(__file__).resolve().parent.parent
VISIBLE, HIDDEN = "#0072B2", "#D55E00"  # colour-blind safe pair


def fov_edges(camera, length):
    """World-space end points of the four image-corner rays."""
    f, w, h = camera.focal_px, camera.width / 2, camera.height / 2
    corners = np.array([[-w, -h, f], [w, -h, f], [w, h, f], [-w, h, f]])
    dirs = corners @ camera.rotation
    dirs /= np.linalg.norm(dirs, axis=1, keepdims=True)
    return camera.position + length * dirs


def draw(ax, tree, camera, visible, a, b, title):
    """Project the scene on world axes a, b (0 = x, 1 = y, 2 = z)."""
    p = tree.params
    centre, semi = p.crown_centre, p.crown_semi_axes
    ax.scatter(tree.leaf_centres[:, a], tree.leaf_centres[:, b], s=2, c="#7FA868", alpha=0.5, linewidths=0)
    ax.add_patch(Ellipse((centre[a], centre[b]), 2 * semi[a], 2 * semi[b], fill=False, ec="#4C7A34", lw=1))
    inner = p.shell_inner
    ax.add_patch(
        Ellipse((centre[a], centre[b]), 2 * inner * semi[a], 2 * inner * semi[b], fill=False, ec="#4C7A34", lw=0.8, ls=":")
    )
    for br in tree.branches:
        ax.plot([br[a], br[3 + a]], [br[b], br[3 + b]], color="#6B4F3A", lw=40 * (br[6] + br[7]),
                solid_capstyle="round", zorder=2)
    if b == 2:
        ax.add_patch(Rectangle((-p.trunk_radius, 0), 2 * p.trunk_radius, p.trunk_height, fc="#6B4F3A", ec="none"))
        ax.axhline(0, color="0.4", lw=0.8)
    else:
        ax.add_patch(Ellipse((0, 0), 2 * p.trunk_radius, 2 * p.trunk_radius, fc="#6B4F3A", ec="none"))
    fc = tree.fruit_centres
    for mask, colour, label in ((~visible, HIDDEN, "hidden"), (visible, VISIBLE, "visible")):
        ax.scatter(fc[mask, a], fc[mask, b], s=22, c=colour, edgecolors="white", linewidths=0.4,
                   label=f"{label} ({int(mask.sum())})", zorder=3)
    ends = fov_edges(camera, 2.0)
    for e in ends:
        ax.plot([camera.position[a], e[a]], [camera.position[b], e[b]], color="0.2", lw=0.6)
    ax.scatter([camera.position[a]], [camera.position[b]], marker="s", s=45, c="black", zorder=4, label="camera")
    ax.set_aspect("equal")
    ax.set_xlabel("xyz"[a] + " [m]")
    ax.set_ylabel("xyz"[b] + " [m]")
    ax.set_title(title)


def main() -> None:
    config = sys.argv[1] if len(sys.argv) > 1 else ROOT / "configs" / "sanity.yaml"
    tree, camera, vis = build(load_config(config))
    visible, results = evaluate(tree, camera, vis)

    fig, axes = plt.subplots(1, 2, figsize=(12, 5.2))
    draw(axes[0], tree, camera, visible, 0, 2, "Side view")
    draw(axes[1], tree, camera, visible, 0, 1, "Top view")
    axes[0].legend(loc="upper right", fontsize=8, framealpha=0.9)
    p = tree.params
    fig.suptitle(
        f"seed {tree.seed}: {results['n_visible']}/{results['n_fruits']} fruit visible "
        f"(interior {results['n_interior_visible']}/{results['n_interior']}, "
        f"shell {results['n_shell_visible']}/{results['n_shell']}); "
        f"{results['n_leaves']} leaves, LAD {p.leaf_area_density} m$^2$/m$^3$. "
        "Dotted line: interior/shell boundary.",
        fontsize=10,
    )
    fig.tight_layout()
    out = ROOT / "analysis" / "figures" / "fig_sanity.png"
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=150)
    print(results)
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
