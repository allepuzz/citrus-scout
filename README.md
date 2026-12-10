# undercanopy

Simulation of under-canopy view planning for fruit counting.

A drone sees only the outer layer of a tree crown. This repository asks, in
simulation, how much fruit a ground robot photographing upwards from below the
crown would add, and where it should stand to do so with few images.

**Status: milestone 0.** One procedural tree, one pinhole camera, geometric
visibility by ray casting, with tests. No view sets, no planner, no results yet.

## Install

Requires [uv](https://docs.astral.sh/uv/). CPU only.

```bash
uv sync
```

## Run

```bash
# Tests
uv run pytest

# One config -> one line appended to results/results.jsonl
uv run python -m undercanopy.run configs/sanity.yaml

# Sanity figure -> analysis/figures/fig_sanity.png
uv run python analysis/fig_sanity.py
```

Every run takes a seed and a YAML config, and appends one JSON line holding the
resolved config, the seed, the git commit and the results.

## Sanity figure

![One tree, one camera, fruit coloured by visibility](analysis/figures/fig_sanity.png)

With `configs/sanity.yaml` (seed 0, one exterior camera 4 m from the trunk) the
run reports 84 of 150 fruit visible. This is a check that the geometry behaves,
not a finding: it is one tree, one camera, and uncalibrated default parameters.

## Visibility criterion

A fruit counts as visible from a camera when all of these hold:

1. its centre projects inside the image;
2. its projected diameter is at least `min_diameter_px` (default 16);
3. at least `min_visible_frac` (default 0.3) of `n_samples` (default 32) points
   on its camera-facing side project inside the image and have a free ray to
   the camera.

Trunk, leaves and all fruit act as occluders.

## Assumptions

Each modelling assumption and the parameter that controls it. Defaults are
placeholders, not measurements; none has been calibrated against a real tree.

| Assumption | Parameter (default) |
|---|---|
| The trunk is a vertical cylinder that stops at the crown skirt | `trunk_height` (0.5 m), `trunk_radius` (0.08 m) |
| There are no branches: nothing woody inside the crown | none |
| The crown is an ellipsoid, circular in plan | `crown_radius` (1.8 m), `tree_height` (3.5 m) |
| The crown splits into an interior and an outer shell at a fixed normalised radius | `shell_inner` (0.7) |
| Leaves are flat opaque squares of one size | `leaf_size` (0.08 m) |
| Leaf orientation is uniformly random (spherical leaf angle distribution) | none |
| Leaf count follows from a leaf area density over the crown volume | `leaf_area_density` (1.0 m²/m³) |
| A share of leaves is confined to the outer shell, the rest uniform in the crown | `leaf_shell_frac` (0.5) |
| Leaves are placed independently: no clumping on shoots | none |
| Fruit are spheres of one size | `fruit_radius` (0.03 m), `n_fruits` (150) |
| A fixed share of fruit lies in the interior, uniform in volume within each zone | `fruit_interior_frac` (0.5) |
| Fruit do not overlap each other, but may intersect leaves | none |
| Fruit positions are independent of leaf positions | none |
| The camera is an ideal pinhole: no distortion, blur, exposure or depth of field | `hfov_deg` (66), `width`, `height` (4608 x 2592) |
| "Visible" is purely geometric: no detector, no lighting, no colour contrast | `min_diameter_px`, `min_visible_frac`, `n_samples` |
| Partial visibility is measured over the fruit's image silhouette | `n_samples` (32) |
| The ground and neighbouring trees do not occlude | none |

## Layout

```
undercanopy/
  tree.py        # procedural tree generator
  camera.py      # pinhole camera
  visibility.py  # ray casting and the visibility criterion
  run.py         # CLI: YAML config -> results.jsonl
configs/
tests/
analysis/        # one script per figure
```

## License

Code: MIT, see [LICENSE](LICENSE).
