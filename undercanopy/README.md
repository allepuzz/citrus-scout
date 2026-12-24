# undercanopy

Simulation of what a ground robot under a lemon tree can see of its leaves.

A drone sees only the outer layer of a tree crown, and almost only the upper
side of the leaves. This repository asks, in simulation, how much leaf surface,
upper side and underside, each platform sees and at what resolution, as a first
step towards early disease scouting from the ground.

**Status: leaf study done; robot comparison (rover and hexapod) done on tidy terrains and on random orchard ground.** Procedural tree,
pinhole camera, geometric visibility by ray casting, three view sets, sweeps
over leaf density. The project first asked about fruit counting; the question
changed on 2026-12-11 and the change is recorded in a dated addendum in
[HYPOTHESES.md](HYPOTHESES.md). The leaf study is exploratory: it has no
hypothesis to confirm. No real data has been used: every number below comes
from the simulator with uncalibrated parameters.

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

# Milestone 1 sweep: 24 configurations x 30 trees, about 90 s on a laptop
uv run python -m undercanopy.run configs/h1_sweep.yaml --out results/h1_sweep.jsonl

# Milestone 1 figures and table, from the latest run in that file
uv run python analysis/fig_h1.py

# Leaf study sweep: 7 densities x 30 trees, about 5 min on a laptop
uv run python -m undercanopy.run configs/leaf_sweep.yaml --out results/leaf_sweep.jsonl

# Leaf study figure and table, from the latest run in that file
uv run python analysis/fig_leaves.py

# Same study with dome crowns (about 9 min), and the comparison of shapes
uv run python -m undercanopy.run configs/leaf_shape_sweep.yaml --out results/leaf_shape_sweep.jsonl
uv run python analysis/fig_shapes.py

# Robot comparison in MuJoCo (about 12 min), then its table and figure
uv run --group locomotion python -m locomotion.run configs/locomotion.yaml
uv run python analysis/fig_locomotion.py

# Random orchard ground: 20 grounds x 2 robots (about 40 min), then table and figure
uv run --group locomotion python -m locomotion.run configs/locomotion_orchard.yaml --out results/locomotion_orchard.jsonl
uv run python analysis/fig_locomotion.py results/locomotion_orchard.jsonl

# Full-route video of one run: orbiting view, robot camera inset, trail
uv run --group locomotion python -m locomotion.render configs/locomotion.yaml     --robot hexapod --terrain 0 --out videos/hexapod_flat.mp4

# The same run in an interactive 3D window (drag to rotate, scroll to zoom)
uv run --group locomotion python -m locomotion.view configs/locomotion.yaml --robot hexapod --terrain 0
```

Every run takes a seed and a YAML config, and appends one JSON line holding the
resolved config, the seed, the git commit and the results. `results/` and
`videos/` are not versioned: regenerate them with the commands above. In the
videos the tree is scenery only: it takes no part in the physics, and a test
checks that a run gives the same numbers with and without it.

## Sanity figure

![One tree, one camera, fruit coloured by visibility](analysis/figures/fig_sanity.png)

With `configs/sanity.yaml` (seed 0, one exterior camera 4 m from the trunk) the
run reports 76 of 150 fruit visible. This is a check that the geometry behaves,
not a finding: it is one tree, one camera, and uncalibrated default parameters.

## Milestone 1: how much fruit each view set sees

Three view sets, defined in `configs/h1_sweep.yaml`:

- `aerial`: 5 views at 10 m altitude, one nadir and four obliques at 45°.
- `exterior`: 8 views on a ring 2.5 m outside the drip line, 1.5 m high,
  aimed at the crown centre.
- `undercanopy`: 20 views on a 0.6 m grid inside the drip line, camera 0.3 m
  above the ground, looking straight up.

![Fruit visible per view set against leaf density](analysis/figures/fig_visible_vs_density.png)

![Gap fraction and under-canopy gain against leaf density](analysis/figures/fig_gap_fraction.png)

Mean ± 95 % confidence interval over 30 random trees, for 50 % of the fruit in
the crown interior. The full table, including 20 % and 80 % interior fruit, is
in [analysis/tables/h1_summary.csv](analysis/tables/h1_summary.csv).

| Leaf area density [m²/m³] | Gap fraction from trunk [%] | Aerial + exterior [%] | All three [%] | Under-canopy gain [points] |
|---|---|---|---|---|
| 0 | 82.9 ± 0.4 | 100.0 ± 0.0 | 100.0 ± 0.0 | 0.0 ± 0.0 |
| 0.5 | 47.5 ± 0.8 | 100.0 ± 0.0 | 100.0 ± 0.0 | 0.0 ± 0.0 |
| 1 | 26.8 ± 0.7 | 100.0 ± 0.0 | 100.0 ± 0.0 | 0.0 ± 0.0 |
| 2 | 9.0 ± 0.2 | 99.5 ± 0.2 | 99.8 ± 0.1 | 0.3 ± 0.2 |
| 3 | 3.1 ± 0.2 | 95.2 ± 0.4 | 98.1 ± 0.4 | 2.9 ± 0.5 |
| 4 | 0.9 ± 0.1 | 82.0 ± 1.1 | 89.5 ± 0.8 | 7.6 ± 0.6 |
| 6 | 0.1 ± 0.0 | 51.3 ± 1.5 | 60.8 ± 1.4 | 9.5 ± 0.8 |
| 8 | 0.0 ± 0.0 | 33.0 ± 1.3 | 37.9 ± 1.2 | 4.9 ± 0.5 |

What the sweep shows, for this tree model and these view sets:

- Aerial and exterior views together see less than 60 % of the fruit only at
  the dense end of the sweep: from 6 m²/m³ with 50 % or 80 % interior fruit,
  and at 8 m²/m³ with 20 %.
- The under-canopy gain is largest at 6 m²/m³ and reaches 11.1 ± 1.1 points
  at most (80 % interior fruit). It does not reach 15 points anywhere in the
  sweep. At 8 m²/m³ it falls back to about 5 points, because the under-canopy
  views are occluded too.
- Below 2 m²/m³ the crown is transparent enough that exterior views see
  nearly everything and there is nothing left to gain.

**H1 is not evaluated here.** It is stated at realistic leaf density, which is
defined by a field calibration that has not been done (see
[HYPOTHESES.md](HYPOTHESES.md) and [docs/field_protocol.md](docs/field_protocol.md)).

Caveats that bear directly on these numbers:

- The view sets are not matched in size (5, 8 and 20 images).
- The under-canopy cameras look straight up through a 66° lens. Tilted views
  or a wide lens might see more; neither was tried.
- The simulated gap fraction is already below 1 % at 4 m²/m³. The calibration
  measure saturates in the range where the hypothesis is decided, so a field
  gap fraction near zero will not single out one density.

## Leaf study: which leaf sides each view set sees

Run `a66e50cc956c` (commit `fd38842`), 30 trees per density, same three view
sets as milestone 1. A leaf side counts as seen when some camera of the set has
a free view of at least half of it at the stated resolution or better (see
[HYPOTHESES.md](HYPOTHESES.md), addendum). Share of leaves, in %, with the
**upper side / underside** seen at 0.5 px/mm or better:

| Leaf density [m2/m3] | Trunk gap % | Aerial + exterior | Under-canopy alone | All three |
|---|---|---|---|---|
| 1 | 26.8 | 50.3 / 62.6 | 4.8 / 74.3 | 51.9 / 92.1 |
| 2 | 9.0 | 32.1 / 39.9 | 2.9 / 50.2 | 33.9 / 71.8 |
| 3 | 3.1 | 22.4 / 27.1 | 1.9 / 30.4 | 23.7 / 49.8 |
| 4 | 0.9 | 16.7 / 20.4 | 1.3 / 19.2 | 17.7 / 35.5 |
| 6 | 0.1 | 11.1 / 13.4 | 0.8 / 10.0 | 11.7 / 21.4 |
| 8 | 0.0 | 8.3 / 10.0 | 0.6 / 6.5 | 8.7 / 15.2 |

The 95 % intervals are below 1 point everywhere; they and the other two
thresholds (0.25 and 1 px/mm) are in `analysis/tables/leaf_summary.csv`.

![Leaf coverage](analysis/figures/fig_leaf_coverage.png)

What the simulator shows, and what it does not:

- Under-canopy views roughly double the share of undersides seen at 0.5 px/mm
  up to density 4, and add almost nothing to upper sides, because they look
  straight up.
- At 1 px/mm nearly all undersides that are seen are seen from below: the
  camera is the closest one to the foliage.
- From density 3 upwards most leaves are seen by nobody, on either side.
- Which density matches a real lemon tree is unknown until the gap fraction is
  measured in the orchard.
- Aerial views score close to zero from 0.5 px/mm upwards only because they
  use the same small camera from 10 m. A drone with a longer lens or a lower
  flight would do better; this is a property of the configuration, not of
  drones.
- The view sets have different sizes (5, 8 and 20 images).
- Seen is not detected. No claim is made about any disease.

### Does the crown shape matter?

Run `108430067957` (commit `c9a2992`) repeats the leaf study with a dome crown:
flat base at skirt height under `z = H (1 - r^2/R^2)^k`, with `k = 0.5` (half
an ellipsoid, same volume as the default crown) and `k = 1` (paraboloid).
Points gained in undersides seen at 0.5 px/mm when under-canopy views are added
to aerial and exterior ones:

| Leaf density [m2/m3] | Full ellipsoid | Dome, k = 0.5 | Dome, k = 1 |
|---|---|---|---|
| 1 | 29.5 | 25.6 | 24.9 |
| 2 | 31.9 | 27.6 | 26.7 |
| 3 | 22.7 | 20.5 | 21.0 |
| 4 | 15.1 | 14.0 | 15.1 |
| 6 | 8.0 | 6.9 | 8.1 |

Intervals are at most 0.4 points. The dome lowers the gain by about 4 points in
open crowns and by about 1 point or less from density 3 upwards. The picture is
the same for the three shapes. Full table: `analysis/tables/leaf_shapes.csv`.

![Crown shapes](analysis/figures/fig_leaf_shapes.png)

> **The rover model changed after the runs reported below.** It now has a
> rocker on each side coupled by a differential, with explicit axles, hubs and
> a mass budget. The tables in the two robot sections were produced with the
> earlier rigid four-wheel rover and will be regenerated once both robot models
> are settled.
>
> **A second rover, `steer_rover`, is modelled but not yet compared.** Every
> wheel turns about its own vertical kingpin, so the rover moves in any
> direction and turns on the spot without dragging its wheels. It weighs
> 13.5 kg against 12 kg: four steering servos and forks more. No result for
> it is reported here yet. To watch it:
> `uv run --group locomotion python -m locomotion.view configs/locomotion_orchard.yaml --robot steer_rover --terrain 0 --seed 0`

## Robot comparison: rover and hexapod on the photo route

Run `f33fab9a9574` (commit `9bccd54`). A four-wheel skid-steer rover and an
18-DoF hexapod, both 12 kg and both invented for this study, visit the 20
under-canopy photo points of one tree in MuJoCo and stop at each one. Task,
metrics and the meaning of "open loop" were fixed beforehand in
[HYPOTHESES.md](HYPOTHESES.md) (addendum of 2026-12-12). Ten seeds per terrain
draw the direction and offset of the hose or the ridges; flat ground is one run.

| Terrain | Robot | Points reached % | Route time s | Tilt at shutter deg | Energy J/m |
|---|---|---|---|---|---|
| flat | rover | 100 | 87 | 0.0 | 93 |
| flat | hexapod | 100 | 78 | 0.0 | 339 |
| hose, 16 mm | rover | 100 ± 0 | 89 ± 2 | 0.0 | 94 ± 3 |
| hose, 16 mm | hexapod | 100 ± 0 | 78 ± 0 | 0.0 | 340 ± 3 |
| ridges 5 cm | rover | 100 ± 0 | 101 ± 4 | 6.1 ± 0.4 | 158 ± 8 |
| ridges 5 cm | hexapod | 100 ± 0 | 93 ± 5 | 1.8 ± 0.3 | 395 ± 12 |
| ridges 10 cm | rover | 100 ± 0 | 101 ± 5 | 12.6 ± 0.7 | 142 ± 10 |
| ridges 10 cm | hexapod | 89 ± 13 | 323 ± 181 | 3.8 ± 0.5 | 411 ± 13 |
| ridges 15 cm | rover | 100 ± 0 | 120 ± 20 | 18.9 ± 1.3 | 171 ± 34 |
| ridges 15 cm | hexapod | 12 ± 9 | 819 ± 303 | 6.5 ± 1.3 | 384 ± 41 |

All columns, including camera rotation at the shutter and while moving, are in
`analysis/tables/locomotion_summary.csv`.

![Robot comparison](analysis/figures/fig_locomotion.png)

How to read it:

- The open-loop hexapod fails on tall ridges. Its feet follow a fixed pattern
  at a fixed height below the body, so on a crest it ends up resting on the
  middle legs with the others in the air. This is a result about a gait with
  no contact sensing, not about hexapods.
- The rover reaches every point but shoots with the camera tilted by the
  slope it stands on; the hexapod, where it arrives, stays closer to level.
- On flat ground and over the hose both finish. The hexapod is slightly faster
  only because it walks sideways without turning while the rover turns on the
  spot at each point. **Route times follow from the assumed top speeds**
  (rover 0.5 m/s, hexapod 0.25 m/s) and are not a finding.
- The hexapod spends about 2.5 to 3.5 times the mechanical energy per metre.
- "Rotation while moving" includes the rover's commanded turns, so it is not a
  pure measure of shake.
- Ridges are regular sinusoids 0.8 m apart, close to twice the hexapod's leg
  spacing, which is near its worst case. Other spacings are untested.
- The rover result is sensitive to its geometry: in a trial before this run,
  with wheelbase 0.36 m and track 0.40 m, it could not skid-turn against the
  hose and missed one point. The geometry was widened before the comparison.
- The ground is rigid; the hose is a fixed rigid cylinder. No mud, loose soil
  or grass. Localisation is perfect.

## Robot comparison on random orchard ground

Run `5a7c94842a56` (commit `84a5da8`). Twenty random grounds: rough soil and,
by chance, an irrigation basin ring, a raised bed and furrows, with stones,
fallen sticks, drip hoses and loose lemons. Each leg is planned with A* on the
true map; stones and the trunk are avoided, the rest has to be crossed. Design
fixed beforehand in [HYPOTHESES.md](HYPOTHESES.md) (second addendum of
2026-12-12). Same robots and metrics as above.

| | Rover | Hexapod |
|---|---|---|
| Photo points reached % | 73 ± 8 | 62 ± 11 |
| Points with no path to them % | 23 ± 5 | 23 ± 5 |
| Reached, among points that had a path % | 94 ± 7 | 79 ± 12 |
| Route time s | 138 ± 48 | 258 ± 93 |
| Tilt at shutter deg | 10.1 ± 1.8 | 6.8 ± 1.3 |
| Energy J/m | 310 ± 258 | 412 ± 23 |

Paired by ground, the rover reaches 10.5 ± 7.6 percentage points more than the
hexapod. Neither robot completed all 20 points on any ground, and neither
tipped over. Full table: `analysis/tables/locomotion_orchard_summary.csv`.

![Random orchard ground](analysis/figures/fig_locomotion_orchard.png)

How to read it:

- About a quarter of the photo points are lost before moving: a stone sits too
  close for the planner's clearance (0.25 m plus the stone). This share is set
  by the guessed number and size of stones and by that clearance, and is the
  same for both robots by construction.
- Among the points that can be planned to, the rover almost always arrives and
  the open-loop hexapod fails about one time in five, mostly at rings and
  furrows.
- The rover again pays in camera tilt.
- **The ground is plausible, not measured.** Every size and probability in
  `configs/locomotion_orchard.yaml` is a guess. These rates describe the
  generator until its parameters are measured in an orchard.
- The planner knows the map exactly, the ground is rigid, and there is no
  grass or mud.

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
| Locomotion: orchard ground is rough soil plus, by chance, a basin ring, a raised bed and furrows, with stones, sticks, hoses and loose fruit. All sizes and probabilities are guesses | every key under `terrains` in `configs/locomotion_orchard.yaml` |
| Locomotion: on orchard ground the planner knows the true map, avoids stones and the trunk, and crosses everything else | `planner.stone_clearance` (0.25 m), `planner.margin` (0.05 m), `planner.cell` (0.05 m) |
| Locomotion: both robots are invented, weigh the same and carry the camera at the same height | `total_mass` (12 kg), `camera_height` (0.30 m) in `configs/locomotion.yaml` |
| Locomotion: rover is a four-wheel skid-steer with rounded tyres, speed-controlled wheels and a rocker per side coupled by a differential | `wheel_radius` (0.10 m), `wheelbase` (0.30 m), `track` (0.44 m), `max_wheel_torque` (12 N m), `max_speed` (0.5 m/s) |
| Locomotion: hexapod has 18 position-controlled joints and plays a fixed tripod gait with no terrain feedback | `coxa`, `femur`, `tibia` (0.06, 0.18, 0.30 m), `max_joint_torque` (25 N m), `period` (0.8 s), `step_height` (0.10 m), `max_speed` (0.25 m/s) |
| Locomotion: rigid ground with one friction coefficient; ridges are parallel sinusoids; the hose is a fixed rigid cylinder | `friction` (1.0), `ridge_height`, `ridge_wavelength` (0.8 m), `hose_radius` (8 mm) |
| Locomotion: navigation knows the true pose; a point is reached within a tolerance; the shutter fires after a fixed wait | `reach_tolerance` (0.10 m), `settle_time` (1.0 s), `shutter_window` (0.2 s), `point_timeout` (60 s) |
| The crown is a full ellipsoid, or a dome with a flat base at skirt height. In the dome the leaf shell covers top and sides only; the base is open to the interior | `crown_shape` (ellipsoid), `crown_exponent` (0.5) |
| A leaf's upper side is the one whose normal points above the horizontal. Leaf orientation is uniformly random, so many leaves are steep | none (follows from the leaf model) |
| A leaf side is observed when half of a 3 x 3 grid of its points is unoccluded and in the image | `leaves.n_side` (3), `leaves.min_visible_frac` (0.5) |
| Usable detail is set by image sampling along the leaf's most foreshortened direction; blur, exposure and focus are ignored | `leaves.min_px_per_mm` (0.25, 0.5, 1.0) |
| The trunk is a vertical cylinder that stops at the crown skirt | `trunk_height` (0.5 m), `trunk_radius` (0.08 m) |
| Wood inside the crown is a few straight tapered limbs: main branches from the trunk top to the shell boundary, each with secondary limbs. No twigs | `n_main_branches` (4), `n_sub_branches` (3), `branch_radius` (0.035 m) |
| The crown is an ellipsoid, circular in plan | `crown_radius` (1.8 m), `tree_height` (3.5 m) |
| The crown splits into an interior and an outer shell at a fixed normalised radius | `shell_inner` (0.7) |
| Leaves are flat opaque squares of one size | `leaf_size` (0.08 m) |
| Leaf orientation is uniformly random (spherical leaf angle distribution) | none |
| Leaf count follows from a leaf area density over the crown volume | `leaf_area_density` (1.0 m²/m³) |
| A share of leaves is confined to the outer shell, the rest uniform in the crown | `leaf_shell_frac` (0.5) |
| Leaves are placed independently: no clumping on shoots | none |
| Fruit are spheres of one size | `fruit_radius` (0.03 m), `n_fruits` (150) |
| A fixed share of fruit lies in the interior, uniform in volume within each zone | `fruit_interior_frac` (0.5) |
| Fruit do not overlap each other or the branches, but may intersect leaves | none |
| Fruit positions are independent of leaf positions | none |
| The camera is an ideal pinhole: no distortion, blur, exposure or depth of field | `hfov_deg` (66), `width`, `height` (4608 x 2592) |
| "Visible" is purely geometric: no detector, no lighting, no colour contrast | `min_diameter_px`, `min_visible_frac`, `n_samples` |
| Partial visibility is measured over the fruit's image silhouette | `n_samples` (32) |
| The ground and neighbouring trees do not occlude | none |
| Aerial, exterior and under-canopy cameras share the same intrinsics | `camera` block of the config |
| Camera poses are exact: no positioning or pointing error | none |
| Gap fraction counts every ray that hits nothing as sky, on a coarse pixel grid, averaged over views around the trunk | `gap_fraction` block (4 views, 96 x 54 grid) |

## Layout

```
undercanopy/
  tree.py        # procedural tree generator
  camera.py      # pinhole camera and view sets
  visibility.py  # ray casting, visibility criterion, gap fraction
  run.py         # CLI: YAML config -> results.jsonl
configs/
tests/
analysis/        # scripts that generate each figure and table
docs/field_protocol.md
HYPOTHESES.md    # hypotheses and thresholds, fixed before the sweeps
```

## License

Code: MIT, see [LICENSE](LICENSE).
