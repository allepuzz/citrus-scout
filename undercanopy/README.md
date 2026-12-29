# undercanopy

What can a ground robot under a lemon tree see of its leaves, and which robot
gets there? All in simulation, as a first step towards disease scouting from
the ground.

- No real data: every number comes from the simulator, uncalibrated.
- Exploratory: no hypothesis is confirmed or refuted. See [HYPOTHESES.md](HYPOTHESES.md).
- Seen is not detected. No claim is made about any disease.

## Run

Needs [uv](https://docs.astral.sh/uv/). CPU only.

```bash
uv sync
uv run pytest

# Leaf study (5 min), figure and table
uv run python -m undercanopy.run configs/leaf_sweep.yaml --out results/leaf_sweep.jsonl
uv run python analysis/fig_leaves.py

# Robot comparison: tidy terrains, then random orchard ground
uv run --group locomotion python -m locomotion.run configs/locomotion.yaml --jobs 8
uv run python analysis/fig_locomotion.py
uv run --group locomotion python -m locomotion.run configs/locomotion_orchard.yaml --out results/locomotion_orchard.jsonl --jobs 8
uv run python analysis/fig_locomotion.py results/locomotion_orchard.jsonl

# Exploring robot: nearest edge against most valuable photo
uv run --group locomotion python -m locomotion.photo_value configs/locomotion_orchard.yaml --robots rover steer_rover hexapod hexapod_touch --seeds 3 4 5 --choose value

# One run as a video, or in a 3D window
uv run --group locomotion python -m locomotion.render configs/locomotion_orchard.yaml --robot rover --explore --out videos/rover_explore0.mp4
uv run --group locomotion python -m locomotion.view configs/locomotion_orchard.yaml --robot steer_rover
```

Each run appends one JSON line with config, seed, git commit and results.
`results/` and `videos/` are not versioned.

## Leaves: what each view set sees

Share of leaves, in %, with **upper side / underside** seen at 0.5 px/mm.
30 trees per density, intervals below 1 point.

| Leaf density [m2/m3] | Aerial + exterior | Under-canopy alone | All three |
|---|---|---|---|
| 1 | 50.3 / 62.6 | 4.8 / 74.3 | 51.9 / 92.1 |
| 2 | 32.1 / 39.9 | 2.9 / 50.2 | 33.9 / 71.8 |
| 4 | 16.7 / 20.4 | 1.3 / 19.2 | 17.7 / 35.5 |
| 8 | 8.3 / 10.0 | 0.6 / 6.5 | 8.7 / 15.2 |

![Leaf coverage](analysis/figures/fig_leaf_coverage.png)

- Views from below add 15 to 32 points of undersides, up to density 4.
- They add almost nothing to upper sides: the camera looks straight up.
- From density 3 upwards most leaves are seen by nobody.
- A dome crown instead of an ellipsoid lowers the gain by 5 points at most.
- Which density is a real lemon tree is unknown until measured in the orchard.

Tables: [leaf_summary.csv](analysis/tables/leaf_summary.csv),
[leaf_shapes.csv](analysis/tables/leaf_shapes.csv). The earlier fruit study is
in [h1_summary.csv](analysis/tables/h1_summary.csv).

## Robots

All four are invented for this study. One joint and one motor per degree of
freedom, a mass budget per part, and a validity check on every run.

| Robot | Mass | Moves by |
|---|---|---|
| `rover` | 12 kg | four wheels, skid steering, rocker per side |
| `steer_rover` | 13.5 kg | four wheels, each steered on its own kingpin |
| `hexapod` | 12 kg | 18 servos, fixed tripod gait, no contact sensing |
| `hexapod_touch` | 12 kg | the same body; feet feel the ground and the body is levelled |

Task: visit 20 photo points under one tree and stop at each.

### Tidy terrains

Points reached % and, after the dot, camera tilt at the shutter in degrees.
Ten seeds per terrain, flat is one run. All 164 runs pass the validity check.

| Terrain | `steer_rover` | `rover` | `hexapod_touch` | `hexapod` |
|---|---|---|---|---|
| flat | 100 · 0.0 | 100 · 0.0 | 100 · 0.2 | 100 · 0.0 |
| hose, 16 mm | 100 · 0.1 | 100 · 0.1 | 100 · 0.2 | 100 · 0.0 |
| ridges 5 cm | 100 · 4.0 | 100 · 4.0 | 100 · 0.2 | 100 · 1.8 |
| ridges 10 cm | 100 · 8.0 | 100 · 8.2 | 100 · 0.4 | 84 ± 18 · 3.8 |
| ridges 15 cm | 100 · 12.1 | 100 · 11.9 | 96 ± 10 · 0.8 | 4 ± 6 · 4.7 |

![Robots on tidy terrains](analysis/figures/fig_locomotion.png)

- The blind hexapod fails on tall ridges and tips over on 4 of 10 at 15 cm.
- With foot contact and levelling the same body crosses them and shoots level.
- The rovers reach everything but shoot tilted by the slope they stand on.

All metrics: [locomotion_summary.csv](analysis/tables/locomotion_summary.csv).

### Random orchard ground

Twenty random grounds: rough soil, basin rings, beds, furrows, stones, sticks,
hoses and loose lemons. Each leg is planned with A* on the true map.

| | `steer_rover` | `rover` | `hexapod_touch` | `hexapod` |
|---|---|---|---|---|
| Points reached % | 77 ± 5 | 72 ± 7 | 77 ± 5 | 64 ± 12 |
| Reached, among points with a path % | 100 ± 0 | 94 ± 7 | 99.7 ± 0.6 | 82 ± 14 |
| Route time s | 51 ± 3 | 134 ± 69 | 117 ± 11 | 246 ± 116 |
| Tilt at shutter deg | 7.6 ± 1.4 | 8.1 ± 1.4 | 1.2 ± 0.3 | 6.8 ± 1.3 |
| Energy J/m | 39 ± 1 | 154 ± 73 | 435 ± 11 | 361 ± 22 |

![Robots on random orchard ground](analysis/figures/fig_locomotion_orchard.png)

- About 23 % of the points have no path: a stone sits too close. Same for all robots.
- Paired by ground, feeling the ground gains the hexapod 13.5 ± 10.4 points.
- The steered rover reaches every point that has a path, fastest and cheapest.
- Legs cost 2 to 11 times the energy per metre of wheels.
- 3 of 80 runs fail the validity check for sinking into the ground (one `rover`, one of each hexapod). The `rover` tipped over on one ground.
- The touch controller's constants were tuned on orchard grounds 0 to 7, which are among these twenty.

All metrics: [locomotion_orchard_summary.csv](analysis/tables/locomotion_orchard_summary.csv).

### Twenty grounds nobody tuned on

The same comparison on grounds 20 to 39, with nothing changed. Planned in
[HYPOTHESES.md](HYPOTHESES.md) before the run.

| | `steer_rover` | `rover` | `hexapod_touch` | `hexapod` |
|---|---|---|---|---|
| Points reached % | 78 ± 5 | 78 ± 4 | 78 ± 5 | 68 ± 8 |
| Reached, among points with a path % | 100 ± 0 | 99.4 ± 0.8 | 99.4 ± 1.3 | 87 ± 9 |
| Route time s | 52 ± 2 | 93 ± 9 | 112 ± 14 | 212 ± 81 |
| Tilt at shutter deg | 6.7 ± 1.5 | 6.9 ± 1.5 | 1.1 ± 0.4 | 6.2 ± 1.3 |
| Energy J/m | 39 ± 1 | 105 ± 7 | 432 ± 15 | 356 ± 18 |

![Robots on held-out orchard ground](analysis/figures/fig_locomotion_orchard_heldout.png)

- The order of the robots holds on new grounds.
- Paired by ground, feeling the ground gains the hexapod 9.8 ± 7.3 points.
- No robot tipped over. 3 of 80 runs fail the validity check for sinking into the ground (two `rover`, one `hexapod_touch`).
- New draws from the same generator, not another kind of ground.

All metrics: [locomotion_orchard_heldout_summary.csv](analysis/tables/locomotion_orchard_heldout_summary.csv).

## What each robot's photographs see

The leaf study assumes 20 level photographs, one exactly at each point. Here
each robot's own photographs are cast on the tree: only the points it reached,
with the camera where and how it really stood. Share of all leaf undersides
that are hidden from outside and found, at 0.5 px/mm, leaf density 2, grounds
20 to 39. From outside 40 % of the undersides are seen.

| Photographs | `steer_rover` | `rover` | `hexapod_touch` | `hexapod` |
|---|---|---|---|---|
| Ideal grid of 20 | 32.0 ± 0.3 | 32.0 ± 0.3 | 32.0 ± 0.3 | 32.0 ± 0.3 |
| Level, at the points reached | 26.6 ± 1.3 | 26.5 ± 1.2 | 26.5 ± 1.3 | 23.8 ± 2.4 |
| The robot's real camera | 24.7 ± 1.6 | 24.3 ± 1.6 | 25.8 ± 1.3 | 21.8 ± 2.7 |
| Real camera, 1/30 s exposure | 24.4 ± 1.5 | 24.1 ± 1.6 | 13.3 ± 1.5 | 13.9 ± 2.3 |
| The same, shooting once still | 24.6 ± 1.6 | 24.1 ± 1.7 | 24.3 ± 1.9 | 21.1 ± 2.6 |

![Leaves seen by each robot](analysis/figures/fig_leaves_seen.png)

- Most of the loss is points not reached. Tilt and position cost 1 to 2 points.
- One second after stopping the hexapods still turn about 2 deg/s, the rovers 0.2. At 1/30 s that blur halves what the hexapods see.
- Waiting until the gyroscope reads below 0.25 deg/s removes it. The wait grows from 1 s to 1.2 s for `steer_rover` and 2.0 s for `hexapod_touch`.
- With a still camera the three robots that reach their points see the same. The difference between robots is in getting there.
- Grounds 0 to 19 and leaf density 4 give the same pattern.
- With the longer wait `hexapod_touch` takes 168 s instead of 112 s. All of it comes from 5 of the 40 grounds, where it wedges against an obstacle and loses every later point: it has no way out.
- Waiting does not seem to cause that. On 40 further grounds (100 to 139, a side check outside the study) it wedged on one, the same under a 1 s wait, a 2 s wait and the still rule.
- Exposure times are assumed, blur is an upper bound, and the still rule was chosen after seeing the blur. See [HYPOTHESES.md](HYPOTHESES.md).

Tables: [leaves_seen_summary.csv](analysis/tables/leaves_seen_summary.csv),
[leaves_seen_still_summary.csv](analysis/tables/leaves_seen_still_summary.csv).

## Exploring robot

No photo grid: the robot maps the tree's outline from its own photos and stops
when it is closed. Two rules, nothing learnt: nearest open edge, or the photo
worth most. It drops a goal after 6 s without getting nearer. Grounds 20 to
39, leaf density 4, 12 723 leaves. Undersides added are those hidden from
outside, as a share of all leaves; the ideal grid of 20 photos adds 15 %.

| Robot | Rule | Added, 10 photos % | 20 photos % | Photos | Goals dropped | Route time s |
|---|---|---|---|---|---|---|
| `steer_rover` | nearest | 4.3 ± 0.3 | 9.5 ± 0.5 | 26 ± 2 | 1.4 ± 1.2 | 77 ± 5 |
| `steer_rover` | value | 5.9 ± 0.3 | 11.7 ± 0.3 | 38 ± 1 | 2.5 ± 1.1 | 117 ± 5 |
| `rover` | nearest | 5.2 ± 0.3 | 10.0 ± 0.4 | 25 ± 1 | 1.4 ± 0.7 | 131 ± 10 |
| `rover` | value | 5.8 ± 0.3 | 10.5 ± 1.5 | 29 ± 6 | 2.0 ± 0.7 | 140 ± 28 |
| `hexapod_touch` | nearest | 4.7 ± 0.4 | 9.6 ± 0.5 | 25 ± 1 | 0.7 ± 0.4 | 156 ± 7 |
| `hexapod_touch` | value | 6.1 ± 0.2 | 12.0 ± 0.3 | 38 ± 1 | 6.2 ± 4.6 | 283 ± 41 |
| `hexapod` | nearest | 4.2 ± 0.6 | 8.5 ± 1.1 | 23 ± 4 | 8.9 ± 4.6 | 170 ± 28 |
| `hexapod` | value | 5.8 ± 0.4 | 11.5 ± 1.1 | 35 ± 4 | 16.7 ± 8.2 | 312 ± 57 |

![Exploring robot on twenty grounds](analysis/figures/fig_photo_choice_heldout.png)

- Paired by ground, choosing by value adds 2.2 to 3.0 points in the first 20 photos for three robots, and 0.6 ± 1.5 for the `rover`.
- The `rover` tipped over on 6 of 20 grounds when choosing by value, and on none when going to the nearest edge. Not investigated.
- Choosing by value takes about 12 more photos and 40 to 140 s longer.
- The value given to a photo beforehand follows what it brings: correlation 0.70 over 4 595 photos.
- 4 of 160 runs fail the validity check, all of the blind `hexapod`.
- The value rule was chosen on grounds 3, 4 and 5 after seeing results; these twenty came later. The tree stands on z = 0 here and the camera is taken as level.

All metrics: [photo_choice_heldout_summary.csv](analysis/tables/photo_choice_heldout_summary.csv).

## Limits

- Rigid ground. No mud, loose soil or grass.
- The planner knows the map and the robot knows its pose exactly.
- Orchard ground is plausible, not measured: every size and probability is a guess.
- Route times follow from the assumed top speeds.
- Leaves are flat squares with random orientation; the camera is an ideal pinhole.
- No focus, light or rolling-shutter model; the gyroscope has no noise.
- Every parameter and its default lives in `configs/`.

## Layout

```
undercanopy/   tree, camera, ray-cast visibility
locomotion/    MuJoCo robots, terrains, planner, explorer, validity, videos
configs/       one YAML per study
analysis/      scripts for each figure and table
docs/          field protocol (draft)
```

MIT, see [LICENSE](LICENSE).
