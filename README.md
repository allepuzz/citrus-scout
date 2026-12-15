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

@@TIDY@@

@@ORCHARD@@

## Exploring robot

No photo grid: the robot maps the tree's outline from its own photos and stops
when it is closed. Two rules, nothing learnt: nearest open edge, or the photo
worth most. It drops a goal after 6 s without getting nearer. Mean of 3
grounds, leaf density 4, 12 723 leaves.

| Robot | Rule | Undersides added, 10 photos | 20 photos | Photos | Goals dropped | Route time s |
|---|---|---|---|---|---|---|
| rover | nearest | 667 | 1253 | 26 | 1 | 155 |
| rover | value | 762 | 1493 | 36 | 3 | 210 |
| steer_rover | nearest | 550 | 1193 | 30 | 1 | 97 |
| steer_rover | value | 817 | 1566 | 37 | 0 | 109 |
| hexapod | nearest | 587 | 1289 | 29 | 18 | 331 |
| hexapod | value | 799 | 1337 | 27 | 65 | 317 |

- Choosing by value adds 19 to 31 % more undersides in the first 20 photos on wheels.
- The hexapod drops many goals at rings and furrows; on one ground it stopped after 12 photos.
- The value given to a photo beforehand follows what it brings: correlation 0.71.
- Three grounds only, so no intervals. The value rule was chosen after seeing results.
- Tree against sky is read from the true tree, with no error.

## Limits

- Rigid ground. No mud, loose soil or grass.
- The planner knows the map and the robot knows its pose exactly.
- Orchard ground is plausible, not measured: every size and probability is a guess.
- Route times follow from the assumed top speeds.
- Leaves are flat squares with random orientation; the camera is an ideal pinhole.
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
