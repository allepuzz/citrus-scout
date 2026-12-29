# Hypotheses

Recorded on **2026-12-10**, before any sweep was run. The git history of this
file is the evidence of that order. Thresholds are not to be edited after
results exist; later changes go in a dated addendum at the bottom.

The question, hypotheses and thresholds are the author's (Ángel Allepuz). They
were stated in Spanish; the original wording is kept next to the translation.

## Question

How much of the fruit on a lemon tree cannot be seen from outside the crown, and
how much of it does a ground robot recover by photographing upwards from the
ground?

> ¿Cuánta fruta de un limonero no se ve desde fuera de la copa, y cuánta
> recupera un robot terrestre que fotografía desde el suelo hacia arriba?

## H1 (occlusion)

At realistic leaf density, aerial and exterior views together see less than
**60 %** of the fruit, and under-canopy views add at least **15 percentage
points**.

- **Refuted** if under-canopy views add fewer than **5** points.
- Between **5 and 15** points: reported as a **small effect**.

> Aéreas + exteriores ven menos del 60 % de la fruta; bajo copa añade al menos
> 15 puntos; refutada si añade menos de 5; entre 5 y 15 se reporta como efecto
> pequeño.

## H2 (planning)

With a budget of N images, choosing the views recovers more fruit than a fixed
circle around the trunk.

- Primary budget: **N = 8**. Secondary: **N = 4** and **N = 16**.
- Comparison is **paired by tree**.
- **Refuted** if the 95 % confidence interval of the difference includes 0.

> Con un presupuesto de N imágenes, elegir las vistas recupera más fruta que un
> círculo fijo alrededor del tronco. N = 8 (secundarios 4 y 16), comparación
> pareada por árbol, refutada si el IC del 95 % de la diferencia incluye 0.

## What "realistic leaf density" means

It is not a number chosen in advance. It will be set by calibration: the
realistic density is the simulator leaf density whose **gap fraction, looking
straight up from next to the trunk**, matches the gap fraction measured in the
orchard with the same camera and the same framing (see
`docs/field_protocol.md`).

Until that measurement exists, H1 cannot be evaluated. Milestone 1 therefore
runs with leaf density as a sweep variable and reports results against the
simulated gap fraction; it does not pronounce on H1.

## Operational definitions

These were not part of the author's statement. They are the implementer's
reading of it, fixed here so that they also predate the sweeps.

- "Fraction of fruit seen" by a set of views: share of a tree's fruit that is
  visible, under the criterion in the README, from at least one view of the set.
- "Aerial and exterior together": the union of the `aerial` and `exterior`
  view sets as configured in `configs/h1_sweep.yaml`.
- "Under-canopy adds X points": fraction seen by all three sets together minus
  fraction seen by aerial and exterior together, in percentage points.
- Statistics: mean over at least 30 random trees per configuration, with a
  95 % Student-t confidence interval between trees.
- H2's "choosing the views" refers to the greedy planner that does not use
  ground truth (milestone 2). The oracle is an upper bound, not the test.

---

## Addendum, 2026-12-11: change of question

Decided by the author on 2026-12-11, after seeing the milestone 1 results
(run `91ea74bb6c0e`). The text above is left untouched.

### What changes

- The fruit count is dropped as the main goal. In the author's orchard the
  count comes for free with the manual harvest. The manual work worth saving is
  the **early detection of disease**, which is what the companion project
  (citrus-scout) is about.
- New question: **how much of the leaf surface, upper side and underside, does
  each platform see with enough detail to look for symptoms, and how well and
  how fast can different ground robots collect those views?**
- Target date moves to **2027-01-21**. The output is a blog post, not a paper.

> El recuento está bien pero lo quitamos, e investigamos si con diferentes
> robots terrestres podemos hacer mejores detecciones de enfermedades.

### Status of H1 and H2

- **H1 was never evaluated.** It needed a field calibration of leaf density
  that was not done. The milestone 1 numbers stay in the README as a secondary
  result. They are not presented as confirming or refuting H1.
- **H2 was never tested.** No planner was built.

### The new study is exploratory

The author chose not to state thresholds: "lo que salga, sale". There is
therefore **no hypothesis to confirm or refute**, and the write-up must not
present any result as a confirmed prediction.

### Definitions fixed before the first leaf sweep

These are the implementer's choices, written down before any leaf result
exists so that they cannot be tuned afterwards.

- Each leaf has two sides. The **upper side** is the one whose normal has a
  positive vertical component; the **underside** is the other one.
- A camera observes one side of a leaf when at least **50 %** of a 3 x 3 grid
  of points on the leaf project inside the image with a free ray to the camera.
- The **resolution** of that observation is the image sampling on the leaf
  along its most foreshortened direction:
  `focal_px / depth * |cos(incidence)|`, in pixels per millimetre.
- A side counts as **seen at threshold T** by a view set when some camera of
  the set observes it with resolution of at least T. Results are reported at
  **T = 0.25, 0.5 and 1.0 px/mm**. Which of these is enough to detect a real
  symptom is not known and is not claimed.
- The simulator says whether a leaf is seen and at what resolution. It does
  **not** say whether a disease would be detected.
- View sets, tree model and statistics are those of milestone 1 (30 trees per
  point, mean and 95 % Student-t interval), with 50 % of fruit in the interior.
- The robot comparison (wheeled, tracked, whegs, hexapod) is done in MuJoCo
  with open-loop control. Its metrics will be fixed in a further dated addendum
  before the first comparison run.

---

## Addendum, 2026-12-12: robot comparison

Written before any locomotion run. Exploratory, like the leaf study: no
thresholds, nothing to confirm or refute.

### Decisions by the author

- The hexapod is an **invented, orchard-sized machine**, not the author's
  desktop hexapod (about 30 cm wide, body 6 cm above the ground), which is too
  small for orchard ground. Its dimensions, mass and motors are assumptions.
- First pair compared: **four-wheel skid-steer rover** and **18-DoF hexapod**.
  Tracked and wheg robots follow only if time allows.
- Terrains: **flat**, **ridged** and **flat with an irrigation hose across**.

### Task

Each robot carries an upward camera 0.30 m above flat ground and visits the
under-canopy photo points of one tree (the grid of `configs/leaf_sweep.yaml`),
in a fixed order, stopping at each one to take a picture.

### Metrics, fixed here

1. **Points reached**: share of photo points where the camera came within
   0.10 m horizontally and the robot was commanded to stop, before a per-point
   time limit.
2. **Route time**: simulated time to finish the route, stops included.
3. **Camera motion at the shutter**: peak angular speed of the camera and tilt
   of its optical axis from the vertical, during a fixed window after a fixed
   settling time at each stop. Also the RMS angular speed while moving.
4. **Energy**: integral of the absolute mechanical power of every actuator,
   in total and per metre travelled.

### Implementer's choices, fixed here

- Both robots have the **same total mass** and fit under the crown skirt.
- "Open loop" means the wheels and the gait get **no terrain feedback**: no
  contact sensing, no body levelling, no learned controller. Navigation to each
  point uses the simulator's true pose and the same simple go-to-point rule
  for both robots. Localisation error is not modelled.
- The ground is rigid. Mud, loose soil, grass and a flexible hose are not
  modelled; the hose is a fixed rigid cylinder.
- **Route time depends directly on the top speeds assumed for each robot**, so
  it must be reported as a consequence of those assumptions, not as a finding.
- Randomness: each seed draws the direction and offset of the ridges or of the
  hose. Flat ground has no randomness.
- All numeric values (dimensions, masses, torque and speed limits, ridge
  heights, tolerances, time limits) live in the locomotion config files and in
  the README assumptions table.

---

## Addendum, 2026-12-12 (second): random orchard ground

Written after the first robot comparison (run `f33fab9a9574`) and before any
run on the terrain described here.

### Why

The author judged the first terrains too tidy: regular ridges and straight
paths make the outcome obvious. The comparison should say something about the
real usefulness of ground robots, so each example must be a different,
cluttered ground on which the robot has to find a hard path.

> Los caminos son muy obvios; la gracia es que se le pongan entornos aleatorios
> en cada ejemplo y tenga que tomar un camino difícil cada vez.

### What is added

- A fourth terrain kind, **orchard**. Each seed draws: rough soil, and with
  some probability an irrigation basin ring around the trunk, a raised bed
  along the row and furrows beside it; stones, fallen branches, drip hoses
  along the row, and loose lemons that can be pushed.
- A **path planner**: A* on a grid, with the true map. Stones and the trunk are
  avoided; rough soil, rings, beds, furrows, hoses, branches and loose fruit
  have to be crossed. Both robots use the same planner and the same clearance
  around stones.
- A photo point is **blocked** when the planner finds no way to it. Blocked
  points count as not reached and are also reported separately.

### What does not change

Task, metrics, robots, controllers and the meaning of "open loop" are those of
the first addendum of this date. The first run stays in the README.

### Limits, stated in advance

- The ground is **plausible, not measured**. Every size and probability is the
  implementer's guess and lives in `configs/locomotion_orchard.yaml`. Until
  they are measured in an orchard, success rates describe this generator, not
  a real field.
- Rigid ground and rigid obstacles. No mud, loose soil, grass or weeds.
- The planner knows the map exactly. A real robot would have to perceive it.
- Exploratory: no thresholds, nothing to confirm or refute.

---

## Addendum, 2026-12-14: exploring robot, third robot, date

Written **after** the first exploring runs of 2026-12-13, so nothing here
predates its results. Exploratory, no thresholds.

- **Date.** The author moved the final date to **2026-12-31** on 2026-12-12.
- **Third robot.** `steer_rover`, four independently steered wheels, 13.5 kg
  against 12 kg. It joins both comparisons; task and metrics do not change.
- **Robot models.** Every degree of freedom is a joint with its own motor.
  Motor torque falls linearly to zero at top speed. Each run is checked for
  physical validity (`locomotion/validity.py`).
- **Exploring robot.** No photo grid is given. The robot maps tree and sky on
  a ground grid from its own photos and stops when the outline is closed.
  Two fixed rules, nothing learnt: go to the nearest open edge, or go where a
  photo is worth most for the distance.
- **Photo value.** Share of the photo's footprint known to be under the tree,
  halved for each earlier photo that covered the same cell.
- **Measure.** Leaf undersides hidden from outside the crown that each photo
  is the first to see, at leaf density 4.
- **Limits.** Tree against sky is read by ray casting on the true tree, with
  no error. Two other ways of valuing a photo were tried and dropped before
  this one, so the value was chosen with the results in view.

---

## Addendum, 2026-12-15: a hexapod that feels the ground

Written before `hexapod_touch` exists or has run. Decided by the author after
watching the open-loop hexapod rock on a ridge without advancing.

- **Why.** Measured on one stuck stretch: no joint at its limit, motors not
  saturated, body not touching, but only 2.2 feet down on average and 20 cm of
  relief between the feet. The machine is able; the gait is blind.
- **What is added.** A fourth robot, `hexapod_touch`: the same body, legs,
  motors and mass as `hexapod`, with another controller.
- **Sensors.** A contact switch in each foot and the body's roll and pitch.
  Both are read from the simulator without noise or delay. Their mass is
  ignored.
- **Rules, nothing learnt.** A swinging foot comes down until it touches,
  instead of stopping at a fixed height. A standing foot that loses the ground
  reaches down for it. The body is levelled from the measured tilt.
- **What does not change.** Task, metrics, terrains, planner and navigation.
  `hexapod` stays in every comparison as the open-loop reference, and the
  definition of "open loop" above still describes it and the rovers.
- **Limit, stated in advance.** The controller's constants will be tuned on
  orchard grounds, so its results are those of a tuned controller.

---

## Addendum, 2026-12-20: grounds the touch controller has not seen

Written before any run on orchard grounds 20 to 39. No locomotion result file
holds a seed above 19; the leaf sweeps use seeds up to 29, but for trees only.

- **Why.** The constants of `hexapod_touch` were tuned on orchard grounds 0 to
  7, which are among the twenty it was then compared on.
- **What is added.** The same comparison of the four robots on twenty new
  grounds, seeds 20 to 39 (`configs/locomotion_orchard_heldout.yaml`).
- **What does not change.** Ground generator, robots, controllers and their
  constants, planner, task and metrics. Nothing in `locomotion/control.py` or
  `locomotion/models.py` is touched between this addendum and the run.
- **Reporting.** Next to the first twenty grounds, not pooled with them.
  Exploratory, no thresholds.
- **Limit, stated in advance.** These are new draws from the same generator,
  not another kind of ground.

---

## Addendum, 2026-12-21: what each robot's photographs see of the leaves

Written before any run of this measure. Already known when writing: points
reached, tilt and rotation at the shutter on orchard grounds 0 to 39. The
choices below are the implementer's.

- **Why.** The leaf study takes 20 level photographs, one exactly at each
  point. The robot study says which points a robot reaches and how it stands
  there. Neither says how much leaf a robot's own photographs see.
- **What is added.** Each orchard run is repeated, unchanged, to record the
  camera at every photograph: position, orientation, and its peak angular and
  linear speed in the shutter window. The photographs are then cast on a tree.
- **Tree.** That of the leaf study, tree seed equal to ground seed, at leaf
  densities **2 and 4**. It stands on z = 0 and does not touch the robot.
- **Measure.** Share of all leaf undersides seen at threshold T, and the part
  of it hidden from the aerial and exterior views. T = 0.25, 0.5 and 1.0 px/mm,
  as in the leaf study.
- **Four sets of photographs per run**, so the loss can be split:
  1. `grid`: the 20 level photographs of the leaf study;
  2. `reached`: the same, only at the points the robot reached;
  3. `posed`: the robot's real camera at each stop, with its position, height,
     heading and tilt;
  4. `blurred`: `posed`, with resolution divided by the blur length in pixels
     when that is above one.
- **Blur.** `(angular speed + linear speed / depth) * exposure * focal_px`,
  taken as the same in every direction, which is an upper bound. Exposure
  **1/100 s** and **1/30 s**: both are assumptions, not measured under a tree.
- **Reporting.** Grounds 0 to 19 and 20 to 39 side by side, not pooled. Mean
  and 95 % Student-t interval over grounds; differences from `grid` paired by
  ground. Exploratory, no thresholds.
- **Limits, stated in advance.** The pose is read from the simulator without
  error. No focus, light or rolling-shutter model. One tree shape. Rotation at
  the shutter is already known to be small, so little blur is expected at rest.

---

## Addendum, 2026-12-21 (second): the tree stands on its ground

Written after one practice ground outside the study (seed 100) and before any
run on grounds 0 to 39.

- **What was seen.** On that ground a raised bed lifts the soil 0.2 to 0.36 m
  under the tree. With the tree on z = 0 the camera stood above the crown
  skirt, and that, not tilt, took most of what the photographs lost.
- **Correction.** The tree is lifted by the height of the ground at the trunk,
  as a tree planted on a bed is. Rings, furrows and roughness still move the
  camera relative to the tree.
- **Nothing else changes.**

---

## Addendum, 2026-12-21 (third): shoot when the camera is still

Written **after** the leaves-seen runs on grounds 0 to 39 and after two
practice grounds outside the study (seeds 101 and 102). Decided by the author
on seeing them.

- **What was seen.** One second after stopping, the hexapods still turn about
  2 deg/s on orchard ground, the rovers 0.2. At 1/30 s that blur halves what
  `hexapod_touch` sees. On the practice grounds the turning falls to about
  0.2 deg/s after two seconds: it is settling, not a fault of the machine.
- **New shutter rule, for every robot.** After the stop command the robot
  waits at least the 1 s of before, then until its gyroscope has read below
  **0.25 deg/s** for 0.2 s, and at most **5 s**. Then it shoots, still or not.
- **Why 0.25 deg/s.** It is half a pixel of blur at 1/30 s with this camera.
- **What does not change.** Robots, controllers, grounds, planner, the
  measure and its four sets of photographs. The gyroscope is read from the
  simulator without noise.
- **Reporting.** Next to the fixed 1 s wait, not instead of it. The wait is
  part of the route time. Photographs taken at the 5 s limit are counted.
- **Limit.** The rule and its threshold were chosen with the result in view.

---

## Addendum, 2026-12-22: the exploring robot on twenty grounds

Written before any exploring run on grounds 20 to 39. So far the exploring
robot has run on grounds 3, 4 and 5 only, and its rule for valuing a photo was
chosen with those results in view.

- **What is added.** The four robots, each with both rules (nearest open edge,
  most valuable photo), on orchard grounds 20 to 39 at leaf density 4.
- **What does not change.** Explorer, its constants, robots, controllers,
  ground generator, and the fixed 1 s wait before the shutter. The measure is
  that of the addendum of 2026-12-14: leaf undersides hidden from outside that
  each photo is the first to see, from a level camera where the robot stopped.
- **Reported.** Undersides added after 10 and after 20 photos, photos taken,
  goals dropped, route time. Mean and 95 % Student-t interval over grounds;
  value minus nearest paired by ground. Exploratory, no thresholds.
- **Limits, stated in advance.** The route runs on these grounds are already
  known. The tree stands on z = 0 here, not on its ground, as in the first
  exploring runs; tree against sky is read from the true tree.

---

## Addendum, 2026-12-22 (second): three robots are presented, not four

Decided by the author with every result in view.

- **What changes.** The README, the figures, the videos and the 3D page
  present three robots: `steer_rover`, `rover` and `hexapod_touch`, there
  called the hexapod. The open-loop `hexapod` leaves them.
- **Why.** `hexapod_touch` is the same machine with a better controller. The
  open-loop gait is a stage of its development, not a fourth design.
- **What this departs from.** The addendum of 2026-12-15 said `hexapod` would
  stay in every comparison as the open-loop reference. It no longer does.
- **What does not change.** No run is deleted or repeated. The summary tables
  in `analysis/tables/` keep the four robots, and so do the result files.
- **For the record, what the open-loop gait did.** It reached 82 ± 14 % of
  the points with a path on grounds 0 to 19 and 87 ± 9 % on grounds 20 to 39,
  and 4 ± 6 % on 15 cm ridges. Paired by ground, feeling the ground gained
  13.5 ± 10.4 and 9.8 ± 7.3 points of all points reached.
- **Limit.** The robot left out is the one that did worst, and it was left
  out after seeing that.
