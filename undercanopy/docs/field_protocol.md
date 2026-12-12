# Field protocol

**Draft.** Only the calibration photo is specified so far. The rest of the
protocol (aerial and exterior photos, robot-height photos, manual reference
count, tree measurements) is written in milestone 3.

## Upward photo from the trunk (leaf density calibration)

Purpose: measure the **gap fraction**, the share of the image that is open sky
when looking straight up from next to the trunk. The simulator computes the
same quantity (`trunk_gap_fraction`), and the leaf density used to evaluate H1
is the one whose simulated gap fraction matches this measurement.

The simulated photo is defined by the `gap_fraction` block of
`configs/h1_sweep.yaml`. Take the real one the same way, or change that block
to match what was actually done.

Per tree, **4 photos**, one on each side of the trunk (N, E, S, W):

1. Camera: Raspberry Pi Camera Module 3, standard lens (66° horizontal), full
   resolution (4608 x 2592), no digital zoom, no cropping.
2. Lens **0.3 m above the ground** and **0.3 m from the centre of the trunk**
   (measure from the bark and add the trunk radius).
3. Lens pointing **straight up**. Use a bubble level on the camera back.
4. **Top of the image pointing away from the trunk.**
5. Sky must be separable from canopy: shoot under even overcast, or with the
   sun outside the frame. Lock exposure so the sky is bright but leaves do not
   bloom into it. No flash.
6. Nothing else in the frame: no hands, no hat, no neighbouring structures.

Record for each photo: tree id, side (N/E/S/W), date and time, sky condition,
and the actual camera height and trunk distance if they differ from 0.3 m.

Record for each tree, because the simulated tree must have the same shape
before the two gap fractions can be compared: total height, crown radius
(drip line, mean of two perpendicular directions), skirt height (ground to the
lowest foliage), and trunk diameter at 0.2 m.

Processing: classify each pixel as sky or not-sky (threshold on the blue
channel or on brightness), and report sky pixels / all pixels per photo and the
mean of the four. Keep the original files.

Known weakness: in simulation the gap fraction falls below 1 % at the leaf
densities where exterior views start to miss a large share of the fruit (see
the README). A real photo cannot resolve values that small reliably, because
thresholding noise and neighbouring trees are of the same order. If the
orchard measurement comes out below about 1 %, it bounds the density from
below but does not pin it down, and a second calibration measure is needed.
