# Chapter 6 examining-board revision: the flight-error figures and statistics

The scripts that produced the real-flight numbers of Section 6.3 and Table 6.1 in
the corrected dissertation (August 2026) — among them the **1.43 m median
ground-plane error with the target in view** and the **1.05 m floor** for the
unfiltered single-frame lift quoted in the top-level README.

They are kept here as a provenance record, apart from the library, because they
**do not run on anything this repository ships**: they need the TU Berlin flight
recording, the stored detections and the manual floorplan ground truth, none of
which is redistributed (see [`data/README.md`](../../data/README.md)). With that
data, they reproduce the reported JSON exactly.

## What is here

| file | what it does |
|---|---|
| `verify_projection.py` | the foot-pixel → ground-plane projection alone, no filter, scored frame by frame against the floorplan GT; gives the 1.05 m geometric floor |
| `verify_ekf.py` | re-runs the EKF on the stored detections and localises where the map error comes from; `main(reset_gap_s=...)` is the gap-reset filter the figures use |
| `cap6_figs.py` | first corrected figures (June 2026): `tracking_traj.pdf`, `tracking_errors.pdf`, `cap6_stats_corrected.json` |
| `cap6_figs_v2.py` | **the version in the dissertation.** Replaces the ad-hoc false-positive heuristics of `cap6_figs.py` (a 4 m/s speed test and two hand-picked time windows) with one physical visibility test, applied identically to the figure and the statistics; adds `error_vs_range.pdf`; writes `cap6_stats_v2.json` |
| `single_target_tracking.py` | the legacy tracker module the above import, vendored so they run unchanged — superseded by `src/uavtrack` for any new work |
| `_paths.py` | where the data is read from and outputs go |

### The visibility test (`cap6_figs_v2.visibility_mask`)

The examining board asked that frames in which the camera is not looking at the
target — during the platform's 360° yaw sweeps — be excluded on physical grounds
rather than by a tuned threshold. A detection counts as "target in view" only if

1. its back-projected ray intersects the ground plane in front of the camera,
2. the resulting floor point lies within `MARGIN` = 2 m of the surveyed tatami, and
3. at least one surveyed tatami corner projects inside the image.

The mask is applied to the **metric**, not to the filter: the EKF runs exactly as
before, so the "all frames" row stays comparable with the previously reported
numbers. On the flight: 626 active frames, 106 rejected (37 ray never hits the
floor, 69 outside the tatami).

## Running

```bash
cd experiments/cap6-board-revision
export CAP6_DATA_ROOT=/path/to/tracker/working/tree   # holds data/ and output/, see _paths.py
export DISS_CAP6=/path/to/dissertation/Cap6            # figures (default ./figures)
python cap6_figs_v2.py
```

`numpy`, `scipy`, `opencv-python` and `matplotlib` are enough; `ultralytics` is not
needed, because the detections are replayed from `detections.npz`.

Expected `cap6_stats_v2.json` (abridged):

| regime | n | median | RMSE | p90 |
|---|---|---|---|---|
| target in view | 103 | 1.43 m | 2.46 m | 3.45 m |
| all frames | 128 | 1.75 m | 6.27 m | 7.75 m |
| geometry only (no filter) | 135 | 1.05 m | 1.36 m | 2.15 m |

## What changed from the originals

Only the data and output paths (now `_paths.py`, driven by environment variables
instead of a fixed position in the TU Berlin workspace), the translation of a few
Portuguese comments, and the YOLO imports of the legacy module, made optional.
No computation was touched; re-run on the original data, `cap6_figs.py` and
`cap6_figs_v2.py` reproduce `cap6_stats_corrected.json` and `cap6_stats_v2.json`
with identical values.
