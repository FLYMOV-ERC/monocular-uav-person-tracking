# Dissertation scripts: flight-error figures and statistics

The scripts that produced the flight results of the corrected dissertation
(August 2026), among them the 1.43 m median ground-plane error with the target in
view and the 1.05 m median of the single-frame projection without a filter. The
results of the paper come from [`../taes-paper`](../taes-paper), which reuses
these scripts.

They are kept apart from the library as a record of how those numbers were
obtained, and because they do not run on anything in this repository: they need
the TU Berlin flight recording, the stored detections and the manual ground truth
on the floor plan, none of which is redistributed (see
[`data/README.md`](../../data/README.md)). With that data, they reproduce the
reported JSON exactly.

## What is here

| file | what it does |
|---|---|
| `verify_projection.py` | the projection of the foot pixel onto the ground plane alone, without a filter, compared frame by frame with the ground truth; gives the 1.05 m median |
| `verify_ekf.py` | runs the EKF again on the stored detections and shows where the map error comes from; `main(reset_gap_s=...)` is the filter with re-initialization after a gap that the figures use |
| `cap6_figs.py` | first corrected figures (June 2026): `tracking_traj.pdf`, `tracking_errors.pdf`, `cap6_stats_corrected.json` |
| `cap6_figs_v2.py` | the version used in the dissertation. It replaces the ad hoc false-positive rules of `cap6_figs.py` (a 4 m/s speed test and two hand-picked time windows) with one physical visibility test, applied in the same way to the figure and to the statistics. It also draws `error_vs_range.pdf` and writes `cap6_stats_v2.json` |
| `single_target_tracking.py` | the older tracker module imported by the scripts above, copied here so that they run unchanged. For new work use `src/uavtrack` |
| `_paths.py` | where the data is read from and where the outputs go |

### The visibility test (`cap6_figs_v2.visibility_mask`)

The examining board asked that frames in which the camera is not looking at the
target, during the 360° yaw turns of the platform, be excluded for a physical
reason and not with a tuned threshold. A detection counts as "target in view"
only if

1. its back-projected ray meets the ground plane in front of the camera,
2. the resulting floor point lies within `MARGIN` = 2 m of the surveyed mat, and
3. at least one surveyed corner of the mat projects inside the image.

The mask is applied to the metric, not to the filter. The EKF runs as before, so
the "all frames" row can still be compared with the numbers reported earlier. On
the flight: 626 active frames, 106 rejected (in 37 the ray never meets the floor,
and 69 fall outside the mat).

## Running

```bash
cd experiments/cap6-board-revision
export CAP6_DATA_ROOT=/path/to/tracker/working/tree   # holds data/ and output/, see _paths.py
export DISS_CAP6=/path/to/dissertation/Cap6            # figures (default ./figures)
python cap6_figs_v2.py
```

`numpy`, `scipy`, `opencv-python` and `matplotlib` are enough. `ultralytics` is
not needed, because the detections are read from `detections.npz`.

Expected `cap6_stats_v2.json` (abridged):

| case | n | median | RMSE | p90 |
|---|---|---|---|---|
| target in view | 103 | 1.43 m | 2.46 m | 3.45 m |
| all frames | 128 | 1.75 m | 6.27 m | 7.75 m |
| projection only (no filter) | 135 | 1.05 m | 1.36 m | 2.15 m |

## What changed from the originals

Only the data and output paths (now in `_paths.py`, set by environment variables
instead of a fixed place in the TU Berlin workspace), the translation of a few
Portuguese comments, and the YOLO imports of the older module, which are now
optional. No computation was changed. Run again on the original data,
`cap6_figs.py` and `cap6_figs_v2.py` give `cap6_stats_corrected.json` and
`cap6_stats_v2.json` with identical values.
