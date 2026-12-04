# Scripts behind the results of the TAES paper

These scripts produce the flight results of the paper: the calibration of the
pose variance, the accuracy and consistency tables, the second flight, and
Figures 3 to 5.

Like the scripts in [`../cap6-board-revision`](../cap6-board-revision), they need
the TU Berlin flight recordings, the stored detections and the manual ground
truth, which are not in this repository (see [`data/README.md`](../../data/README.md)).
They also import the tracker and the evaluation code of `../cap6-board-revision`,
so pass that folder as the first argument.

## The filter

The tracker is the EKF with the extrinsic term, `Sigma = s * I6`, plus two rules:

- a chi-square gate: a detection with NIS above 9.21 (99% for 2 DoF) does not
  update the filter;
- re-initialization: the filter is re-initialized from the current detection
  when no detection was received for 0.5 s, or when every detection of the last
  0.5 s was rejected by the gate.

The same rules are in the library as `uavtrack.ekf.EKFTracker.step` and in
`scripts/track_single_target.py` (`--gate`, `--reinit-gap`).

## Files

| file | what it does |
|---|---|
| `detect_flight.py` | runs a YOLO model over a flight video and saves the detections (`.npz`) in the format the other scripts read |
| `calibration.py` | the tracker with gate and re-initialization; sweeps the pose variance (and, as a baseline, `R_cam` without the extrinsic term) and picks the value whose in-view mean NIS is closest to 2, on the whole flight and on each half |
| `final_runs.py` | flight 1 with the configurations compared in the paper; writes `final_flight1.json` |
| `flight2.py` | flight 2 as an independent consistency test, with the flight-1 variance; also estimates the correction applied to the onboard poses |
| `fig_nis.py` | Figure 5, mean NIS against the pose variance on both flights |
| `fig_paper.py`, `paper_figs.py` | Figures 3 and 4 (trajectory, then error over time, its distribution and the error of the manual-annotation baseline against range) |
| `tau_gap.py` | the proposed filter on flight 1 with other values of the re-initialization time (0.25, 1 and 2 s) |

## Running

`numpy`, `scipy`, `opencv-python` and `matplotlib` are enough, except for
`detect_flight.py`, which needs `ultralytics`.

```bash
cd experiments/taes-paper
CODE=../cap6-board-revision
DATA=/path/to/tracker/working/tree      # holds data/ and output/, see ../cap6-board-revision/_paths.py
DET1=$DATA/output/reanalysis/f1_sep19.npz
DET2=$DATA/output/reanalysis/f2_sep19.npz

python calibration.py $CODE $DATA out/calibration $DET1
python final_runs.py  $CODE $DATA out/final $DET1 out/figs
python flight2.py     $CODE $DATA out/flight2 $DET1 $DET2
python fig_nis.py     out/flight2/flight2_results.json out/figs/nis_consistency.pdf
python fig_paper.py   $CODE $DATA out/figpaper $DET1 out/figs
python tau_gap.py     $CODE $DATA out/tau_gap $DET1
```

The detections come from a YOLO11s model trained on VisDrone, SARD and HERIDAL.
For the comparison with a YOLO11l model trained on VisDrone only, run
`final_runs.py` again with the detections of that model.

## Expected results

Flight 1, `final_runs.py`, ground-plane error in metres with the target in view
(127 frames) and mean NIS:

| configuration | median | RMSE | mean NIS |
|---|---|---|---|
| proposed, `Sigma = 1.5e-5 I6`, gate and re-initialization | 1.27 | 2.21 | 2.01 |
| no extrinsic term, no gate | 1.34 | 5.47 | 77.8 |
| no extrinsic term, gate and re-initialization | 1.31 | 2.24 | 20.0 |
| no extrinsic term, `R_cam = 45 px² I2`, gate and re-initialization | 1.26 | 2.20 | 1.75 |
| conservative, `Sigma = 0.1 I6`, no gate | 1.26 | 2.51 | 0.00 |

Over all 133 frames with an estimate, the proposed filter has a median of 1.27 m
and an RMSE of 2.29 m. Projecting the 135 hand-annotated foot pixels without any
filter (`../cap6-board-revision/verify_projection.py`) gives a median of 1.05 m.

Flight 2, `flight2.py`, with the same variance: mean NIS 1.74, and 96% of the
samples below 5.99.

Re-initialization time, `tau_gap.py`, flight 1 with the target in view:

| tau_gap | median | RMSE | mean NIS |
|---|---|---|---|
| 0.25 s | 1.27 | 1.98 | 1.62 |
| 0.5 s (paper) | 1.27 | 2.21 | 2.01 |
| 1 s | 1.39 | 4.73 | 51.9 |
| 2 s | 1.48 | 8.31 | 100 |

With 1 s and more the prediction drifts after some yaw turns, the true
detections are rejected by the gate, and the track takes longer to recover.

These values were checked by running the scripts from this folder on the
original data.
