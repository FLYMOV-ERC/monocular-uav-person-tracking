# Original tracker working tree, verbatim

Every source file of the tracker as it stood in the UBASWARM workspace
(`ubaswarm_ws/src/tracker`) on the machine where Chapter 6 was finished
(September 2026), copied with no edits — the code this repository was curated from.

```
src/tracker/     52 scripts + the working notebook
src/simulator/   the simulators before they became sim/
*.md, requirements.txt
deleted-from-working-tree/
                 33 files still committed in the workspace's git history but
                 already removed from its working tree during the reorganisation
                 (the first pipeline, the ROS helpers, the early detection /
                 extraction / visualization modules)
```

Besides what the curated library already covers, it holds two bodies of work that
exist only here:

- **Manual ground truth and evaluation** (May 2026) — `annotate_markers.py`,
  `build_annotation_web*.py`, `build_target_annotator.py`, `find_leon_frames_synced.py`,
  `evaluate_e1.py`, `evaluate_e1b.py`, `evaluate_target_gt.py`, `evaluate_target_full.py`.
  These produced the 135-frame floorplan ground truth of Section 6.3.
- **GPS / PX4-ULG multi-view validation** (January 2026) — `gps_projector.py`,
  `gps_processor.py`, `ulg_parser.py`, `time_synchronizer.py`, `tracking_validator.py`,
  `multi_target_tracking_ulg.py`, `run_validation.py`, `create_gps_video_*.py`,
  `export_ulg_to_*.py` and their helpers, described in `GPS_PROJECTION_README.md`
  and `ULG_TRACKING_README.md`. This experiment is not reported in the dissertation.

For provenance, not to be run as is: paths are relative to the workspace layout,
and nothing here ships the data it reads. The flight recordings, video, the
annotation files and the detector weights stay out, as described in
`data/README.md`. The notebook's embedded figures are simulation plots only.

`../june-2026-export/` keeps the README and .gitignore of the first standalone
export of this code (June 2026), whose other files are all identical to files
already in this repository.
