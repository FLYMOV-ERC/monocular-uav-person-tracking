"""Where the Chapter-6 revision scripts find the flight data and put their outputs.

The flight data is TU Berlin's and is not in this repository (see ../../data/README.md).
Point ``CAP6_DATA_ROOT`` at a tracker working tree that has it:

    <CAP6_DATA_ROOT>/data/Sportcomplex_hallcd_71125/flying_1/rosbag_corrected/   LiDAR-inertial poses
    <CAP6_DATA_ROOT>/data/Sportcomplex_hallcd_71125/flying_1/recording/metadata.jsonl
    <CAP6_DATA_ROOT>/output/flying_1/detections.npz                           stored YOLO detections
    <CAP6_DATA_ROOT>/output/e1b/target_traj_flying_1_200frames.json           manual floorplan GT

``CAP6_OUT_DIR`` receives the statistics JSON (default ``<CAP6_DATA_ROOT>/output/e1b``) and
``DISS_CAP6`` the figures (default ``./figures``).
"""
import os

ROOT = os.path.abspath(os.environ.get("CAP6_DATA_ROOT", "."))
BP = os.path.join(ROOT, "data/Sportcomplex_hallcd_71125/flying_1")
GT = os.path.join(ROOT, "output/e1b/target_traj_flying_1_200frames.json")
DETECTIONS = os.path.join(ROOT, "output/flying_1/detections.npz")
OUT = os.path.abspath(os.environ.get("CAP6_OUT_DIR", os.path.join(ROOT, "output", "e1b")))
DISS = os.path.abspath(os.environ.get("DISS_CAP6", "figures"))
