"""Run a detector over a whole flight exactly as single_target_tracking.py did for
flight 1 (horizontal flip, conf 0.5, NMS IoU 0.25, max_det 50, foot pixel =
bottom-centre, undistorted with the calibrated plumb-bob model) and save the
same npz format (frame_indices, detection_counts, detections, bboxes).

Usage: python detect_flight.py <video> <weights> <out.npz>
"""
import sys
import numpy as np, cv2
from ultralytics import YOLO

video, weights, out = sys.argv[1:4]
K = np.array([[1592.257037, 0, 640.451350], [0, 1513.221924, 434.127426], [0, 0, 1]])
dist = np.array([-0.494101, 0.262606, 0.000923, -0.002056, 0.0])
m = YOLO(weights)
cap = cv2.VideoCapture(video)
fi, cnt, dets, boxes = [], [], [], []
i = 0
while True:
    ok, im = cap.read()
    if not ok:
        break
    im = cv2.flip(im, 1)
    r = m(im, verbose=False, iou=0.25, conf=0.5, max_det=50)[0]
    b = r.boxes.xyxy.cpu().numpy().astype(np.float64)
    c = r.boxes.conf.cpu().numpy()
    b = b[c >= 0.5]
    if len(b):
        feet = np.stack([(b[:, 0] + b[:, 2]) / 2, b[:, 3]], 1)
        feet = cv2.undistortPoints(feet.reshape(-1, 1, 2), K, dist, P=K).reshape(-1, 2)
        dets.extend(feet); boxes.extend(b)
    fi.append(i); cnt.append(len(b)); i += 1
    if i % 500 == 0:
        print(i, flush=True)
np.savez(out, frame_indices=np.array(fi), detection_counts=np.array(cnt),
         detections=np.array(dets, dtype=np.float32).reshape(-1, 2),
         bboxes=np.array(boxes, dtype=np.float32).reshape(-1, 4))
print("frames", i, "detections", int(np.sum(cnt)), "frames with det", int(np.sum(np.array(cnt) > 0)))
