import numpy as np
from yolo_simulator import YOLOSimulator

def main():
    # Example parameters for the YOLOSimulator
    object_radius = 0.5
    object_height = 1.5
    image_width = 640
    image_height = 480
    K = np.array([[600, 0, image_width / 2],
                  [0, 600, image_height / 2],
                  [0, 0, 1]])
    dist_coeffs = np.zeros(5)
    noise_std = 2.0

    # Create YOLOSimulator instance
    yolo_simulator = YOLOSimulator(object_radius, object_height, 
                                   image_width, image_height, 
                                   K, dist_coeffs, noise_std)

    # Example objects and camera parameters (to be defined)
    objects = []  # Populate with objects having get_position_3d method
    R_cam = np.array([[0.0, -1.0, 0.0],
                      [0.0, 0.0, -1.0],
                      [1.0, 0.0, 0.0]])
    t_cam = np.array([0.0, 0.0, 0.0])  # Zero translation vector

    objects.append(np.array([5.0, 0.0, object_height / 2]))

    # Perform detection
    detections = yolo_simulator.detect(objects, R_cam, t_cam)

    # Print detections
    for detection in detections:
        print(detection)

if __name__ == "__main__":
    main()