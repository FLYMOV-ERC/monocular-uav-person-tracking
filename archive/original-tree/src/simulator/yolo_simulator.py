import numpy as np
import cv2

class YOLOSimulator:
    def __init__(self, object_radius: float, object_height: float, 
                 image_width: float, image_height: float, 
                 K: np.array, dist_coeffs: np.array, noise_std: float):
        self.object_radius = object_radius
        self.object_height = object_height
        self.image_width = image_width
        self.image_height = image_height
        self.K = K
        self.dist_coeffs = dist_coeffs
        self.noise_std = noise_std

    def detect(self, objects: list, R_opt: np.array, t_opt: np.array):
        num_points = 16
        detections = []
        for object in objects:
            points_3d = []
            for angle in np.linspace(0, 2 * np.pi, num=num_points, endpoint=False):
                x = object[0] + self.object_radius * np.cos(angle)
                y = object[1] + self.object_radius * np.sin(angle)
                z = object[2] - self.object_height / 2.0
                points_3d.append(np.array([x, y, z]))
            for angle in np.linspace(0, 2 * np.pi, num=num_points, endpoint=False):
                x = object[0] + self.object_radius * np.cos(angle)
                y = object[1] + self.object_radius * np.sin(angle)
                z = object[2] + self.object_height / 2.0
                points_3d.append(np.array([x, y, z]))
            # points_2d = []
            # for point in points_3d:
            #     point_cam = R_cam @ point + t_cam
            #     point_img_homog = K @ (point_cam / point_cam[2])
            #     u, v = point_img_homog[0], point_img_homog[1]
            #     points_2d.append(np.array([u, v]))
            src = np.array([points_3d], dtype=np.float32)
            # print(src)
            rvec, _ = cv2.Rodrigues(R_opt)
            dst, _ = cv2.projectPoints(src, rvec, t_opt, self.K, self.dist_coeffs)
            # print(dst)
            dst = dst.reshape(-1, 2)
            # print(dst.reshape(-1, 2).shape)
            x1, y1, x2, y2 = self.image_width, self.image_height, 0, 0
            for point in dst:
                u, v = point
                x1 = min(x1, u)
                y1 = min(y1, v)
                x2 = max(x2, u)
                y2 = max(y2, v)
            x1 = x1 + np.random.normal(0, self.noise_std)
            y1 = y1 + np.random.normal(0, self.noise_std)
            x2 = x2 + np.random.normal(0, self.noise_std)
            y2 = y2 + np.random.normal(0, self.noise_std)
            x1 = np.clip(x1, 0, self.image_width)
            y1 = np.clip(y1, 0, self.image_height)
            x2 = np.clip(x2, 0, self.image_width)
            y2 = np.clip(y2, 0, self.image_height)
            # cx = (x1 + x2) / 2
            # cy = (y1 + y2) / 2
            center_u = (x1 + x2) / 2.0
            center_v = (y1 + y2) / 2.0
            bottom_center_u = (x1 + x2) / 2.0
            bottom_center_v = y2
            detection = {
                'bbox': [x1, y1, x2, y2],
                'center': np.array([center_u, center_v]),
                'confidence': 1.0,
                'bottom_center': np.array([bottom_center_u, bottom_center_v]),
                'valid': True
            }
            detections.append(detection)
        return np.array(detections)