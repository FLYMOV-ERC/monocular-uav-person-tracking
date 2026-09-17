import numpy as np
# from multi_target_tracker_moving import SORTTracker
from object_simulator import ObjectSimulator
from yolo_simulator import YOLOSimulator
from math import sin, cos
import matplotlib.pyplot as plt

# Defining rotation matrices in Aeronautics sequence (Z-Y-X)
def rotation_matrix_x(angle):
    R = np.array([[1, 0, 0],
                  [0, cos(angle), -sin(angle)],   
                  [0, sin(angle), cos(angle)]])
    return R

def rotation_matrix_y(angle):
    R = np.array([[cos(angle), 0, sin(angle)],
                  [0, 1, 0],
                  [-sin(angle), 0, cos(angle)]])
    return R

def rotation_matrix_z(angle):
    R = np.array([[cos(angle), -sin(angle), 0],
                  [sin(angle), cos(angle), 0],
                  [0, 0, 1]])
    return R

def rotation_matrix_zyx(phi, theta, psi):
    Rx = rotation_matrix_x(phi)
    Ry = rotation_matrix_y(theta)
    Rz = rotation_matrix_z(psi)
    R = Rz @ Ry @ Rx
    return R

class Params:
    pass

def get_default_params():
    params = Params()
    params.sigma_acc = 0.1 # Accelerometer noise standard deviation
    params.sigma_cam = 2.0 # Pixel noise standard deviation
    params.object_height = 0.5
    params.fx = 600
    params.fy = 600
    params.cx = 320
    params.cy = 240
    return params

def construct_transform(R, t):
    t = t.reshape(3, 1)
    T = np.vstack([np.hstack([R, t]), np.array([[0, 0, 0, 1]])])
    return T

def get_default_camera_rotation():
    R_cam = np.array([[1.0, 0.0, 0.0],
                      [0.0, 1.0, 0.0],
                      [0.0, 0.0, 1.0]])
    return R_cam

def get_default_camera_translation():
    # t_cam = np.array([-0.1, 0.0, 0.0])  # Camera offset with respect to the camera frame
    t_cam = np.array([0.0, 0.0, 0.0])  # Camera offset with respect to the camera frame
    return t_cam

def get_default_optical_rotation():
    R_opt = np.array([[0.0, -1.0, 0.0],
                      [0.0, 0.0, -1.0],
                      [1.0, 0.0, 0.0]])
    return R_opt

def get_transform_body2optical():
    R_cam2opt = get_default_optical_rotation()
    t_cam2opt = np.zeros(3)
    T_cam2opt = construct_transform(R_cam2opt, t_cam2opt)
    R_body2cam = get_default_camera_rotation()
    t_body2cam = get_default_camera_translation()
    T_body2cam = construct_transform(R_body2cam, t_body2cam)
    return T_cam2opt @ T_body2cam

def get_intrinsic_matrix(transform_params):
    t = transform_params
    K = np.array([[t.fx, 0.0, t.cx],
                  [0.0, t.fy, t.cy],
                  [0.0, 0.0, 1.0]])
    return K

def compute_extrinsics_jacobian(K, R, t, Xw):
    pc = R @ Xw + t
    Xc, Yc, Zc = pc
    fx, fy = K[0,0], K[1,1]

    # 2x3 projection Jacobian wrt (Xc, Yc, Zc)
    J_proj = np.array([
        [fx/Zc, 0.0,   -fx*Xc/(Zc**2)],
        [0.0,   fy/Zc, -fy*Yc/(Zc**2)]
    ])

    # Skew-symmetric of pc
    S = np.array([
        [0.0,  -Zc,   Yc],
        [Zc,    0.0, -Xc],
        [-Yc,   Xc,   0.0]
    ])

    J_rot = - J_proj @ S      # 2x3 wrt delta_theta
    J_trans = J_proj          # 2x3 wrt delta_t
    J = np.hstack([J_rot, J_trans])  # 2x6

    # Also return the projected pixel if useful
    u = fx * Xc / Zc + K[0,2]
    v = fy * Yc / Zc + K[1,2]
    return J, J_proj, np.array([u, v])

class EKFTracker:
    """
    Extended Kalman Filter for tracking a target on the ground plane using camera measurements and information about the camera pose.
    """
    def __init__(self, params: Params):
        """
        Initializes the EKF tracker with the given parameters.
        The state vector is [x, y, vx, vy] where (x, y) is the target position on the ground plane and (vx, vy) its velocity.
        Parameters:
            params: instance of Params class containing the filter parameters
        """
        self.params = params
        self.state = np.zeros(4)
        self.covariance = params.sigma_cam * np.eye(4)
        self.Rcam = params.sigma_cam * np.eye(2)
        self.Qacc = params.sigma_acc * np.eye(2)
        self.K = get_intrinsic_matrix(params)

    def reset(self, y, R, t):
        """
        Resets the target state using a single camera measurement and the known camera pose.
        Parameters:
            y: 2D pixel measurement
            R: 3x3 rotation matrix from world to optical frame
            t: 3x1 translation vector from world to optical frame
        """
        fx, fy = self.K[0,0], self.K[1,1]
        cx, cy = self.K[0,2], self.K[1,2]
        u, v = y[0], y[1]

        # 1. Convert pixel to ray direction in optical frame (normalized coordinates)
        d_opt = np.array([
            (u - cx) / fx,
            (v - cy) / fy,
            1.0
        ])

        # 2. Transform to world frame
        # R, t define world→opt: p_opt = R @ p_world + t
        # Inverse: p_world = R.T @ (p_opt - t)
        R_opt2world = R.T
        C_world = -R_opt2world @ t  # Camera center in world frame
        ray_world = R_opt2world @ d_opt  # Ray direction in world frame

        # 3. Intersect ray with plane Z = Z_obj in world frame (ENU)
        Z_obj_world = self.params.object_height / 2.0  # = ground_z + object_height = -0.56 + 0.85 = 0.29

        # Check for degenerate cases
        if np.abs(ray_world[2]) < 1e-6:
            # Ray nearly parallel to ground plane
            print(f"Warning: Ray nearly parallel to target plane (ray_world[2] = {ray_world[2]:.6f})")
            print(f"  Using fallback initialization at camera XY projection")
            # Fallback: project camera center onto ground plane
            self.state[:2] = C_world[:2]
        else:
            # Compute intersection parameter
            lambda_ = (Z_obj_world - C_world[2]) / ray_world[2]

            # Validate intersection is in front of camera
            if lambda_ <= 0:
                print(f"Warning: Intersection behind camera (lambda = {lambda_:.3f})")
                print(f"  C_world[2] = {C_world[2]:.3f}, Z_obj_world = {Z_obj_world:.3f}, ray_world[2] = {ray_world[2]:.3f}")
                print(f"  Using fallback initialization at camera XY projection")
                # Fallback: project camera center onto ground plane
                self.state[:2] = C_world[:2]
            else:
                # Valid intersection
                Xw = C_world + lambda_ * ray_world
                self.state[:2] = Xw[:2]

                # Optional: validate reasonable distance
                if lambda_ > 100.0:  # More than 100 units along ray
                    print(f"Warning: Very large intersection distance (lambda = {lambda_:.3f})")
            
        # Initialize velocity to zero
        self.state[2:] = 0.0

        # Reset covariance
        self.covariance = self.params.sigma_cam * np.eye(4)

    def predict(self, dt):
        """ 
        Predicts the target state after dt seconds using a constant acceleration model. 
        Parameters:
            dt: time step in seconds
        """

        F = np.array([[1.0, 0.0, dt, 0.0],
                      [0.0, 1.0, 0.0, dt],
                      [0.0, 0.0, 1.0, 0.0],
                      [0.0, 0.0, 0.0, 1.0]])
        G = np.array([[dt * dt / 2.0, 0.0],
                      [0.0, dt * dt / 2.0],
                      [dt, 0.0],
                      [0.0, dt]])
        self.state = F @ self.state
        self.covariance = F @ self.covariance @ F.T + G @ self.Qacc @ G.T

    def update(self, y: np.array, Rot: np.array, t: np.array, Sigma: np.array):
        """ 
        Updates the target estimate using the camera measurement and the known camera pose.

        Parameters:
            y: 2D pixel measurement
            Rot: 3x3 rotation matrix from world to optical frame
            t: 3x1 translation vector from world to optical frame
            Sigma: 6x6 covariance of the camera pose (rotation in angle-axis).
                   The convention used is that the first 3 entries are for rotation and the last 3 for translation.
        """
        Xw = np.array([self.state[0], self.state[1], self.params.object_height / 2.0])
        J_ext, J_proj, y_pred = compute_extrinsics_jacobian(self.K, Rot, t, Xw)
        H = J_proj @ Rot[:, :2] @ np.array([[1.0, 0.0, 0.0, 0.0],
                                            [0.0, 1.0, 0.0, 0.0]])
        error = y - y_pred
        S = H @ self.covariance @ H.T + J_ext @ Sigma @ J_ext.T + self.Rcam
        K_kalman = self.covariance @ H.T @ np.linalg.inv(S)
        self.state = self.state + K_kalman @ error
        I = np.eye(4)
        self.covariance = (I - K_kalman @ H) @ self.covariance

def main():
    image_width = 640.0
    image_height = 480.0
    fx = 600.0
    fy = 600.0
    cx = image_width / 2.0
    cy = image_height / 2.0
    K = np.array([[fx, 0.0, cx],
                   [0.0, fy, cy],
                   [0.0, 0.0, 1.0]])
    dt = 1.0 / 30.0
    object_radius = 0.1
    object_height = 0.5
    noise_std = 10.0

    params = get_default_params()
    params.fx = fx
    params.fy = fy
    params.cx = cx
    params.cy = cy
    params.object_height = object_height
    params.sigma_cam = noise_std

    initial_states = []
    initial_states.append(np.array([5.0, 0.0, 0.1, 0.1]))

    objects = []
    for initial_state in initial_states:
        objects.append(ObjectSimulator(initial_state, object_height, dt))
    
    tracker = EKFTracker(params)
    yolo = YOLOSimulator(object_radius, object_height, 
                          image_width, image_height, 
                          K, np.zeros(5), noise_std)

    plat_state = np.array([0.0, 0.0, 10 * object_height, 0.0, 0.3, 0.0])  # x, y, z, roll, pitch, yaw
    
    T_body2opt = get_transform_body2optical()
    R_plat = rotation_matrix_zyx(plat_state[3], plat_state[4], plat_state[5])
    t_plat = plat_state[0:3]
    T_world2body = construct_transform(R_plat.T, -R_plat.T @ t_plat)
    T_world2opt = T_body2opt @ T_world2body
    R_opt = T_world2opt[0:3, 0:3]
    t_opt = T_world2opt[0:3, 3]
    object_positions = [obj.get_position_3d() for obj in objects]
    detections = yolo.detect(object_positions, R_opt, t_opt)
    print(detections[0]['bbox'], detections[0]['center'])
    uv = K @ T_world2opt[0:3, :] @ np.array([objects[0].state[0], objects[0].state[1], object_height / 2.0, 1.0])
    uv = uv / uv[2]
    # tracker.reset(uv[:2], R_opt, t_opt)
    tracker.reset(detections[0]['center'], R_opt, t_opt)
    print(objects[0].state, tracker.state)

    Sigma = 0.1 * np.eye(6)  # Camera pose covariance
    time = 0.0
    num_iterations = 1000
    plat_hist = np.zeros((num_iterations, 6))
    gt_hist = np.zeros((num_iterations, 4))
    estimate_hist = np.zeros((num_iterations, 4))
    for i in range(num_iterations):
        for object in objects:
            object.update()
        time += dt
        tracker.predict(dt)
        R_plat = rotation_matrix_zyx(plat_state[3], plat_state[4], plat_state[5])
        t_plat = plat_state[0:3]
        T_world2body = construct_transform(R_plat.T, -R_plat.T @ t_plat)
        T_world2opt = T_body2opt @ T_world2body
        R_opt = T_world2opt[0:3, 0:3]
        t_opt = T_world2opt[0:3, 3]
        object_positions = [obj.get_position_3d() for obj in objects]
        detections = yolo.detect(object_positions, R_opt, t_opt)
        tracker.update(detections[0]['center'], R_opt, t_opt, Sigma)
        # print(detections[0]['bbox'], detections[0]['center'])
        plat_hist[i, :] = plat_state
        gt_hist[i, :] = objects[0].state
        estimate_hist[i, :] = tracker.state 

    plt.figure()
    plt.plot(gt_hist[:,0], gt_hist[:,1], label='Ground Truth')
    plt.plot(estimate_hist[:,0], estimate_hist[:,1], label='Estimated Position')
    plt.figure()
    plt.plot(estimate_hist[:,2], label='Estimated X Velocity')
    plt.figure()
    plt.plot(estimate_hist[:,3], label='Estimated Y Velocity')
    plt.figure()
    plt.plot(plat_hist[:,0], plat_hist[:,1], label='Platform Position')
    plt.show()
        
if __name__ == "__main__":
    main()