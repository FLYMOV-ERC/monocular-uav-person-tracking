#!/usr/bin/env python3
"""
Sistema de Multi-Target Tracking com SORT + EKF para DRONE EM MOVIMENTO

Adaptado de multi_target_tracker.py para suportar câmera em movimento usando
telemetria do drone (posição ENU + quaternion orientation).

Integra:
- Lógica de test.py: calibração, detecção, estimação 3D
- Lógica de tracker.ipynb: EKF com coordenadas mundiais
- Algoritmo SORT: associação Hungarian + IoU
- NOVO: Telemetria do drone para pose dinâmica da câmera

Requisitos:
    pip install ultralytics opencv-python numpy scipy
"""

import cv2
import numpy as np
from ultralytics import YOLO
from scipy.optimize import linear_sum_assignment
import time
from pathlib import Path

# MODIFIED FOR MOVING CAMERA: Import telemetry provider
from telemetry_provider import TelemetryPoseProvider
from coordinate_transforms import Extrinsics


# ============================================================================
# CAMERA INTRINSICS (FIXED, SEPARATED FROM EXTRINSICS)
# ============================================================================

class CameraIntrinsics:
    """Encapsula parâmetros intrínsecos da câmera (fixos)"""

    def __init__(self):
        # Matriz intrínseca fornecida
        self.K = np.array([
            [1592.257037, 0, 640.451350],
            [0, 1513.221924, 434.127426],
            [0, 0, 1]
        ], dtype=np.float64)

        # Coeficientes de distorção [k1, k2, p1, p2, k3]
        self.dist_coeffs = np.array([
            -0.494101, 0.262606, 0.000923, -0.002056, 0.000000
        ], dtype=np.float64)

        # Pré-computar inversa
        self.K_inv = np.linalg.inv(self.K)


# ============================================================================
# 3D ESTIMATION WITH DYNAMIC EXTRINSICS
# ============================================================================

class Position3DEstimator:
    """Estima posição 3D a partir de coordenadas 2D usando restrição de plano"""

    def __init__(self, intrinsics, ground_z=0.0, person_height=1.70):
        """
        Args:
            intrinsics: Objeto CameraIntrinsics
            ground_z: Altura do plano do chão em coordenadas mundiais (metros)
            person_height: Altura típica de pessoa para validação (metros)
        """
        self.intrinsics = intrinsics
        self.ground_z = ground_z
        self.person_height = person_height

    def pixel_to_world_ground_plane(self, u, v, R, t, camera_center,
                                     apply_undistortion=True):
        """
        Converte coordenadas de pixel para posição 3D mundial no plano do chão
        
        # MODIFIED FOR MOVING CAMERA: Aceita R, t, camera_center como parâmetros

        Args:
            u, v: Coordenadas do pixel (bottom-center da bounding box)
            R: Matriz de rotação world-to-camera 3x3
            t: Vetor de translação 3x1 ou (3,)
            camera_center: Posição da câmera no mundo 3x1 ou (3,)
            apply_undistortion: Se True, aplica correção de distorção

        Returns:
            np.array([X, Y, Z]): Posição 3D em metros, ou None se falhar
        """
        try:
            # Garantir shapes corretos
            if t.ndim == 1:
                t = t.reshape(3, 1)
            if camera_center.ndim == 1:
                camera_center = camera_center.reshape(3, 1)

            # Passo 1: Undistortion do ponto se necessário
            if apply_undistortion:
                distorted_pt = np.array([[u, v]], dtype=np.float32).reshape(-1, 1, 2)
                undistorted_pt = cv2.undistortPoints(
                    distorted_pt,
                    self.intrinsics.K,
                    self.intrinsics.dist_coeffs,
                    None,
                    self.intrinsics.K
                )[0][0]
                u, v = undistorted_pt

            # Passo 2: Criar coordenada homogênea do pixel
            p_homo = np.array([u, v, 1.0], dtype=np.float64).reshape(3, 1)

            # Passo 3: Normalizar usando matriz intrínseca inversa
            p_normalized = self.intrinsics.K_inv @ p_homo

            # Passo 4: Transformar para direção do raio em coordenadas mundiais
            R_inv = R.T
            ray_direction_world = R_inv @ p_normalized
            ray_direction_world = ray_direction_world / np.linalg.norm(ray_direction_world)

            # Passo 5: Intersecção raio-plano
            # Raio: P(t) = C + t * d
            # Plano: Y = ground_z (Y é vertical, +Y é para baixo)
            # Resolver: C_y + t * d_y = ground_z

            camera_y = camera_center[1, 0]
            ray_y = ray_direction_world[1, 0]

            # Verificar se raio é paralelo ao plano
            if abs(ray_y) < 1e-10:
                return None

            # Calcular parâmetro t da intersecção
            t_intersect = (self.ground_z - camera_y) / ray_y

            # Verificar se intersecção está atrás da câmera
            if t_intersect < 0:
                return None

            # Passo 6: Calcular ponto 3D da intersecção
            point_3d_world = camera_center + t_intersect * ray_direction_world

            return point_3d_world.flatten()

        except Exception as e:
            return None

    def validate_position(self, position_3d, camera_center, max_distance=50.0):
        """
        Valida se posição 3D é razoável
        
        # MODIFIED FOR MOVING CAMERA: Aceita camera_center como parâmetro

        Args:
            position_3d: Array [X, Y, Z]
            camera_center: Posição da câmera [X, Y, Z]
            max_distance: Distância máxima razoável da câmera (metros)

        Returns:
            bool: True se posição é válida
        """
        if position_3d is None or not np.all(np.isfinite(position_3d)):
            return False

        # Garantir shape correto
        if camera_center.ndim == 2:
            camera_center = camera_center.flatten()

        # Verificar distância da câmera
        distance = np.linalg.norm(position_3d - camera_center)

        if distance > max_distance:
            return False

        # Verificar se está no plano correto (tolerância de 20cm)
        # Y é a coordenada vertical neste sistema
        if abs(position_3d[1] - self.ground_z) > 0.2:
            return False

        return True

    def reproject_to_image(self, point_3d, R, t):
        """
        Reprojeta ponto 3D de volta para coordenadas de imagem
        
        # MODIFIED FOR MOVING CAMERA: Aceita R, t como parâmetros

        Args:
            point_3d: Array [X, Y, Z] em coordenadas mundiais
            R: Matriz de rotação 3x3
            t: Vetor translação 3x1 ou (3,)

        Returns:
            (u, v): Coordenadas de pixel
        """
        # Garantir shape correto
        if t.ndim == 1:
            t = t.reshape(3, 1)

        # Usar cv2.projectPoints para reprojeção com distorção
        rvec, _ = cv2.Rodrigues(R)
        image_points, _ = cv2.projectPoints(
            point_3d.reshape(1, 3),
            rvec,
            t,
            self.intrinsics.K,
            self.intrinsics.dist_coeffs
        )
        return image_points[0][0]


class PersonDetector3D:
    """Detector de pessoas com estimação de posição 3D"""

    def __init__(self, yolo_model_path, intrinsics, ground_z=0.0):
        """
        Args:
            yolo_model_path: Caminho para modelo YOLO (.pt)
            intrinsics: Objeto CameraIntrinsics  # MODIFIED: renamed from calibration
            ground_z: Altura do plano do chão (metros)
        """
        print(f"[INFO] Carregando modelo YOLO de {yolo_model_path}...")
        self.model = YOLO(yolo_model_path)

        self.estimator = Position3DEstimator(intrinsics, ground_z)
        self.person_class_id = 0  # Classe 'person' no COCO

    def detect_and_estimate_3d(self, frame, R, t, camera_center, conf_threshold=0.5):
        """
        Detecta pessoas e estima suas posições 3D
        
        # MODIFIED FOR MOVING CAMERA: Aceita R, t, camera_center como parâmetros

        Args:
            frame: Frame de vídeo (numpy array BGR)
            R: Matriz de rotação 3x3 da câmera
            t: Vetor translação 3x1
            camera_center: Posição da câmera 3x1
            conf_threshold: Limiar de confiança para detecções

        Returns:
            List[dict]: Lista de detecções com:
                - 'bbox': [x1, y1, x2, y2]
                - 'confidence': float
                - 'bottom_center': (u, v) coordenadas do pixel
                - 'position_3d': [X, Y, Z] ou None
                - 'distance': distância da câmera em metros
                - 'valid': flag de validação
        """
        detections = []

        # Detectar apenas pessoas com confiança mínima
        results = self.model(
            frame,
            classes=[self.person_class_id],
            conf=conf_threshold,
            verbose=False,
            stream=True
        )

        for result in results:
            for box in result.boxes:
                # Extrair coordenadas da bounding box
                x1, y1, x2, y2 = box.xyxy[0].cpu().numpy().astype(int)
                confidence = box.conf[0].item()

                # Calcular ponto inferior-central (contato com o chão)
                bottom_center_u = (x1 + x2) / 2.0
                bottom_center_v = float(y2)

                # Estimar posição 3D no plano do chão
                position_3d = self.estimator.pixel_to_world_ground_plane(
                    bottom_center_u,
                    bottom_center_v,
                    R, t, camera_center,  # MODIFIED: pass dynamic extrinsics
                    apply_undistortion=True
                )

                # Validar posição
                valid_detection = False
                if position_3d is not None:
                    if not self.estimator.validate_position(position_3d, camera_center):
                        position_3d = None
                    else:
                        valid_detection = True

                # Calcular distância da câmera
                distance = None
                if position_3d is not None:
                    camera_pos = camera_center.flatten() if camera_center.ndim == 2 else camera_center
                    distance = np.linalg.norm(position_3d - camera_pos)

                detection = {
                    'bbox': [x1, y1, x2, y2],
                    'confidence': confidence,
                    'bottom_center': (bottom_center_u, bottom_center_v),
                    'position_3d': position_3d,
                    'distance': distance,
                    'valid': valid_detection
                }

                detections.append(detection)

        return detections


# ============================================================================
# EKF TRACKER (MANTIDO IGUAL - JÁ USA COORDENADAS MUNDIAIS)
# ============================================================================

class Params:
    """Parâmetros do Extended Kalman Filter"""
    pass


def compute_extrinsics_jacobian(K, R, t, Xw):
    """
    Calcula jacobiano da projeção em relação aos parâmetros extrínsecos
    (MANTIDO IGUAL - não precisa modificação)
    """
    if t.ndim == 1:
        t = t.reshape(3, 1)

    pc = R @ Xw.reshape(3, 1) + t
    Xc, Yc, Zc = pc[0, 0], pc[1, 0], pc[2, 0]

    fx, fy = K[0, 0], K[1, 1]
    cx, cy = K[0, 2], K[1, 2]

    J_proj = np.array([
        [fx / Zc, 0.0, -fx * Xc / (Zc ** 2)],
        [0.0, fy / Zc, -fy * Yc / (Zc ** 2)]
    ])

    S = np.array([
        [0.0, -Zc, Yc],
        [Zc, 0.0, -Xc],
        [-Yc, Xc, 0.0]
    ])

    J_rot = -J_proj @ S
    J_trans = J_proj
    J_ext = np.hstack([J_rot, J_trans])

    u = fx * Xc / Zc + cx
    v = fy * Yc / Zc + cy
    y_pred = np.array([u, v])

    return J_ext, J_proj, y_pred


class EKFTracker:
    """
    Extended Kalman Filter para tracking em coordenadas mundiais
    (MANTIDO IGUAL - já funciona com coordenadas mundiais fixas)
    """

    def __init__(self, params: Params):
        self.params = params
        self.state = np.zeros(4)
        self.covariance = params.sigma_cam * np.eye(4)
        self.Rcam = params.sigma_cam ** 2 * np.eye(2)
        self.Qacc = params.sigma_acc ** 2 * np.eye(2)
        self.K = np.array([
            [params.fx, 0.0, params.cx],
            [0.0, params.fy, params.cy],
            [0.0, 0.0, 1.0]
        ])

    def reset(self, y, R, t, position_3d=None):
        if position_3d is not None:
            self.state[0] = position_3d[0]  # X
            self.state[1] = position_3d[2]  # Z
            self.state[2:] = 0.0
        else:
            if t.ndim == 2:
                t = t.flatten()
            Z = self.params.object_height
            fx, fy = self.K[0, 0], self.K[1, 1]
            cx, cy = self.K[0, 2], self.K[1, 2]
            Xc = (y[0] - cx) * Z / fx
            Yc = (y[1] - cy) * Z / fy
            Xw = R.T @ (np.array([Xc, Yc, Z]) - t)
            self.state[0] = Xw[0]
            self.state[1] = Xw[2]
            self.state[2:] = 0.0

        self.covariance = self.params.sigma_cam * np.eye(4)

    def predict(self, dt):
        F = np.array([
            [1.0, 0.0, dt, 0.0],
            [0.0, 1.0, 0.0, dt],
            [0.0, 0.0, 1.0, 0.0],
            [0.0, 0.0, 0.0, 1.0]
        ])

        G = np.array([
            [dt * dt / 2.0, 0.0],
            [0.0, dt * dt / 2.0],
            [dt, 0.0],
            [0.0, dt]
        ])

        self.state = F @ self.state
        self.covariance = F @ self.covariance @ F.T + G @ self.Qacc @ G.T

    def update(self, y, Rot, t, Sigma):
        if t.ndim == 2:
            t = t.flatten()

        Xw = np.array([self.state[0], 0.0, self.state[1]])
        J_ext, J_proj, y_pred = compute_extrinsics_jacobian(self.K, Rot, t, Xw)

        H = J_proj @ Rot[:, :2] @ np.array([
            [1.0, 0.0, 0.0, 0.0],
            [0.0, 1.0, 0.0, 0.0]
        ])

        error = y - y_pred
        S = H @ self.covariance @ H.T + J_ext @ Sigma @ J_ext.T + self.Rcam
        K_kalman = self.covariance @ H.T @ np.linalg.inv(S)
        self.state = self.state + K_kalman @ error

        I = np.eye(4)
        self.covariance = (I - K_kalman @ H) @ self.covariance


# ============================================================================
# TRACK CLASS WITH DYNAMIC EXTRINSICS
# ============================================================================

class Track:
    """Encapsula um objeto rastreado individual com seu EKF"""

    def __init__(self, track_id, detection, intrinsics, params, R, t):
        """
        # MODIFIED: intrinsics instead of calibration
        """
        self.track_id = track_id
        self.ekf = EKFTracker(params)
        self.intrinsics = intrinsics  # MODIFIED
        self.params = params

        u, v = detection['bottom_center']
        self.ekf.reset(np.array([u, v]), R, t, position_3d=detection['position_3d'])

        self.state = 'tentative'
        self.hits = 1
        self.consecutive_hits = 1
        self.time_since_update = 0
        self.age = 1

        self.bbox_history = [detection['bbox']]
        self.position_3d_history = [detection['position_3d']]

        self.last_detection = detection
        self.predicted_bbox = detection['bbox']
        
        # MODIFIED: Store last known extrinsics for bbox prediction
        self.last_R = R
        self.last_t = t

    def predict(self, dt):
        self.ekf.predict(dt)
        self.age += 1
        self.time_since_update += 1
        # Bbox prediction needs last known extrinsics
        self.predicted_bbox = self._state_to_bbox()

    def update(self, detection, R, t, Sigma):
        u, v = detection['bottom_center']
        self.ekf.update(np.array([u, v]), R, t, Sigma)

        self.hits += 1
        self.consecutive_hits += 1
        self.time_since_update = 0
        self.last_detection = detection
        self.predicted_bbox = detection['bbox']
        
        # MODIFIED: Update last known extrinsics
        self.last_R = R
        self.last_t = t

        if self.state == 'tentative' and self.consecutive_hits >= 3:
            self.state = 'confirmed'

        self.bbox_history.append(detection['bbox'])
        self.position_3d_history.append(detection['position_3d'])

    def mark_missed(self, max_age):
        self.time_since_update += 1
        self.consecutive_hits = 0

        if self.time_since_update > max_age:
            self.state = 'deleted'

    def get_state(self):
        return self.ekf.state.copy()

    def get_position_3d(self):
        state = self.ekf.state
        return np.array([state[0], 0.0, state[1]])

    def _state_to_bbox(self):
        """
        # MODIFIED: Uses last known extrinsics for reprojection
        """
        try:
            pos_3d = self.get_position_3d()

            estimator = Position3DEstimator(self.intrinsics, 0.0)
            u, v = estimator.reproject_to_image(pos_3d, self.last_R, self.last_t)

            if self.last_detection is not None:
                last_bbox = self.last_detection['bbox']
                width = last_bbox[2] - last_bbox[0]
                height = last_bbox[3] - last_bbox[1]

                x1 = u - width / 2
                y1 = v - height
                x2 = u + width / 2
                y2 = v

                return [int(x1), int(y1), int(x2), int(y2)]
        except:
            pass

        return self.predicted_bbox


# ============================================================================
# SORT TRACKER (MINOR MODIFICATIONS)
# ============================================================================

class SORTTracker:
    """Gerenciador de múltiplos tracks usando algoritmo SORT"""

    def __init__(self, intrinsics, params, max_age=5, min_hits=3, iou_threshold=0.3):
        """
        # MODIFIED: intrinsics instead of calibration
        """
        self.intrinsics = intrinsics
        self.params = params
        self.max_age = max_age
        self.min_hits = min_hits
        self.iou_threshold = iou_threshold

        self.tracks = []
        self.next_id = 1
        self.frame_count = 0

        # MODIFIED: Larger uncertainty for moving camera
        self.Sigma_extrinsics = 0.5 * np.eye(6)  # Increased from 0.1

    def update(self, detections, dt, R, t):
        self.frame_count += 1

        for track in self.tracks:
            track.predict(dt)

        matched, unmatched_dets, unmatched_trks = self._associate_detections(
            detections, self.tracks
        )

        for det_idx, trk_idx in matched:
            self.tracks[trk_idx].update(detections[det_idx], R, t,
                                       self.Sigma_extrinsics)

        for trk_idx in unmatched_trks:
            self.tracks[trk_idx].mark_missed(self.max_age)

        for det_idx in unmatched_dets:
            if detections[det_idx]['valid']:
                new_track = Track(
                    track_id=self.next_id,
                    detection=detections[det_idx],
                    intrinsics=self.intrinsics,  # MODIFIED
                    params=self.params,
                    R=R,
                    t=t
                )
                self.tracks.append(new_track)
                self.next_id += 1

        self.tracks = [t for t in self.tracks if t.state != 'deleted']
        tracks_output = [t for t in self.tracks if t.state == 'confirmed']

        return tracks_output

    def _associate_detections(self, detections, tracks):
        if len(tracks) == 0:
            return [], list(range(len(detections))), []

        if len(detections) == 0:
            return [], [], list(range(len(tracks)))

        iou_matrix = np.zeros((len(detections), len(tracks)))

        for d, det in enumerate(detections):
            for t, trk in enumerate(tracks):
                iou_matrix[d, t] = self._compute_iou(
                    det['bbox'],
                    trk.predicted_bbox
                )

        cost_matrix = 1 - iou_matrix
        det_indices, trk_indices = linear_sum_assignment(cost_matrix)

        matched = []
        unmatched_dets = list(range(len(detections)))
        unmatched_trks = list(range(len(tracks)))

        for d, t in zip(det_indices, trk_indices):
            if iou_matrix[d, t] >= self.iou_threshold:
                matched.append((d, t))
                if d in unmatched_dets:
                    unmatched_dets.remove(d)
                if t in unmatched_trks:
                    unmatched_trks.remove(t)

        return matched, unmatched_dets, unmatched_trks

    @staticmethod
    def _compute_iou(bbox1, bbox2):
        x1_1, y1_1, x2_1, y2_1 = bbox1
        x1_2, y1_2, x2_2, y2_2 = bbox2

        x1_i = max(x1_1, x1_2)
        y1_i = max(y1_1, y1_2)
        x2_i = min(x2_1, x2_2)
        y2_i = min(y2_1, y2_2)

        if x2_i < x1_i or y2_i < y1_i:
            return 0.0

        intersection = (x2_i - x1_i) * (y2_i - y1_i)
        area1 = (x2_1 - x1_1) * (y2_1 - y1_1)
        area2 = (x2_2 - x1_2) * (y2_2 - y1_2)
        union = area1 + area2 - intersection

        if union <= 0:
            return 0.0

        return intersection / union


# ============================================================================
# MULTI-TARGET SYSTEM WITH TELEMETRY
# ============================================================================

class MultiTargetSystem:
    """Orquestrador principal: detector + tracker + visualização + telemetria"""

    def __init__(self, yolo_model_path, telemetry_path,
                 camera_pitch_deg=10.0, tracking_params=None):
        """
        # MODIFIED FOR MOVING CAMERA: Uses TelemetryPoseProvider instead of fixed calibration

        Args:
            yolo_model_path: Caminho do modelo YOLO
            telemetry_path: Caminho do telemetry_sync.json
            camera_pitch_deg: Ângulo de pitch da câmera montada no drone
            tracking_params: Dict com parâmetros do tracker
        """
        # MODIFIED: Camera intrinsics (fixed) + telemetry provider (dynamic poses)
        self.intrinsics = CameraIntrinsics()
        self.telemetry_provider = TelemetryPoseProvider(
            telemetry_path,
            camera_pitch_deg=camera_pitch_deg
        )

        # Detector de pessoas com estimação 3D
        self.detector = PersonDetector3D(
            yolo_model_path,
            self.intrinsics,  # MODIFIED
            ground_z=0.0
        )

        # Parâmetros do EKF
        if tracking_params is None:
            tracking_params = {}

        self.ekf_params = self._create_ekf_params(tracking_params)

        # Tracker SORT
        self.tracker = SORTTracker(
            intrinsics=self.intrinsics,  # MODIFIED
            params=self.ekf_params,
            max_age=tracking_params.get('max_age', 5),
            min_hits=tracking_params.get('min_hits', 3),
            iou_threshold=tracking_params.get('iou_threshold', 0.3)
        )

        # Variáveis de estado
        self.last_timestamp = None
        self.fps = 30.0
        
        # MODIFIED: Store current frame extrinsics for visualization
        self.current_extrinsics = None

    def process_frame(self, frame, frame_idx, timestamp=None):
        """
        Processa um frame: detecta + atualiza tracks
        
        # MODIFIED FOR MOVING CAMERA: Uses frame_idx to get dynamic extrinsics

        Args:
            frame: Frame BGR do vídeo
            frame_idx: Índice do frame (para buscar telemetria)
            timestamp: Timestamp opcional (segundos)

        Returns:
            tracks: Lista de tracks confirmados
            detections: Lista de todas as detecções
        """
        # Calcular dt
        if timestamp is None:
            dt = 1.0 / self.fps
        else:
            if self.last_timestamp is not None:
                dt = timestamp - self.last_timestamp
            else:
                dt = 1.0 / self.fps
            self.last_timestamp = timestamp

        # MODIFIED: Obter pose dinâmica da câmera a partir da telemetria
        try:
            extrinsics = self.telemetry_provider.get_extrinsics(frame_idx)
            R = extrinsics.R_wc
            t = extrinsics.t_wc
            camera_center = extrinsics.camera_center
            self.current_extrinsics = extrinsics
        except KeyError:
            print(f"[WARNING] No telemetry for frame {frame_idx}, skipping")
            return [], []

        # PASSO 1: Detectar pessoas com extrinsics dinâmicos
        detections = self.detector.detect_and_estimate_3d(
            frame,
            R, t, camera_center,  # MODIFIED: pass dynamic extrinsics
            conf_threshold=0.5
        )

        # PASSO 2: Atualizar tracker com extrinsics dinâmicos
        tracks = self.tracker.update(detections, dt, R, t)

        return tracks, detections

    def annotate_frame(self, frame, tracks, detections, frame_idx,
                       show_all_detections=True):
        """
        Anota frame com tracks e detecções
        (MESMA LÓGICA, mas usa extrinsics dinâmicos para reprojeção)
        """
        annotated = frame.copy()

        # Desenhar todas as detecções (opacidade reduzida)
        if show_all_detections:
            for det in detections:
                if not det['valid']:
                    continue

                x1, y1, x2, y2 = det['bbox']
                cv2.rectangle(annotated, (x1, y1), (x2, y2),
                            (128, 128, 128), 1)

        # Desenhar tracks confirmados (destaque)
        for track in tracks:
            # Validate bbox before drawing
            bbox = track.predicted_bbox
            if not all(np.isfinite(v) for v in bbox):
                continue  # Skip invalid bbox

            x1, y1, x2, y2 = [int(v) for v in bbox]

            # Additional sanity check for reasonable values
            if not (-10000 < x1 < 10000 and -10000 < y1 < 10000 and
                    -10000 < x2 < 10000 and -10000 < y2 < 10000):
                continue

            color = self._get_track_color(track.track_id)

            try:
                cv2.rectangle(annotated, (x1, y1), (x2, y2), color, 3)

                label = f"ID:{track.track_id}"
                cv2.putText(annotated, label, (x1, max(y1 - 60, 20)),
                           cv2.FONT_HERSHEY_SIMPLEX, 0.8, color, 2)

                pos_3d = track.get_position_3d()
                coord_text = f"X:{pos_3d[0]:.2f} Y:{pos_3d[1]:.2f} Z:{pos_3d[2]:.2f}m"
                cv2.putText(annotated, coord_text, (x1, max(y1 - 40, 40)),
                           cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2)

                state = track.get_state()
                speed = np.linalg.norm(state[2:4])
                speed_text = f"Vel:{speed:.2f}m/s"
                cv2.putText(annotated, speed_text, (x1, max(y1 - 20, 60)),
                           cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2)
            except Exception as e:
                # Skip drawing this track if any error occurs
                pass

            # MODIFIED: Pass frame_idx for dynamic extrinsics in trajectory
            self._draw_trajectory(annotated, track, color, frame_idx)

        # Info do frame
        info_text = f"Tracks: {len(tracks)} | Detections: {len(detections)}"
        cv2.putText(annotated, info_text, (10, 30),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
        
        # MODIFIED: Show camera altitude
        if self.current_extrinsics is not None:
            altitude = -self.current_extrinsics.camera_center[1, 0]
            alt_text = f"Altitude: {altitude:.2f}m"
            cv2.putText(annotated, alt_text, (10, 60),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)

        return annotated

    def _draw_trajectory(self, frame, track, color, frame_idx, max_points=20):
        """
        # MODIFIED: Uses current extrinsics for reprojection
        """
        if len(track.position_3d_history) < 2:
            return

        trajectory_3d = track.position_3d_history[-max_points:]

        # Use current extrinsics for reprojection
        if self.current_extrinsics is None:
            return

        estimator = Position3DEstimator(self.intrinsics, 0.0)
        points_2d = []

        for pos_3d in trajectory_3d:
            if pos_3d is not None:
                try:
                    u, v = estimator.reproject_to_image(
                        pos_3d,
                        self.current_extrinsics.R_wc,
                        self.current_extrinsics.t_wc
                    )
                    # Validate coordinates before adding
                    if np.isfinite(u) and np.isfinite(v):
                        # Also check if within reasonable bounds
                        if -10000 < u < 10000 and -10000 < v < 10000:
                            points_2d.append((int(u), int(v)))
                except:
                    pass

        # Draw trajectory lines
        for i in range(len(points_2d) - 1):
            try:
                cv2.line(frame, points_2d[i], points_2d[i+1], color, 2)
            except:
                pass

        # Draw trajectory points
        for pt in points_2d:
            try:
                cv2.circle(frame, pt, 3, color, -1)
            except:
                pass

    @staticmethod
    def _get_track_color(track_id):
        colors = [
            (0, 255, 0),    # Verde
            (255, 0, 0),    # Azul
            (0, 0, 255),    # Vermelho
            (255, 255, 0),  # Ciano
            (255, 0, 255),  # Magenta
            (0, 255, 255),  # Amarelo
            (128, 255, 0),  # Verde-claro
            (255, 128, 0),  # Laranja
        ]
        return colors[(track_id - 1) % len(colors)]

    def _create_ekf_params(self, tracking_params):
        params = Params()

        params.sigma_acc = tracking_params.get('sigma_acc', 0.5)
        params.sigma_cam = tracking_params.get('sigma_cam', 10.0)
        params.object_height = tracking_params.get('object_height', 1.70)

        params.fx = self.intrinsics.K[0, 0]
        params.fy = self.intrinsics.K[1, 1]
        params.cx = self.intrinsics.K[0, 2]
        params.cy = self.intrinsics.K[1, 2]

        return params


# ============================================================================
# VIDEO PROCESSING FUNCTION
# ============================================================================

def process_video_with_tracking(input_video_path, telemetry_path, output_video_path,
                                yolo_model_path, camera_pitch_deg=10.0,
                                tracking_params=None, show_preview=False):
    """
    Processa vídeo com multi-target tracking e drone em movimento
    
    # MODIFIED FOR MOVING CAMERA: Requires telemetry_path

    Args:
        input_video_path: Caminho do vídeo de entrada
        telemetry_path: Caminho do telemetry_sync.json
        output_video_path: Caminho do vídeo de saída
        yolo_model_path: Caminho do modelo YOLO
        camera_pitch_deg: Ângulo de pitch da câmera no drone
        tracking_params: Dict com parâmetros do tracking
        show_preview: Se True, mostra preview
    """
    print(f"\n{'='*60}")
    print(f"MULTI-TARGET TRACKING COM DRONE EM MOVIMENTO")
    print(f"{'='*60}")

    # Inicializar sistema com telemetria
    system = MultiTargetSystem(
        yolo_model_path=yolo_model_path,
        telemetry_path=telemetry_path,  # MODIFIED
        camera_pitch_deg=camera_pitch_deg,
        tracking_params=tracking_params
    )

    # Abrir vídeo
    cap = cv2.VideoCapture(input_video_path)
    if not cap.isOpened():
        raise ValueError(f"Não foi possível abrir o vídeo: {input_video_path}")

    # Propriedades
    frame_width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    frame_height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = cap.get(cv2.CAP_PROP_FPS)
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    system.fps = fps

    print(f"\n[INFO] Vídeo: {frame_width}x{frame_height} @ {fps:.2f} FPS")
    print(f"[INFO] Total de frames: {total_frames}")
    print(f"[INFO] Telemetria: {len(system.telemetry_provider.telemetry_by_frame)} frames")
    print(f"[INFO] Parâmetros do tracking:")
    print(f"       - sigma_acc: {system.ekf_params.sigma_acc}")
    print(f"       - sigma_cam: {system.ekf_params.sigma_cam}")
    print(f"       - object_height: {system.ekf_params.object_height}m")
    print(f"       - max_age: {system.tracker.max_age}")
    print(f"       - min_hits: {system.tracker.min_hits}")
    print(f"       - iou_threshold: {system.tracker.iou_threshold}")
    print(f"       - camera_pitch: {camera_pitch_deg}°")

    # Inicializar gravador
    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    out = cv2.VideoWriter(output_video_path, fourcc, fps,
                          (frame_width, frame_height))

    if not out.isOpened():
        cap.release()
        raise ValueError(f"Erro ao criar vídeo de saída: {output_video_path}")

    # Estatísticas
    frame_count = 0
    total_tracks_created = 0
    start_time = time.time()

    print(f"\n[INFO] Iniciando processamento...\n")

    try:
        while cap.isOpened():
            ret, frame = cap.read()
            if not ret:
                break

            frame_idx = frame_count  # MODIFIED: use frame_idx
            frame_count += 1
            timestamp = frame_count / fps

            # MODIFIED: Processar frame com frame_idx
            tracks, detections = system.process_frame(frame, frame_idx, timestamp)

            # Anotar frame
            annotated = system.annotate_frame(
                frame, tracks, detections, frame_idx,
                show_all_detections=True
            )

            # Adicionar info do frame
            info = f"Frame: {frame_count}/{total_frames}"
            cv2.putText(annotated, info, (10, frame_height - 20),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)

            # Gravar
            out.write(annotated)

            # Preview
            if show_preview:
                cv2.imshow('Multi-Target Tracking (Moving Drone)', annotated)
                if cv2.waitKey(1) & 0xFF == ord('q'):
                    print("\n[INFO] Interrompido pelo usuário")
                    break

            # Progresso
            if frame_count % 30 == 0:
                elapsed = time.time() - start_time
                fps_actual = frame_count / elapsed
                eta = (total_frames - frame_count) / fps_actual if fps_actual > 0 else 0

                print(f"[INFO] {frame_count}/{total_frames} "
                      f"({frame_count/total_frames*100:.1f}%) | "
                      f"FPS: {fps_actual:.2f} | "
                      f"Active tracks: {len(tracks)} | "
                      f"ETA: {eta:.1f}s")

            # Atualizar estatísticas
            if system.tracker.next_id - 1 > total_tracks_created:
                total_tracks_created = system.tracker.next_id - 1

    finally:
        elapsed_total = time.time() - start_time

        cap.release()
        out.release()
        cv2.destroyAllWindows()

        # Estatísticas finais
        print(f"\n{'='*60}")
        print(f"PROCESSAMENTO CONCLUÍDO")
        print(f"{'='*60}")
        print(f"Tempo total: {elapsed_total:.2f}s")
        print(f"Frames processados: {frame_count}")
        print(f"FPS médio: {frame_count/elapsed_total:.2f}")
        print(f"Total de tracks criados: {total_tracks_created}")
        print(f"Tracks ativos no final: {len(system.tracker.tracks)}")
        
        # MODIFIED: Show telemetry stats
        stats = system.telemetry_provider.get_statistics()
        print(f"\nTelemetria:")
        print(f"  Altitude média: {stats['altitude_agl']['mean']:.2f} ± {stats['altitude_agl']['std']:.2f}m")
        print(f"  Velocidade média: {stats['speed']['mean']:.2f} ± {stats['speed']['std']:.2f}m/s")
        
        print(f"\nVídeo salvo em: {output_video_path}")
        print(f"{'='*60}\n")


# ============================================================================
# MAIN
# ============================================================================

def main():
    """Função principal - exemplo de uso com drone em movimento"""

    # MODIFIED: Configuração dos caminhos para drone
    INPUT_VIDEO = "Sportcomplex_hallcd_71125/flying_1/recording/stream.mp4"
    TELEMETRY = "Sportcomplex_hallcd_71125/flying_1/telemetry_sync.json"
    OUTPUT_VIDEO = "output_multi_target_tracking_moving.mp4"
    YOLO_MODEL = "model_- 28 october 2025 11_48.pt"
    CAMERA_PITCH_DEG = 10.0  # Ângulo da câmera no drone

    # Parâmetros de tracking
    tracking_params = {
        # EKF
        'sigma_acc': 0.5,      # Ruído de aceleração (m/s²)
        'sigma_cam': 10.0,     # Ruído de pixel
        'object_height': 1.70, # Altura da pessoa (metros)

        # SORT
        'max_age': 5,          # Frames sem detecção antes de deletar
        'min_hits': 3,         # Hits para confirmar track
        'iou_threshold': 0.3   # IoU mínimo para associação
    }

    # Verificar se arquivos existem
    if not Path(INPUT_VIDEO).exists():
        print(f"ERRO: Arquivo de vídeo não encontrado: {INPUT_VIDEO}")
        return

    if not Path(TELEMETRY).exists():
        print(f"ERRO: Arquivo de telemetria não encontrado: {TELEMETRY}")
        print("Execute extract_rosbag_telemetry_kiss.py primeiro")
        return

    # Processar vídeo
    try:
        process_video_with_tracking(
            input_video_path=INPUT_VIDEO,
            telemetry_path=TELEMETRY,
            output_video_path=OUTPUT_VIDEO,
            yolo_model_path=YOLO_MODEL,
            camera_pitch_deg=CAMERA_PITCH_DEG,
            tracking_params=tracking_params,
            show_preview=False
        )
    except Exception as e:
        print(f"\nERRO durante processamento: {e}")
        import traceback
        traceback.print_exc()


if __name__ == "__main__":
    main()
