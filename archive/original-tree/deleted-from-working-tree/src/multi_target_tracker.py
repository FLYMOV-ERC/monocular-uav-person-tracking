#!/usr/bin/env python3
"""
Sistema de Multi-Target Tracking com SORT + EKF
Combina YOLO11, estimação 3D, Extended Kalman Filter e algoritmo SORT

Integra:
- Lógica de test.py: calibração, detecção, estimação 3D
- Lógica de tracker.ipynb: EKF com coordenadas mundiais
- Algoritmo SORT: associação Hungarian + IoU

Requisitos:
    pip install ultralytics opencv-python numpy scipy
"""

import cv2
import numpy as np
from ultralytics import YOLO
from scipy.optimize import linear_sum_assignment
import time
from pathlib import Path


# ============================================================================
# CLASSES MANTIDAS DE test.py (SEM ALTERAÇÕES)
# ============================================================================

class CameraCalibration:
    """Encapsula parâmetros de calibração da câmera"""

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

        # Posição e orientação da câmera
        # Sistema de coordenadas: Y é vertical (+ para baixo), câmera em Y=-1, chão em Y=0
        self.camera_world_pos = np.array([0, -1, 0], dtype=np.float64)  # metros (x, y, z)
        self.pitch_down_deg = 10  # graus

        # Construir matriz de rotação (10 graus pitch para baixo)
        # Rotação em torno do eixo X (pitch)
        pitch_rad = np.radians(self.pitch_down_deg)
        self.R = np.array([
            [1, 0, 0],
            [0, np.cos(pitch_rad), -np.sin(pitch_rad)],
            [0, np.sin(pitch_rad), np.cos(pitch_rad)]
        ], dtype=np.float64)

        # Vetor de translação para matriz extrínseca
        # t = -R * C onde C é posição da câmera
        self.t = -self.R @ self.camera_world_pos.reshape(3, 1)

        # Pré-computar inversas
        self.K_inv = np.linalg.inv(self.K)
        self.R_inv = self.R.T

        # Posição da câmera em coordenadas mundiais
        self.camera_center_world = -self.R_inv @ self.t


class Position3DEstimator:
    """Estima posição 3D a partir de coordenadas 2D usando restrição de plano"""

    def __init__(self, calibration, ground_z=0.0, person_height=1.70):
        """
        Args:
            calibration: Objeto CameraCalibration
            ground_z: Altura do plano do chão em coordenadas mundiais (metros)
            person_height: Altura típica de pessoa para validação (metros)
        """
        self.calib = calibration
        self.ground_z = ground_z
        self.person_height = person_height

    def pixel_to_world_ground_plane(self, u, v, apply_undistortion=True):
        """
        Converte coordenadas de pixel para posição 3D mundial no plano do chão

        Args:
            u, v: Coordenadas do pixel (bottom-center da bounding box)
            apply_undistortion: Se True, aplica correção de distorção

        Returns:
            np.array([X, Y, Z]): Posição 3D em metros, ou None se falhar
        """
        try:
            # Passo 1: Undistortion do ponto se necessário
            if apply_undistortion:
                distorted_pt = np.array([[u, v]], dtype=np.float32).reshape(-1, 1, 2)
                undistorted_pt = cv2.undistortPoints(
                    distorted_pt,
                    self.calib.K,
                    self.calib.dist_coeffs,
                    None,
                    self.calib.K
                )[0][0]
                u, v = undistorted_pt

            # Passo 2: Criar coordenada homogênea do pixel
            p_homo = np.array([u, v, 1.0], dtype=np.float64).reshape(3, 1)

            # Passo 3: Normalizar usando matriz intrínseca inversa
            p_normalized = self.calib.K_inv @ p_homo

            # Passo 4: Transformar para direção do raio em coordenadas mundiais
            ray_direction_world = self.calib.R_inv @ p_normalized
            ray_direction_world = ray_direction_world / np.linalg.norm(ray_direction_world)

            # Passo 5: Intersecção raio-plano
            # Raio: P(t) = C + t * d
            # Plano: Y = ground_z (Y é vertical, +Y é para baixo)
            # Resolver: C_y + t * d_y = ground_z

            camera_y = self.calib.camera_center_world[1, 0]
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
            point_3d_world = self.calib.camera_center_world + t_intersect * ray_direction_world

            return point_3d_world.flatten()

        except Exception as e:
            return None

    def validate_position(self, position_3d, max_distance=50.0):
        """
        Valida se posição 3D é razoável

        Args:
            position_3d: Array [X, Y, Z]
            max_distance: Distância máxima razoável da câmera (metros)

        Returns:
            bool: True se posição é válida
        """
        if position_3d is None or not np.all(np.isfinite(position_3d)):
            return False

        # Verificar distância da câmera
        camera_pos = self.calib.camera_center_world.flatten()
        distance = np.linalg.norm(position_3d - camera_pos)

        if distance > max_distance:
            return False

        # Verificar se está no plano correto (tolerância de 20cm)
        # Y é a coordenada vertical neste sistema
        if abs(position_3d[1] - self.ground_z) > 0.2:
            return False

        return True

    def reproject_to_image(self, point_3d):
        """
        Reprojeta ponto 3D de volta para coordenadas de imagem

        Args:
            point_3d: Array [X, Y, Z] em coordenadas mundiais

        Returns:
            (u, v): Coordenadas de pixel
        """
        # Usar cv2.projectPoints para reprojeção com distorção
        rvec, _ = cv2.Rodrigues(self.calib.R)
        image_points, _ = cv2.projectPoints(
            point_3d.reshape(1, 3),
            rvec,
            self.calib.t,
            self.calib.K,
            self.calib.dist_coeffs
        )
        return image_points[0][0]


class PersonDetector3D:
    """Detector de pessoas com estimação de posição 3D"""

    def __init__(self, yolo_model_path, calibration, ground_z=0.0):
        """
        Args:
            yolo_model_path: Caminho para modelo YOLO (.pt)
            calibration: Objeto CameraCalibration
            ground_z: Altura do plano do chão (metros)
        """
        print(f"[INFO] Carregando modelo YOLO de {yolo_model_path}...")
        self.model = YOLO(yolo_model_path)

        self.estimator = Position3DEstimator(calibration, ground_z)
        self.person_class_id = 0  # Classe 'person' no COCO

    def detect_and_estimate_3d(self, frame, conf_threshold=0.5):
        """
        Detecta pessoas e estima suas posições 3D

        Args:
            frame: Frame de vídeo (numpy array BGR)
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
                    apply_undistortion=True
                )

                # Validar posição
                valid_detection = False
                if position_3d is not None:
                    if not self.estimator.validate_position(position_3d):
                        position_3d = None
                    else:
                        valid_detection = True

                # Calcular distância da câmera
                distance = None
                if position_3d is not None:
                    camera_pos = self.estimator.calib.camera_center_world.flatten()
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
# CLASSES DO tracker.ipynb (ADAPTADAS)
# ============================================================================

class Params:
    """Parâmetros do Extended Kalman Filter"""
    pass


def compute_extrinsics_jacobian(K, R, t, Xw):
    """
    Calcula jacobiano da projeção em relação aos parâmetros extrínsecos

    Args:
        K: Matriz intrínseca 3x3
        R: Matriz de rotação 3x3
        t: Vetor de translação 3x1 ou (3,)
        Xw: Ponto 3D em coordenadas mundiais [X, Y, Z]

    Returns:
        J_ext: Jacobiano 2x6 [rot, trans]
        J_proj: Jacobiano 2x3 da projeção
        y_pred: Pixel projetado [u, v]
    """
    # Garantir que t é vetor coluna
    if t.ndim == 1:
        t = t.reshape(3, 1)

    # Transformar ponto para coordenadas da câmera
    pc = R @ Xw.reshape(3, 1) + t
    Xc, Yc, Zc = pc[0, 0], pc[1, 0], pc[2, 0]

    fx, fy = K[0, 0], K[1, 1]
    cx, cy = K[0, 2], K[1, 2]

    # Jacobiano de projeção 2x3 em relação a (Xc, Yc, Zc)
    J_proj = np.array([
        [fx / Zc, 0.0, -fx * Xc / (Zc ** 2)],
        [0.0, fy / Zc, -fy * Yc / (Zc ** 2)]
    ])

    # Matriz skew-symmetric de pc
    S = np.array([
        [0.0, -Zc, Yc],
        [Zc, 0.0, -Xc],
        [-Yc, Xc, 0.0]
    ])

    # Jacobiano em relação a rotação (3 DOF)
    J_rot = -J_proj @ S  # 2x3

    # Jacobiano em relação a translação (3 DOF)
    J_trans = J_proj  # 2x3

    # Concatenar para formar jacobiano 2x6
    J_ext = np.hstack([J_rot, J_trans])

    # Projetar pixel
    u = fx * Xc / Zc + cx
    v = fy * Yc / Zc + cy
    y_pred = np.array([u, v])

    return J_ext, J_proj, y_pred


class EKFTracker:
    """
    Extended Kalman Filter para tracking em coordenadas mundiais

    IMPORTANTE: Sistema de coordenadas
    - X: horizontal (esquerda-direita)
    - Y: vertical (+ para baixo), chão em Y=0
    - Z: profundidade (frente-trás)

    O EKF rastreia movimento no PLANO DO CHÃO (Y=0 constante)
    Estado: [X, Z, vx, vz] onde:
    - state[0] = X (coordenada horizontal)
    - state[1] = Z (coordenada de profundidade)
    - state[2] = vx (velocidade horizontal)
    - state[3] = vz (velocidade de profundidade)
    """

    def __init__(self, params: Params):
        """
        Args:
            params: Objeto Params com:
                - sigma_acc: ruído de aceleração
                - sigma_cam: ruído de pixel
                - object_height: altura do objeto (não usado no estado)
                - fx, fy, cx, cy: parâmetros intrínsecos
        """
        self.params = params

        # Estado: [X, Z, vx, vz] no plano do chão (Y=0)
        self.state = np.zeros(4)

        # Covariância do estado
        self.covariance = params.sigma_cam * np.eye(4)

        # Matriz de ruído de medição (pixel)
        self.Rcam = params.sigma_cam ** 2 * np.eye(2)

        # Matriz de ruído de processo (aceleração)
        self.Qacc = params.sigma_acc ** 2 * np.eye(2)

        # Matriz intrínseca
        self.K = np.array([
            [params.fx, 0.0, params.cx],
            [0.0, params.fy, params.cy],
            [0.0, 0.0, 1.0]
        ])

    def reset(self, y, R, t, position_3d=None):
        """
        Inicializa tracker com primeira detecção

        Args:
            y: Observação [u, v] em pixels
            R: Matriz de rotação câmera 3x3
            t: Vetor translação câmera 3x1 ou (3,)
            position_3d: Posição 3D [X, Y, Z] já calculada (opcional)
        """
        # Se position_3d já foi fornecida, usar diretamente
        if position_3d is not None:
            # position_3d = [X, Y, Z] onde Y~0 (chão)
            # Estado do EKF: [X, Z, vx, vz]
            self.state[0] = position_3d[0]  # X
            self.state[1] = position_3d[2]  # Z (profundidade)
            self.state[2:] = 0.0  # velocidades zero
        else:
            # Fallback: usar back-projection simples (menos preciso)
            # Garantir que t é vetor
            if t.ndim == 2:
                t = t.flatten()

            # Back-projection simplificada
            Z = self.params.object_height
            fx, fy = self.K[0, 0], self.K[1, 1]
            cx, cy = self.K[0, 2], self.K[1, 2]

            # Coordenadas na câmera
            Xc = (y[0] - cx) * Z / fx
            Yc = (y[1] - cy) * Z / fy

            # Transformar para coordenadas mundiais
            Xw = R.T @ (np.array([Xc, Yc, Z]) - t)

            # Estado: [X, Z, vx, vz] onde Xw = [X, Y, Z]
            self.state[0] = Xw[0]  # X
            self.state[1] = Xw[2]  # Z (profundidade)
            self.state[2:] = 0.0

        # Covariância inicial
        self.covariance = self.params.sigma_cam * np.eye(4)

    def predict(self, dt):
        """
        Predição do estado usando modelo constant velocity

        Args:
            dt: Delta de tempo (segundos)
        """
        # Matriz de transição de estado (constant velocity model)
        F = np.array([
            [1.0, 0.0, dt, 0.0],
            [0.0, 1.0, 0.0, dt],
            [0.0, 0.0, 1.0, 0.0],
            [0.0, 0.0, 0.0, 1.0]
        ])

        # Matriz de controle (aceleração)
        G = np.array([
            [dt * dt / 2.0, 0.0],
            [0.0, dt * dt / 2.0],
            [dt, 0.0],
            [0.0, dt]
        ])

        # Predição
        self.state = F @ self.state
        self.covariance = F @ self.covariance @ F.T + G @ self.Qacc @ G.T

    def update(self, y, Rot, t, Sigma):
        """
        Atualização com medição de pixel

        Args:
            y: Observação [u, v] em pixels
            Rot: Matriz de rotação câmera 3x3
            t: Vetor translação câmera 3x1 ou (3,)
            Sigma: Covariância da pose da câmera 6x6
        """
        # Garantir que t é vetor
        if t.ndim == 2:
            t = t.flatten()

        # Ponto 3D mundial baseado no estado atual
        # Estado: [X, Z, vx, vz] no plano Y=0
        Xw = np.array([self.state[0], 0.0, self.state[1]])

        # Calcular jacobiano e predição
        J_ext, J_proj, y_pred = compute_extrinsics_jacobian(self.K, Rot, t, Xw)

        # Jacobiano da observação em relação ao estado
        # H mapeia estado [x, y, vx, vy] para observação [u, v]
        # Apenas x e y afetam a observação
        H = J_proj @ Rot[:, :2] @ np.array([
            [1.0, 0.0, 0.0, 0.0],
            [0.0, 1.0, 0.0, 0.0]
        ])

        # Inovação (erro de medição)
        error = y - y_pred

        # Covariância da inovação
        S = H @ self.covariance @ H.T + J_ext @ Sigma @ J_ext.T + self.Rcam

        # Ganho de Kalman
        K_kalman = self.covariance @ H.T @ np.linalg.inv(S)

        # Atualização do estado
        self.state = self.state + K_kalman @ error

        # Atualização da covariância
        I = np.eye(4)
        self.covariance = (I - K_kalman @ H) @ self.covariance


# ============================================================================
# CLASSES NOVAS (SORT + INTEGRAÇÃO)
# ============================================================================

class Track:
    """Encapsula um objeto rastreado individual com seu EKF"""

    def __init__(self, track_id, detection, calibration, params, R, t):
        """
        Args:
            track_id: ID único do track
            detection: dict da detecção inicial
            calibration: CameraCalibration
            params: Parâmetros do EKF
            R, t: Pose atual da câmera
        """
        self.track_id = track_id
        self.ekf = EKFTracker(params)
        self.calibration = calibration
        self.params = params

        # Inicializar EKF com primeira detecção
        u, v = detection['bottom_center']
        # Passar position_3d já calculada para inicialização correta
        self.ekf.reset(np.array([u, v]), R, t, position_3d=detection['position_3d'])

        # Estado do track
        self.state = 'tentative'  # 'tentative', 'confirmed', 'deleted'
        self.hits = 1  # Número total de detecções associadas
        self.consecutive_hits = 1  # Hits consecutivos
        self.time_since_update = 0  # Frames sem update
        self.age = 1  # Total de frames desde criação

        # Histórico
        self.bbox_history = [detection['bbox']]
        self.position_3d_history = [detection['position_3d']]

        # Última detecção
        self.last_detection = detection
        self.predicted_bbox = detection['bbox']

    def predict(self, dt):
        """Predição do EKF"""
        self.ekf.predict(dt)
        self.age += 1
        self.time_since_update += 1

        # Converter estado EKF → bbox predita (para IoU)
        self.predicted_bbox = self._state_to_bbox()

    def update(self, detection, R, t, Sigma):
        """Update do EKF com nova detecção"""
        u, v = detection['bottom_center']
        self.ekf.update(np.array([u, v]), R, t, Sigma)

        # Atualizar estatísticas
        self.hits += 1
        self.consecutive_hits += 1
        self.time_since_update = 0
        self.last_detection = detection
        self.predicted_bbox = detection['bbox']

        # Atualizar estado (tentative → confirmed)
        if self.state == 'tentative' and self.consecutive_hits >= 3:
            self.state = 'confirmed'

        # Histórico
        self.bbox_history.append(detection['bbox'])
        self.position_3d_history.append(detection['position_3d'])

    def mark_missed(self, max_age):
        """Marca track como perdido neste frame"""
        self.time_since_update += 1
        self.consecutive_hits = 0

        if self.time_since_update > max_age:
            self.state = 'deleted'

    def get_state(self):
        """Retorna estado atual do EKF [x, y, vx, vy]"""
        return self.ekf.state.copy()

    def get_position_3d(self):
        """Retorna posição 3D estimada [X, Y, Z]"""
        state = self.ekf.state
        # Estado do EKF: [X, Z, vx, vz] no plano do chão (Y=0)
        # state[0] = X (horizontal), state[1] = Z (profundidade)
        return np.array([state[0], 0.0, state[1]])

    def _state_to_bbox(self):
        """
        Converte estado EKF → bbox projetada
        Necessário para calcular IoU com detecções
        """
        try:
            # Pegar posição 3D do estado
            pos_3d = self.get_position_3d()

            # Projetar bottom-center atual
            estimator = Position3DEstimator(self.calibration, 0.0)
            u, v = estimator.reproject_to_image(pos_3d)

            # Usar dimensões da última bbox conhecida
            if self.last_detection is not None:
                last_bbox = self.last_detection['bbox']
                width = last_bbox[2] - last_bbox[0]
                height = last_bbox[3] - last_bbox[1]

                # Reconstruir bbox mantendo dimensões
                x1 = u - width / 2
                y1 = v - height
                x2 = u + width / 2
                y2 = v

                return [int(x1), int(y1), int(x2), int(y2)]
        except:
            pass

        return self.predicted_bbox


class SORTTracker:
    """Gerenciador de múltiplos tracks usando algoritmo SORT"""

    def __init__(self, calibration, params,
                 max_age=5, min_hits=3, iou_threshold=0.3):
        """
        Args:
            calibration: CameraCalibration
            params: Parâmetros do EKF
            max_age: Frames máximos sem detecção antes de deletar
            min_hits: Hits mínimos para confirmar track
            iou_threshold: IoU mínimo para associação
        """
        self.calibration = calibration
        self.params = params
        self.max_age = max_age
        self.min_hits = min_hits
        self.iou_threshold = iou_threshold

        self.tracks = []  # Lista de Track objects
        self.next_id = 1  # Próximo ID disponível
        self.frame_count = 0

        # Covariância da pose da câmera (fixa)
        self.Sigma_extrinsics = 0.1 * np.eye(6)

    def update(self, detections, dt, R, t):
        """
        Atualiza todos os tracks com novas detecções

        Args:
            detections: Lista de detecções do PersonDetector3D
            dt: Delta de tempo desde último frame
            R, t: Pose atual da câmera

        Returns:
            tracks_output: Lista de tracks confirmados
        """
        self.frame_count += 1

        # PASSO 1: Predição de todos os tracks
        for track in self.tracks:
            track.predict(dt)

        # PASSO 2: Associação usando Hungarian + IoU
        matched, unmatched_dets, unmatched_trks = self._associate_detections(
            detections, self.tracks
        )

        # PASSO 3: Update tracks associados
        for det_idx, trk_idx in matched:
            self.tracks[trk_idx].update(detections[det_idx], R, t,
                                       self.Sigma_extrinsics)

        # PASSO 4: Marcar tracks não associados como perdidos
        for trk_idx in unmatched_trks:
            self.tracks[trk_idx].mark_missed(self.max_age)

        # PASSO 5: Criar novos tracks para detecções não associadas
        for det_idx in unmatched_dets:
            # Apenas criar se detecção tem posição 3D válida
            if detections[det_idx]['valid']:
                new_track = Track(
                    track_id=self.next_id,
                    detection=detections[det_idx],
                    calibration=self.calibration,
                    params=self.params,
                    R=R,
                    t=t
                )
                self.tracks.append(new_track)
                self.next_id += 1

        # PASSO 6: Deletar tracks mortos
        self.tracks = [t for t in self.tracks if t.state != 'deleted']

        # PASSO 7: Retornar apenas tracks confirmados
        tracks_output = [t for t in self.tracks if t.state == 'confirmed']

        return tracks_output

    def _associate_detections(self, detections, tracks):
        """
        Associa detecções com tracks usando Hungarian + IoU

        Returns:
            matched: List[(det_idx, trk_idx)]
            unmatched_detections: List[det_idx]
            unmatched_tracks: List[trk_idx]
        """
        if len(tracks) == 0:
            return [], list(range(len(detections))), []

        if len(detections) == 0:
            return [], [], list(range(len(tracks)))

        # Construir matriz de IoU
        iou_matrix = np.zeros((len(detections), len(tracks)))

        for d, det in enumerate(detections):
            for t, trk in enumerate(tracks):
                iou_matrix[d, t] = self._compute_iou(
                    det['bbox'],
                    trk.predicted_bbox
                )

        # Cost matrix = 1 - IoU (menor é melhor)
        cost_matrix = 1 - iou_matrix

        # Resolver com Hungarian algorithm
        det_indices, trk_indices = linear_sum_assignment(cost_matrix)

        # Filtrar matches com IoU < threshold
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
        """
        Calcula IoU entre duas bounding boxes

        Args:
            bbox1, bbox2: [x1, y1, x2, y2]

        Returns:
            iou: float entre 0 e 1
        """
        x1_1, y1_1, x2_1, y2_1 = bbox1
        x1_2, y1_2, x2_2, y2_2 = bbox2

        # Área de interseção
        x1_i = max(x1_1, x1_2)
        y1_i = max(y1_1, y1_2)
        x2_i = min(x2_1, x2_2)
        y2_i = min(y2_1, y2_2)

        if x2_i < x1_i or y2_i < y1_i:
            return 0.0

        intersection = (x2_i - x1_i) * (y2_i - y1_i)

        # Áreas individuais
        area1 = (x2_1 - x1_1) * (y2_1 - y1_1)
        area2 = (x2_2 - x1_2) * (y2_2 - y1_2)

        # União
        union = area1 + area2 - intersection

        if union <= 0:
            return 0.0

        return intersection / union


class MultiTargetSystem:
    """Orquestrador principal: detector + tracker + visualização"""

    def __init__(self, yolo_model_path, calibration_params=None,
                 tracking_params=None):
        """
        Args:
            yolo_model_path: Caminho do modelo YOLO
            calibration_params: Dict com parâmetros de calibração
            tracking_params: Dict com parâmetros do tracker
        """
        # Calibração da câmera
        self.calibration = CameraCalibration()

        # Detector de pessoas com estimação 3D
        self.detector = PersonDetector3D(
            yolo_model_path,
            self.calibration,
            ground_z=0.0
        )

        # Parâmetros do EKF
        if tracking_params is None:
            tracking_params = {}

        self.ekf_params = self._create_ekf_params(tracking_params)

        # Tracker SORT
        self.tracker = SORTTracker(
            calibration=self.calibration,
            params=self.ekf_params,
            max_age=tracking_params.get('max_age', 5),
            min_hits=tracking_params.get('min_hits', 3),
            iou_threshold=tracking_params.get('iou_threshold', 0.3)
        )

        # Variáveis de estado
        self.last_timestamp = None
        self.fps = 30.0  # Default

    def process_frame(self, frame, timestamp=None):
        """
        Processa um frame: detecta + atualiza tracks

        Args:
            frame: Frame BGR do vídeo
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

        # PASSO 1: Detectar pessoas
        detections = self.detector.detect_and_estimate_3d(
            frame,
            conf_threshold=0.5
        )

        # PASSO 2: Obter pose atual da câmera (fixa neste caso)
        R = self.calibration.R
        t = self.calibration.t.flatten()

        # PASSO 3: Atualizar tracker
        tracks = self.tracker.update(detections, dt, R, t)

        return tracks, detections

    def annotate_frame(self, frame, tracks, detections,
                       show_all_detections=True):
        """
        Anota frame com tracks e detecções

        Args:
            frame: Frame BGR
            tracks: Lista de Track objects confirmados
            detections: Lista de detecções
            show_all_detections: Se True, mostra detecções não associadas

        Returns:
            annotated_frame: Frame anotado
        """
        annotated = frame.copy()

        # Desenhar todas as detecções (opacidade reduzida)
        if show_all_detections:
            for det in detections:
                if not det['valid']:
                    continue

                x1, y1, x2, y2 = det['bbox']
                # Cinza claro para detecções não rastreadas
                cv2.rectangle(annotated, (x1, y1), (x2, y2),
                            (128, 128, 128), 1)

        # Desenhar tracks confirmados (destaque)
        for track in tracks:
            x1, y1, x2, y2 = [int(v) for v in track.predicted_bbox]

            # Cor única por ID
            color = self._get_track_color(track.track_id)

            # Bounding box
            cv2.rectangle(annotated, (x1, y1), (x2, y2), color, 3)

            # Track ID
            label = f"ID:{track.track_id}"
            cv2.putText(annotated, label, (x1, max(y1 - 60, 20)),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.8, color, 2)

            # Posição 3D do EKF
            pos_3d = track.get_position_3d()
            coord_text = f"X:{pos_3d[0]:.2f} Y:{pos_3d[1]:.2f} Z:{pos_3d[2]:.2f}m"
            cv2.putText(annotated, coord_text, (x1, max(y1 - 40, 40)),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2)

            # Velocidade
            state = track.get_state()
            speed = np.linalg.norm(state[2:4])
            speed_text = f"Vel:{speed:.2f}m/s"
            cv2.putText(annotated, speed_text, (x1, max(y1 - 20, 60)),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2)

            # Trajetória
            self._draw_trajectory(annotated, track, color)

        # Info do frame
        info_text = f"Tracks: {len(tracks)} | Detections: {len(detections)}"
        cv2.putText(annotated, info_text, (10, 30),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)

        return annotated

    def _draw_trajectory(self, frame, track, color, max_points=20):
        """Desenha trajetória do track"""
        if len(track.position_3d_history) < 2:
            return

        # Pegar últimos N pontos 3D
        trajectory_3d = track.position_3d_history[-max_points:]

        # Projetar cada ponto para imagem
        estimator = Position3DEstimator(self.calibration, 0.0)
        points_2d = []

        for pos_3d in trajectory_3d:
            if pos_3d is not None:
                try:
                    u, v = estimator.reproject_to_image(pos_3d)
                    points_2d.append((int(u), int(v)))
                except:
                    pass

        # Desenhar linha conectando pontos
        for i in range(len(points_2d) - 1):
            cv2.line(frame, points_2d[i], points_2d[i+1], color, 2)

        # Desenhar círculos nos pontos
        for pt in points_2d:
            cv2.circle(frame, pt, 3, color, -1)

    @staticmethod
    def _get_track_color(track_id):
        """Gera cor consistente para cada track ID"""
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
        """Cria objeto Params para EKF"""
        params = Params()

        params.sigma_acc = tracking_params.get('sigma_acc', 0.5)
        params.sigma_cam = tracking_params.get('sigma_cam', 10.0)
        params.object_height = tracking_params.get('object_height', 1.70)

        # Usar parâmetros intrínsecos da calibração
        params.fx = self.calibration.K[0, 0]
        params.fy = self.calibration.K[1, 1]
        params.cx = self.calibration.K[0, 2]
        params.cy = self.calibration.K[1, 2]

        return params


# ============================================================================
# FUNÇÃO PRINCIPAL DE PROCESSAMENTO
# ============================================================================

def process_video_with_tracking(input_video_path, output_video_path,
                                yolo_model_path, tracking_params=None,
                                show_preview=False):
    """
    Processa vídeo com multi-target tracking

    Args:
        input_video_path: Caminho do vídeo de entrada
        output_video_path: Caminho do vídeo de saída
        yolo_model_path: Caminho do modelo YOLO
        tracking_params: Dict com parâmetros do tracking
        show_preview: Se True, mostra preview
    """
    print(f"\n{'='*60}")
    print(f"MULTI-TARGET TRACKING COM SORT + EKF")
    print(f"{'='*60}")

    # Inicializar sistema
    system = MultiTargetSystem(
        yolo_model_path=yolo_model_path,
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
    print(f"[INFO] Parâmetros do tracking:")
    print(f"       - sigma_acc: {system.ekf_params.sigma_acc}")
    print(f"       - sigma_cam: {system.ekf_params.sigma_cam}")
    print(f"       - object_height: {system.ekf_params.object_height}m")
    print(f"       - max_age: {system.tracker.max_age}")
    print(f"       - min_hits: {system.tracker.min_hits}")
    print(f"       - iou_threshold: {system.tracker.iou_threshold}")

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

            frame_count += 1
            timestamp = frame_count / fps

            # Processar frame
            tracks, detections = system.process_frame(frame, timestamp)

            # Anotar frame
            annotated = system.annotate_frame(
                frame, tracks, detections,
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
                cv2.imshow('Multi-Target Tracking', annotated)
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
        print(f"\nVídeo salvo em: {output_video_path}")
        print(f"{'='*60}\n")


# ============================================================================
# MAIN
# ============================================================================

def main():
    """Função principal - exemplo de uso"""

    # Configuração dos caminhos
    INPUT_VIDEO = "stream.mp4"
    OUTPUT_VIDEO = "output_multi_target_tracking.mp4"
    YOLO_MODEL = "model_- 28 october 2025 11_48.pt"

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

    # Verificar se arquivo de entrada existe
    if not Path(INPUT_VIDEO).exists():
        print(f"ERRO: Arquivo de vídeo não encontrado: {INPUT_VIDEO}")
        print(f"Por favor, forneça um vídeo MP4 de entrada.")
        return

    # Processar vídeo
    try:
        process_video_with_tracking(
            input_video_path=INPUT_VIDEO,
            output_video_path=OUTPUT_VIDEO,
            yolo_model_path=YOLO_MODEL,
            tracking_params=tracking_params,
            show_preview=False
        )
    except Exception as e:
        print(f"\nERRO durante processamento: {e}")
        import traceback
        traceback.print_exc()


if __name__ == "__main__":
    main()
