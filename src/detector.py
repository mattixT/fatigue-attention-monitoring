# =============================================================================
# detector.py — Module B: Feature Extraction (MediaPipe Face Mesh)
# =============================================================================
# Handles all Computer Vision and ML-based facial feature extraction.
# Uses Google's MediaPipe Face Mesh to locate facial geometry and compute
# fatigue (EAR) and distraction (MAR) metrics.
#
# Landmark coordinates are converted to real pixel values to remove distortion
# caused by non-square video aspect ratios (e.g. 4:3 or 16:9).
# =============================================================================

import cv2
import numpy as np
import mediapipe as mp
from typing import List, Tuple, Dict, Optional, Any

class FaceMeshDetector:
    """
    Geometric face analyzer built on MediaPipe Face Mesh.

    Initializes the MediaPipe inference pipeline and provides methods to
    extract landmarks and compute eye openness (EAR) and mouth openness (MAR).

    Attributes:
        mp_face_mesh (module): MediaPipe Face Mesh module.
        face_mesh (FaceMesh): Configured Face Mesh pipeline object.
        mp_draw (module): MediaPipe drawing utilities (if needed).

    Academic purpose:
        Demonstrates practical use of computer vision to quantify a subject's
        physiological state, producing interpretable metrics for fatigue and
        false-positive analysis.
    """

    # --- Landmark Geometry Configuration (Standard MediaPipe Indices) ---

    # Left eye:
    # Horizontal pair (outer corner -> inner corner)
    LEFT_EYE_HORIZ = (362, 263)
    # Vertical pairs (top -> corresponding bottom)
    LEFT_EYE_VERT_1 = (385, 380)
    LEFT_EYE_VERT_2 = (387, 373)
    # All left-eye indices (used for drawing)
    LEFT_EYE_INDICES = [362, 263, 385, 380, 387, 373]
    
    # Right eye:
    # Horizontal pair (outer corner -> inner corner)
    RIGHT_EYE_HORIZ = (33, 133)
    # Vertical pairs (top -> corresponding bottom)
    RIGHT_EYE_VERT_1 = (159, 145)
    RIGHT_EYE_VERT_2 = (158, 153)
    # All right-eye indices (used for drawing)
    RIGHT_EYE_INDICES = [33, 133, 159, 145, 158, 153]

    # Mouth (MAR):
    # Horizontal pair (outer lip corners)
    MOUTH_HORIZ = (78, 308)
    # Inner vertical pairs (upper lip -> corresponding lower lip).
    # Three pairs are used for robustness against anatomical variation
    # and small head movements.
    MOUTH_VERT_1 = (13, 14)    # Center inner
    MOUTH_VERT_2 = (81, 178)   # Left inner
    MOUTH_VERT_3 = (311, 402)  # Right inner
    # Inner vertical mouth pairs (used for drawing)
    MOUTH_VERT_INDICES = [(13, 14), (81, 178), (311, 402)]

    # --- Head Pose and Gaze Configuration ---
    HEAD_POSE_LANDMARKS = [1, 152, 33, 263, 61, 291]
    
    # Generic 3D face model in millimetres.
    # OpenCV convention: X right, Y down, Z forward.
    FACE_3D_MODEL_POINTS = np.array([
        (0.0, 0.0, 0.0),             # Nose tip (1) - Origin
        (0.0, 330.0, 65.0),          # Chin (152) - positive Y, positive Z (further than nose)
        (-225.0, -170.0, 135.0),     # Left eye left corner (33) - negative X (mirrored camera)
        (225.0, -170.0, 135.0),      # Right eye right corner (263)
        (-150.0, 150.0, 125.0),      # Left mouth corner (61)
        (150.0, 150.0, 125.0)        # Right mouth corner (291)
    ], dtype=np.float64)

    # Gaze indices
    LEFT_IRIS = 473
    RIGHT_IRIS = 468
    LEFT_EYE_TOP_BOT = (386, 374)
    RIGHT_EYE_TOP_BOT = (159, 145)
    LEFT_EYE_LEFT_RIGHT = (33, 133)
    RIGHT_EYE_LEFT_RIGHT = (362, 263)

    def __init__(
        self,
        static_image_mode: bool = False,
        max_num_faces: int = 1,
        refine_landmarks: bool = True,
        min_detection_confidence: float = 0.5,
        min_tracking_confidence: float = 0.5
    ) -> None:
        """
        Initializes the MediaPipe Face Mesh pipeline with the given parameters.
        """
        import config
        import time
        from mediapipe.tasks import python
        from mediapipe.tasks.python import vision
        
        self.is_video_mode = not static_image_mode
        
        # Check that the task model file exists before proceeding.
        if not config.MODEL_PATH.exists():
            print(f"[ERROR] Model not found: {config.MODEL_PATH}. Make sure to download it into models/")
            self.face_mesh = None
            self.has_legacy_solutions = False
            return
            
        base_options = python.BaseOptions(model_asset_path=str(config.MODEL_PATH))
        options = vision.FaceLandmarkerOptions(
            base_options=base_options,
            output_face_blendshapes=False,
            output_facial_transformation_matrixes=False,
            num_faces=max_num_faces,
            min_face_detection_confidence=min_detection_confidence,
            min_face_presence_confidence=min_tracking_confidence,
            min_tracking_confidence=min_tracking_confidence,
            running_mode=vision.RunningMode.VIDEO if self.is_video_mode else vision.RunningMode.IMAGE
        )

        try:
            self.face_mesh = vision.FaceLandmarker.create_from_options(options)
            self.has_legacy_solutions = True  # Validity flag kept for compatibility
        except Exception as e:
            print(f"[ERROR] MediaPipe initialization failed: {e}")
            self.face_mesh = None
            self.has_legacy_solutions = False

    def get_landmarks(self, frame_rgb: np.ndarray, width: int, height: int) -> Optional[List[np.ndarray]]:
        """
        Processes an RGB frame and returns pixel-space landmark coordinates for the first detected face.
        """
        if not self.has_legacy_solutions or self.face_mesh is None:
            return None

        import time
        import mediapipe as mp
        
        # Wrap the frame in the MediaPipe Tasks API image format.
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=frame_rgb)

        if self.is_video_mode:
            # Generate a monotonic timestamp in milliseconds for video mode.
            timestamp_ms = int(time.perf_counter() * 1000)
            results = self.face_mesh.detect_for_video(mp_image, timestamp_ms)
        else:
            results = self.face_mesh.detect(mp_image)

        # Return None if no face was detected.
        if not results or not results.face_landmarks:
            return None

        # Extract the 478 landmarks of the first detected face.
        face_landmarks = results.face_landmarks[0]
        pixel_landmarks = []

        # Convert normalised coordinates to pixel coordinates.
        for lm in face_landmarks:
            x_px = lm.x * width
            y_px = lm.y * height
            z_px = lm.z * width
            pixel_landmarks.append(np.array([x_px, y_px, z_px]))

        return pixel_landmarks

    def _calculate_euclidean_distance(self, p1: np.ndarray, p2: np.ndarray) -> float:
        """
        Computes the standard 3D Euclidean distance between two NumPy vectors.

        Args:
            p1 (np.ndarray): First point [x, y, z].
            p2 (np.ndarray): Second point [x, y, z].

        Returns:
            float: Euclidean distance between the two points.
        """
        # L2 norm: d = sqrt((x2-x1)^2 + (y2-y1)^2 + (z2-z1)^2)
        return float(np.linalg.norm(p1 - p2))

    def calculate_ear(self, landmarks: List[np.ndarray]) -> Tuple[float, float, float]:
        """
        Computes the Eye Aspect Ratio (EAR) for both eyes and returns the average.

        EAR formula (Soukupová & Čech, 2016):
            EAR = (||p2 - p6|| + ||p3 - p5||) / (2 * ||p1 - p4||)
        where:
            - p1, p4 are the horizontal landmarks (outer/inner eye corners)
            - p2, p6 and p3, p5 are the top/bottom vertical pairs.

        Args:
            landmarks (List[np.ndarray]): Landmark list in pixel coordinates.

        Returns:
            Tuple[float, float, float]: (ear_left, ear_right, ear_mean).

        Academic purpose:
            EAR is a robust measure of eyelid openness. When the eye closes,
            the vertical distance approaches zero while the horizontal stays
            constant, driving EAR toward zero.
        """
        # --- LEFT EYE ---
        # Extract 3D vectors for the left eye landmarks.
        p1_lh = landmarks[self.LEFT_EYE_HORIZ[0]]
        p4_lh = landmarks[self.LEFT_EYE_HORIZ[1]]
        p2_lv1 = landmarks[self.LEFT_EYE_VERT_1[0]]
        p6_lv1 = landmarks[self.LEFT_EYE_VERT_1[1]]
        p3_lv2 = landmarks[self.LEFT_EYE_VERT_2[0]]
        p5_lv2 = landmarks[self.LEFT_EYE_VERT_2[1]]

        # Vertical distances for the left eye.
        d_v1_l = self._calculate_euclidean_distance(p2_lv1, p6_lv1)
        d_v2_l = self._calculate_euclidean_distance(p3_lv2, p5_lv2)
        
        # Horizontal distance for the left eye.
        d_h_l = self._calculate_euclidean_distance(p1_lh, p4_lh)

        # Final left EAR. A small epsilon (1e-6) prevents division by zero.
        ear_left = (d_v1_l + d_v2_l) / (2.0 * d_h_l + 1e-6)

        # --- RIGHT EYE ---
        # Extract 3D vectors for the right eye landmarks.
        p1_rh = landmarks[self.RIGHT_EYE_HORIZ[0]]
        p4_rh = landmarks[self.RIGHT_EYE_HORIZ[1]]
        p2_rv1 = landmarks[self.RIGHT_EYE_VERT_1[0]]
        p5_rv1 = landmarks[self.RIGHT_EYE_VERT_1[1]]
        p3_rv2 = landmarks[self.RIGHT_EYE_VERT_2[0]]
        p6_rv2 = landmarks[self.RIGHT_EYE_VERT_2[1]]

        # Vertical distances for the right eye.
        d_v1_r = self._calculate_euclidean_distance(p2_rv1, p5_rv1)
        d_v2_r = self._calculate_euclidean_distance(p3_rv2, p6_rv2)
        
        # Horizontal distance for the right eye.
        d_h_r = self._calculate_euclidean_distance(p1_rh, p4_rh)

        # Final right EAR.
        ear_right = (d_v1_r + d_v2_r) / (2.0 * d_h_r + 1e-6)

        # Average both eyes for robustness when the driver is turned
        # sideways or one eye is partially occluded by shadows or hair.
        ear_mean = (ear_left + ear_right) / 2.0

        return ear_left, ear_right, ear_mean

    def calculate_mar(self, landmarks: List[np.ndarray]) -> float:
        """
        Computes the Mouth Aspect Ratio (MAR) to measure mouth openness.

        MAR formula (3-pair vertical average):
            MAR = (||v1_t - v1_b|| + ||v2_t - v2_b|| + ||v3_t - v3_b||) / (3 * ||h_l - h_r||)
        where:
            - h_l, h_r are the outer horizontal mouth corners.
            - v1, v2, v3 are three inner vertical lip pairs.

        Args:
            landmarks (List[np.ndarray]): Landmark list in pixel coordinates.

        Returns:
            float: Mouth Aspect Ratio (MAR) value.

        Academic purpose:
            MAR reliably identifies yawning. During a yawn, the mouth opens
            widely in the vertical axis, sharply raising MAR (typically above 0.6).
        """
        # Horizontal mouth width.
        h_left = landmarks[self.MOUTH_HORIZ[0]]
        h_right = landmarks[self.MOUTH_HORIZ[1]]
        d_h = self._calculate_euclidean_distance(h_left, h_right)

        # Three inner vertical distances.
        v1_top, v1_bottom = landmarks[self.MOUTH_VERT_1[0]], landmarks[self.MOUTH_VERT_1[1]]
        v2_top, v2_bottom = landmarks[self.MOUTH_VERT_2[0]], landmarks[self.MOUTH_VERT_2[1]]
        v3_top, v3_bottom = landmarks[self.MOUTH_VERT_3[0]], landmarks[self.MOUTH_VERT_3[1]]

        d_v1 = self._calculate_euclidean_distance(v1_top, v1_bottom)
        d_v2 = self._calculate_euclidean_distance(v2_top, v2_bottom)
        d_v3 = self._calculate_euclidean_distance(v3_top, v3_bottom)

        # Average vertical opening across the three pairs.
        d_v_mean = (d_v1 + d_v2 + d_v3) / 3.0

        # Final MAR. A small epsilon (1e-6) prevents division by zero.
        mar = d_v_mean / (d_h + 1e-6)

        return mar

    def compute_head_pose(self, landmarks: List[np.ndarray], width: int, height: int) -> Tuple[float, float, float]:
        """
        Computes head orientation (Roll, Pitch, Yaw) in degrees using solvePnP
        with a generic 3D face model.
        """
        image_points = np.array([landmarks[idx][:2] for idx in self.HEAD_POSE_LANDMARKS], dtype=np.float64)

        focal_length = width
        cam_matrix = np.array([
            [focal_length, 0, width / 2],
            [0, focal_length, height / 2],
            [0, 0, 1]
        ], dtype=np.float64)
        dist_coeffs = np.zeros((4, 1), dtype=np.float64)

        success, rot_vec, trans_vec = cv2.solvePnP(
            self.FACE_3D_MODEL_POINTS, image_points, cam_matrix, dist_coeffs, flags=cv2.SOLVEPNP_ITERATIVE
        )

        if not success:
            return 0.0, 0.0, 0.0

        rmat, _ = cv2.Rodrigues(rot_vec)
        angles, _, _, _, _, _ = cv2.RQDecomp3x3(rmat)

        pitch, yaw, roll = angles[0], angles[1], angles[2]
        
        return roll, pitch, yaw

    def compute_gaze(self, landmarks: List[np.ndarray]) -> Tuple[float, float]:
        """
        Estimates gaze direction.
        Returns (gaze_vert_avg, gaze_horiz_avg):
        - Vert:  0.0 (looking up) to 1.0 (looking down)
        - Horiz: 0.0 (looking left) to 1.0 (looking right)
        """
        if len(landmarks) <= self.LEFT_IRIS or len(landmarks) <= self.RIGHT_IRIS:
            return 0.5, 0.5  # Default to center if iris landmarks are missing

        # Left eye gaze
        l_iris_y = landmarks[self.LEFT_IRIS][1]
        l_top_y = landmarks[self.LEFT_EYE_TOP_BOT[0]][1]
        l_bot_y = landmarks[self.LEFT_EYE_TOP_BOT[1]][1]
        l_gaze_v = (l_iris_y - l_top_y) / (l_bot_y - l_top_y + 1e-6)

        l_iris_x = landmarks[self.LEFT_IRIS][0]
        l_left_x = landmarks[self.LEFT_EYE_LEFT_RIGHT[0]][0]
        l_right_x = landmarks[self.LEFT_EYE_LEFT_RIGHT[1]][0]
        l_gaze_h = (l_iris_x - l_left_x) / (l_right_x - l_left_x + 1e-6)

        # Right eye gaze
        r_iris_y = landmarks[self.RIGHT_IRIS][1]
        r_top_y = landmarks[self.RIGHT_EYE_TOP_BOT[0]][1]
        r_bot_y = landmarks[self.RIGHT_EYE_TOP_BOT[1]][1]
        r_gaze_v = (r_iris_y - r_top_y) / (r_bot_y - r_top_y + 1e-6)

        r_iris_x = landmarks[self.RIGHT_IRIS][0]
        r_left_x = landmarks[self.RIGHT_EYE_LEFT_RIGHT[0]][0]
        r_right_x = landmarks[self.RIGHT_EYE_LEFT_RIGHT[1]][0]
        r_gaze_h = (r_iris_x - r_left_x) / (r_right_x - r_left_x + 1e-6)

        gaze_vert_avg = (l_gaze_v + r_gaze_v) / 2.0
        gaze_horiz_avg = (l_gaze_h + r_gaze_h) / 2.0
        return float(np.clip(gaze_vert_avg, 0.0, 1.0)), float(np.clip(gaze_horiz_avg, 0.0, 1.0))

    def close(self) -> None:
        """
        Releases resources allocated by the MediaPipe Face Mesh instance.
        """
        if self.has_legacy_solutions and self.face_mesh is not None:
            self.face_mesh.close()
