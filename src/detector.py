# =============================================================================
# detector.py — Modulo B: Estrazione Feature (MediaPipe Face Mesh)
# =============================================================================
# Questo modulo incapsula tutte le funzionalità basate su Computer Vision e
# Machine Learning per l'estrazione delle caratteristiche facciali (feature).
# Utilizza il framework MediaPipe di Google per individuare la geometria del
# volto (Face Mesh) e calcolare gli indici di fatica (EAR) e distrazione (MAR).
#
# Le funzioni implementano un calcolo robusto basato sulla conversione dei
# landmark in coordinate pixel reali, eliminando l'effetto distorsivo legato
# all'aspect ratio non quadrato (es. 4:3 o 16:9) dell'acquisizione video.
# =============================================================================

import cv2
import numpy as np
import mediapipe as mp
from typing import List, Tuple, Dict, Optional, Any

class FaceMeshDetector:
    """
    Rivelatore e analizzatore geometrico basato su MediaPipe Face Mesh.

    Inizializza la pipeline di inferenza MediaPipe e fornisce metodi accademici
    per estrarre i landmark e calcolare gli indici di apertura degli occhi (EAR)
    e della bocca (MAR).

    Attributi:
        mp_face_mesh (module): Modulo Face Mesh di MediaPipe.
        face_mesh (FaceMesh): Oggetto della pipeline Face Mesh configurato.
        mp_draw (module): Utility di MediaPipe per il disegno (se necessaria).

    Scopo Accademico:
        Dimostrare l'applicazione pratica della visione artificiale per l'analisi
        dello stato fisiologico di un soggetto, fornendo metriche quantificabili
        ed interpretabili per lo studio della fatica e dei falsi positivi.
    """

    # --- Configurazione Geometrica dei Landmark (Indici Standard MediaPipe) ---

    # Occhio Sinistro:
    # Coppia orizzontale (angolo esterno -> angolo interno)
    LEFT_EYE_HORIZ = (362, 263)
    # Coppie verticali (superiore -> inferiore corrispondente)
    LEFT_EYE_VERT_1 = (385, 380)
    LEFT_EYE_VERT_2 = (387, 373)
    # Lista aggregata di tutti gli indici dell'occhio sinistro per facilitare il disegno
    LEFT_EYE_INDICES = [362, 263, 385, 380, 387, 373]
    
    # Occhio Destro:
    # Coppia orizzontale (angolo esterno -> angolo interno)
    RIGHT_EYE_HORIZ = (33, 133)
    # Coppie verticali (superiore -> inferiore corrispondente)
    RIGHT_EYE_VERT_1 = (159, 145)
    RIGHT_EYE_VERT_2 = (158, 153)
    # Lista aggregata di tutti gli indici dell'occhio destro per facilitare il disegno
    RIGHT_EYE_INDICES = [33, 133, 159, 145, 158, 153]

    # Bocca (MAR):
    # Coppia orizzontale (angoli esterni delle labbra)
    MOUTH_HORIZ = (78, 308)
    # Coppie verticali interne (labbro superiore -> labbro inferiore corrispondente)
    # Vengono utilizzate 3 coppie verticali per garantire massima robustezza
    # alle variazioni anatomiche e ai piccoli movimenti della testa.
    MOUTH_VERT_1 = (13, 14)    # Centrale interno
    MOUTH_VERT_2 = (81, 178)   # Sinistro interno
    MOUTH_VERT_3 = (311, 402)  # Destro interno
    # Lista delle coppie verticali interne della bocca per facilitare il disegno
    MOUTH_VERT_INDICES = [(13, 14), (81, 178), (311, 402)]

    # --- Configurazione per Posa della Testa e Sguardo ---
    HEAD_POSE_LANDMARKS = [1, 152, 33, 263, 61, 291]
    
    # Modello 3D generico del volto in millimetri
    # Convenzione OpenCV: X verso destra, Y verso il basso, Z in avanti
    FACE_3D_MODEL_POINTS = np.array([
        (0.0, 0.0, 0.0),             # Nose tip (1) - Origine
        (0.0, 330.0, 65.0),          # Chin (152) - Y Positivo, Z Positivo (più lontano del naso)
        (-225.0, -170.0, 135.0),     # Left eye left corner (33) - X Negativo (per cam specchiata)
        (225.0, -170.0, 135.0),      # Right eye right corner (263)
        (-150.0, 150.0, 125.0),      # Left Mouth corner (61)
        (150.0, 150.0, 125.0)        # Right mouth corner (291)
    ], dtype=np.float64)

    # Indici per Gaze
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
        Inizializza la pipeline Face Mesh di MediaPipe con i parametri forniti.
        """
        import config
        import time
        from mediapipe.tasks import python
        from mediapipe.tasks.python import vision
        
        self.is_video_mode = not static_image_mode
        
        # Verifichiamo che il modello task esista
        if not config.MODEL_PATH.exists():
            print(f"[ERRORE] Modello non trovato: {config.MODEL_PATH}. Assicurati di scaricarlo in models/")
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
            self.has_legacy_solutions = True # Flag di validità mantenuto per compatibilità
        except Exception as e:
            print(f"[ERRORE] Inizializzazione MediaPipe fallita: {e}")
            self.face_mesh = None
            self.has_legacy_solutions = False

    def get_landmarks(self, frame_rgb: np.ndarray, width: int, height: int) -> Optional[List[np.ndarray]]:
        """
        Elabora il frame RGB ed estrae le coordinate pixel dei landmark del primo volto rilevato.
        """
        if not self.has_legacy_solutions or self.face_mesh is None:
            return None

        import time
        import mediapipe as mp
        
        # Convertiamo il frame nel formato immagine richiesto dalla Tasks API
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=frame_rgb)

        if self.is_video_mode:
            # Generiamo un timestamp monotono in millisecondi
            timestamp_ms = int(time.perf_counter() * 1000)
            results = self.face_mesh.detect_for_video(mp_image, timestamp_ms)
        else:
            results = self.face_mesh.detect(mp_image)

        # Verifichiamo se è stato rilevato almeno un volto
        if not results or not results.face_landmarks:
            return None

        # Estraiamo i landmark del primo volto rilevato
        face_landmarks = results.face_landmarks[0]
        pixel_landmarks = []

        # Iteriamo sui landmark (478 punti)
        for lm in face_landmarks:
            x_px = lm.x * width
            y_px = lm.y * height
            z_px = lm.z * width
            pixel_landmarks.append(np.array([x_px, y_px, z_px]))

        return pixel_landmarks

    def _calculate_euclidean_distance(self, p1: np.ndarray, p2: np.ndarray) -> float:
        """
        Calcola la distanza euclidea 3D standard tra due punti rappresentati come vettori NumPy.

        Args:
            p1 (np.ndarray): Coordinate del primo punto [x, y, z].
            p2 (np.ndarray): Coordinate del secondo punto [x, y, z].

        Returns:
            float: La distanza geometrica euclidea tra i due punti.
        """
        # Utilizziamo la norma lineare (L2 norm) di NumPy per calcolare la distanza euclidea:
        # d = sqrt((x2 - x1)^2 + (y2 - y1)^2 + (z2 - z1)^2)
        return float(np.linalg.norm(p1 - p2))

    def calculate_ear(self, landmarks: List[np.ndarray]) -> Tuple[float, float, float]:
        """
        Calcola l'Eye Aspect Ratio (EAR) per entrambi gli occhi e ne ricava la media.

        Formula Geometrica EAR (Soukupová & Čech, 2016):
            EAR = (||p2 - p6|| + ||p3 - p5||) / (2 * ||p1 - p4||)
        dove:
            - p1, p4 sono i landmark orizzontali (angoli esterni/interni dell'occhio)
            - p2, p6 e p3, p5 sono le coppie verticali corrispondenti superiori/inferiori.

        Args:
            landmarks (List[np.ndarray]): Lista dei landmark in coordinate pixel.

        Returns:
            Tuple[float, float, float]: Una tupla contenente (ear_sinistro, ear_destro, ear_medio).

        Scopo Accademico:
            L'EAR è un indice robusto per misurare l'apertura palpebrale. Quando l'occhio si chiude,
            la distanza verticale tende a zero mentre quella orizzontale resta costante,
            facendo crollare il valore EAR verso lo zero.
        """
        # --- CALCOLO OCCHIO SINISTRO ---
        # Estraiamo i vettori tridimensionali per l'occhio sinistro
        p1_lh = landmarks[self.LEFT_EYE_HORIZ[0]]
        p4_lh = landmarks[self.LEFT_EYE_HORIZ[1]]
        p2_lv1 = landmarks[self.LEFT_EYE_VERT_1[0]]
        p6_lv1 = landmarks[self.LEFT_EYE_VERT_1[1]]
        p3_lv2 = landmarks[self.LEFT_EYE_VERT_2[0]]
        p5_lv2 = landmarks[self.LEFT_EYE_VERT_2[1]]

        # Calcoliamo le distanze verticali dell'occhio sinistro
        d_v1_l = self._calculate_euclidean_distance(p2_lv1, p6_lv1)
        d_v2_l = self._calculate_euclidean_distance(p3_lv2, p5_lv2)
        
        # Calcoliamo la distanza orizzontale dell'occhio sinistro
        d_h_l = self._calculate_euclidean_distance(p1_lh, p4_lh)

        # Calcolo finale EAR dell'occhio sinistro.
        # Aggiungiamo un valore piccolissimo (1e-6) al denominatore per prevenire divisioni per zero accidentali.
        ear_left = (d_v1_l + d_v2_l) / (2.0 * d_h_l + 1e-6)

        # --- CALCOLO OCCHIO DESTRO ---
        # Estraiamo i vettori tridimensionali per l'occhio destro
        p1_rh = landmarks[self.RIGHT_EYE_HORIZ[0]]
        p4_rh = landmarks[self.RIGHT_EYE_HORIZ[1]]
        p2_rv1 = landmarks[self.RIGHT_EYE_VERT_1[0]]
        p5_rv1 = landmarks[self.RIGHT_EYE_VERT_1[1]]
        p3_rv2 = landmarks[self.RIGHT_EYE_VERT_2[0]]
        p6_rv2 = landmarks[self.RIGHT_EYE_VERT_2[1]]

        # Calcoliamo le distanze verticali dell'occhio destro
        d_v1_r = self._calculate_euclidean_distance(p2_rv1, p5_rv1)
        d_v2_r = self._calculate_euclidean_distance(p3_rv2, p6_rv2)
        
        # Calcoliamo la distanza orizzontale dell'occhio destro
        d_h_r = self._calculate_euclidean_distance(p1_rh, p4_rh)

        # Calcolo finale EAR dell'occhio destro
        ear_right = (d_v1_r + d_v2_r) / (2.0 * d_h_r + 1e-6)

        # Calcoliamo la media dei due occhi.
        # Monitorare la media dei due occhi garantisce robustezza se il conducente è girato di profilo
        # o se un occhio viene parzialmente coperto da ombre o capelli.
        ear_mean = (ear_left + ear_right) / 2.0

        return ear_left, ear_right, ear_mean

    def calculate_mar(self, landmarks: List[np.ndarray]) -> float:
        """
        Calcola il Mouth Aspect Ratio (MAR) per valutare l'apertura della bocca.

        Formula Geometrica MAR (Ottimizzata a 3 coppie verticali):
            MAR = (||v1_t - v1_b|| + ||v2_t - v2_b|| + ||v3_t - v3_b||) / (3 * ||h_l - h_r||)
        dove:
            - h_l, h_r sono gli angoli orizzontali esterni della bocca.
            - v1, v2, v3 sono tre coppie verticali interne disposte sul labbro superiore e inferiore.

        Args:
            landmarks (List[np.ndarray]): Lista dei landmark in coordinate pixel.

        Returns:
            float: Il valore del Mouth Aspect Ratio (MAR).

        Scopo Accademico:
            Il MAR permette di identificare in modo inequivocabile l'atto di sbadiglio.
            Durante uno sbadiglio, la bocca si dilata verticalmente in modo marcato,
            facendo crescere bruscamente il valore MAR (solitamente superiore a 0.6).
        """
        # Estraiamo i vettori per la distanza orizzontale
        h_left = landmarks[self.MOUTH_HORIZ[0]]
        h_right = landmarks[self.MOUTH_HORIZ[1]]
        d_h = self._calculate_euclidean_distance(h_left, h_right)

        # Calcoliamo la somma delle tre distanze verticali interne
        v1_top, v1_bottom = landmarks[self.MOUTH_VERT_1[0]], landmarks[self.MOUTH_VERT_1[1]]
        v2_top, v2_bottom = landmarks[self.MOUTH_VERT_2[0]], landmarks[self.MOUTH_VERT_2[1]]
        v3_top, v3_bottom = landmarks[self.MOUTH_VERT_3[0]], landmarks[self.MOUTH_VERT_3[1]]

        d_v1 = self._calculate_euclidean_distance(v1_top, v1_bottom)
        d_v2 = self._calculate_euclidean_distance(v2_top, v2_bottom)
        d_v3 = self._calculate_euclidean_distance(v3_top, v3_bottom)

        # Sommiamo e calcoliamo la media delle distanze verticali
        d_v_mean = (d_v1 + d_v2 + d_v3) / 3.0

        # Calcolo finale MAR.
        # Aggiungiamo 1e-6 al denominatore per evitare divisioni per zero impreviste.
        mar = d_v_mean / (d_h + 1e-6)

        return mar

    def compute_head_pose(self, landmarks: List[np.ndarray], width: int, height: int) -> Tuple[float, float, float]:
        """
        Calcola l'orientamento della testa (Roll, Pitch, Yaw) in gradi.
        Utilizza solvePnP con un modello 3D generico.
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
        Calcola la direzione dello sguardo.
        Restituisce (gaze_vert_avg, gaze_horiz_avg):
        - Vert: 0.0 (alto) a 1.0 (basso)
        - Horiz: 0.0 (sinistra) a 1.0 (destra)
        """
        if len(landmarks) <= self.LEFT_IRIS or len(landmarks) <= self.RIGHT_IRIS:
            return 0.5, 0.5 # Default dritto se mancano iris

        # Calcolo per occhio sinistro
        l_iris_y = landmarks[self.LEFT_IRIS][1]
        l_top_y = landmarks[self.LEFT_EYE_TOP_BOT[0]][1]
        l_bot_y = landmarks[self.LEFT_EYE_TOP_BOT[1]][1]
        l_gaze_v = (l_iris_y - l_top_y) / (l_bot_y - l_top_y + 1e-6)

        l_iris_x = landmarks[self.LEFT_IRIS][0]
        l_left_x = landmarks[self.LEFT_EYE_LEFT_RIGHT[0]][0]
        l_right_x = landmarks[self.LEFT_EYE_LEFT_RIGHT[1]][0]
        l_gaze_h = (l_iris_x - l_left_x) / (l_right_x - l_left_x + 1e-6)

        # Calcolo per occhio destro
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
        Rilascia le risorse allocate dall'istanza di MediaPipe Face Mesh.
        """
        if self.has_legacy_solutions and self.face_mesh is not None:
            self.face_mesh.close()
