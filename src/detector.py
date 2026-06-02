# =============================================================================
# detector.py — Modulo B: Estrazione Feature con MediaPipe Tasks API
# =============================================================================
# Responsabilità di questo modulo:
#   1. Inizializzare FaceLandmarker (MediaPipe Tasks API ≥ 0.10.x).
#   2. Isolare i landmark specifici per occhio destro, sinistro e bocca.
#   3. Calcolare l'Eye Aspect Ratio (EAR) per rilevare la chiusura degli occhi.
#   4. Calcolare il Mouth Aspect Ratio (MAR) per rilevare gli sbadigli.
#   5. Disegnare le annotazioni diagnostiche sul frame BGR.
#
# NOTA COMPATIBILITÀ API:
#   MediaPipe ≥ 0.10.x ha sostituito l'interfaccia legacy "mp.solutions"
#   con la nuova "MediaPipe Tasks API" basata su file modello (.task).
#   Questa implementazione usa esclusivamente la nuova API.
#
# Riferimento scientifico:
#   Soukupová, T. & Čech, J. (2016). "Real-Time Eye Blink Detection using
#   Facial Landmarks." 21st Computer Vision Winter Workshop (CVWW).
#
# Compatibilità: macOS e Windows (nessuna dipendenza OS-specifica).
# =============================================================================

import numpy as np
import cv2
import mediapipe as mp
from typing import Optional
from mediapipe.tasks import python as mp_python
from mediapipe.tasks.python import vision as mp_vision
from mediapipe.tasks.python.vision import RunningMode

# Importiamo la configurazione centralizzata (soglie EAR/MAR, path modello).
import config


# =============================================================================
# SEZIONE 1: Definizione degli Indici dei Landmark
# =============================================================================
# FaceLandmarker restituisce 478 landmark (468 Face Mesh + 10 iris).
# Non tutti ci servono: isoliamo solo gli indici per occhi e bocca.
#
# Mappa visiva degli indici:
# https://storage.googleapis.com/mediapipe-assets/
# documentation/mediapipe_face_landmark_fullsize.png
# =============================================================================

# Indici dei 6 landmark per l'occhio DESTRO (dal punto di vista del soggetto).
# Ordinati secondo la convenzione di Soukupová & Čech per il calcolo EAR:
# [p1=angolo-esterno, p2=alto-esterno, p3=alto-interno,
#  p4=angolo-interno,  p5=basso-interno, p6=basso-esterno]
RIGHT_EYE_LANDMARKS: list[int] = [33, 160, 158, 133, 153, 144]

# Indici dei 6 landmark per l'occhio SINISTRO (dal punto di vista del soggetto).
# Stessa convenzione dell'occhio destro per garantire la simmetria del calcolo.
LEFT_EYE_LANDMARKS: list[int] = [362, 385, 387, 263, 373, 380]

# Indici degli 8 landmark per la BOCCA (contorno interno delle labbra).
# Ordine per il calcolo MAR:
# [G=angolo-sx, H=angolo-dx, A=labbro-sup-sx, D=labbro-inf-sx,
#  B=labbro-sup-centro,  E=labbro-inf-centro,
#  C=labbro-sup-dx,      F=labbro-inf-dx]
MOUTH_LANDMARKS: list[int] = [78, 308, 82, 87, 13, 14, 312, 317]

# Indici del contorno completo dell'occhio DESTRO per la visualizzazione grafica.
RIGHT_EYE_CONTOUR: list[int] = [
    33, 246, 161, 160, 159, 158, 157, 173,
    133, 155, 154, 153, 145, 144, 163, 7,
]

# Indici del contorno completo dell'occhio SINISTRO per la visualizzazione grafica.
LEFT_EYE_CONTOUR: list[int] = [
    362, 398, 384, 385, 386, 387, 388, 466,
    263, 249, 390, 373, 374, 380, 381, 382,
]

# Indici del contorno esterno della BOCCA per la visualizzazione grafica.
MOUTH_CONTOUR: list[int] = [
    61, 185, 40, 39, 37, 0, 267, 269, 270, 409,
    291, 375, 321, 405, 314, 17, 84, 181, 91, 146,
]


# =============================================================================
# SEZIONE 2: Classe FaceDetector — Wrapper MediaPipe Tasks FaceLandmarker
# =============================================================================

class FaceDetector:
    """
    Wrapper attorno a MediaPipe Tasks FaceLandmarker per l'estrazione dei
    478 landmark facciali (468 viso + 10 iride).

    Questa classe inizializza il FaceLandmarker dalla nuova Tasks API
    (MediaPipe ≥ 0.10.x), processa i frame video e espone metodi per
    estrarre le coordinate dei landmark necessari al calcolo di EAR e MAR.

    Attributi:
        landmarker: Istanza di mp_vision.FaceLandmarker.
        _model_path (str): Path assoluto al file modello face_landmarker.task.

    Note accademiche:
        La nuova MediaPipe Tasks API (≥ 0.10.x) ha deprecato "mp.solutions"
        in favore di un'architettura basata su file modello (.task) scaricabili.
        Il vantaggio è la portabilità: lo stesso file modello gira su CPU/GPU
        su tutte le piattaforme (macOS, Windows, Linux, Android, iOS) senza
        ricompilazione. Il file float16 (3.6 MB) è ottimizzato per l'inferenza
        su CPU con minima perdita di precisione rispetto al float32 (7.2 MB).
    """

    def __init__(
        self,
        num_faces: int = 1,
        min_detection_confidence: float = 0.5,
        min_tracking_confidence: float = 0.5,
        output_face_blendshapes: bool = False,
    ) -> None:
        """
        Inizializza il FaceLandmarker di MediaPipe Tasks API.

        Args:
            num_faces (int): Numero massimo di volti da rilevare. 1 è
                sufficiente per il monitoraggio guidatore.
            min_detection_confidence (float): Soglia di confidenza minima
                per accettare un rilevamento iniziale del viso [0.0, 1.0].
            min_tracking_confidence (float): Soglia minima per il tracking
                frame-to-frame in modalità VIDEO. Sotto questa soglia viene
                forzato un nuovo rilevamento.
            output_face_blendshapes (bool): Se True, abilita l'output dei
                52 blendshape facciali (AU - Action Units). Non necessari
                per EAR/MAR geometrico, ma utili per il classificatore ML
                del Modulo C (Approccio 2).

        Returns:
            None

        Raises:
            FileNotFoundError: Se il file modello .task non esiste.
                Eseguire il download con il comando curl indicato in config.py.
        """
        # Recuperiamo il path del modello da config.py (pathlib.Path cross-platform).
        # Lo convertiamo in stringa perché BaseOptions accetta str, non Path.
        self._model_path = str(config.MODEL_PATH)

        # Verifichiamo che il file modello esista prima di procedere.
        # Un errore chiaro è più utile dell'AttributeError generico di MediaPipe.
        if not config.MODEL_PATH.exists():
            raise FileNotFoundError(
                f"[ERRORE] File modello non trovato: {self._model_path}\n"
                "Scaricarlo con:\n"
                "  curl -L -o models/face_landmarker.task \\\n"
                "    https://storage.googleapis.com/mediapipe-models/"
                "face_landmarker/face_landmarker/float16/1/face_landmarker.task"
            )

        # --- Configurazione BaseOptions ---
        # BaseOptions specifica il path al file modello .task.
        # È il livello di configurazione comune a tutti i task di MediaPipe.
        base_options = mp_python.BaseOptions(model_asset_path=self._model_path)

        # --- Configurazione FaceLandmarkerOptions ---
        # RunningMode.VIDEO è la modalità per stream video in tempo reale:
        # attiva il tracking tra frame consecutivi (più efficiente di IMAGE).
        # RunningMode.IMAGE richiederebbe il rilevamento completo per ogni frame.
        options = mp_vision.FaceLandmarkerOptions(
            base_options=base_options,
            running_mode=RunningMode.VIDEO,
            num_faces=num_faces,
            min_face_detection_confidence=min_detection_confidence,
            min_face_presence_confidence=min_tracking_confidence,
            min_tracking_confidence=min_tracking_confidence,
            output_face_blendshapes=output_face_blendshapes,
        )

        # --- Creazione dell'istanza FaceLandmarker ---
        # FaceLandmarker.create_from_options carica il modello in memoria
        # e prepara il pipeline di inferenza.
        self.landmarker = mp_vision.FaceLandmarker.create_from_options(options)

        # Contatore timestamp: RunningMode.VIDEO richiede timestamp crescenti
        # in millisecondi per il corretto funzionamento del tracker interno.
        self._timestamp_ms: int = 0

        print(
            "[INFO] MediaPipe FaceLandmarker (Tasks API) inizializzato.\n"
            f"       Modello: {config.MODEL_PATH.name}\n"
            f"       num_faces={num_faces} | "
            f"detection_conf={min_detection_confidence} | "
            f"tracking_conf={min_tracking_confidence}"
        )

    # -------------------------------------------------------------------------

    def process_frame(self, frame_rgb: np.ndarray) -> Optional[object]:
        """
        Esegue l'inferenza di FaceLandmarker su un singolo frame RGB.

        Converte il frame NumPy nel formato mp.Image richiesto dalla Tasks API,
        esegue l'inferenza in modalità VIDEO (con timestamp crescente) e
        restituisce i risultati o None se nessun viso è rilevato.

        Args:
            frame_rgb (np.ndarray): Frame in formato RGB con shape (H, W, 3).
                DEVE essere RGB. La conversione BGR→RGB è responsabilità del
                Modulo A (preprocess_frame in main.py).

        Returns:
            object | None: Oggetto FaceLandmarkerResult con i landmark se un
                viso è rilevato, altrimenti None se face_landmarks è vuoto.

        Note accademiche:
            La Tasks API richiede timestamp in millisecondi STRETTAMENTE
            crescenti per il corretto funzionamento del tracker Kalman interno.
            Incrementiamo self._timestamp_ms di 1 ad ogni chiamata: una
            soluzione semplice e robusta che garantisce la monotonia anche
            se l'elaborazione è più lenta del frame rate nominale.
            In un sistema reale si userebbe time.time_ns() // 1_000_000.
        """
        # Incrementiamo il timestamp ad ogni frame per garantire la monotonia
        # richiesta dalla Tasks API in modalità RunningMode.VIDEO.
        self._timestamp_ms += 1

        # Convertiamo il frame NumPy (H, W, 3) nel formato mp.Image richiesto
        # dalla Tasks API. IMAGE_FORMAT_SRGB indica che il frame è in RGB sRGB.
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=frame_rgb)

        # Eseguiamo l'inferenza in modalità VIDEO con il timestamp corrente.
        # detect_for_video (non detect) è il metodo sincrono per la modalità VIDEO.
        result = self.landmarker.detect_for_video(mp_image, self._timestamp_ms)

        # Se nessun viso è rilevato, face_landmarks è una lista vuota [].
        # Restituiamo None come segnale esplicito di assenza di rilevamento.
        if not result.face_landmarks:
            return None

        return result

    # -------------------------------------------------------------------------

    def extract_eye_coords(
        self,
        result,
        eye_indices: list[int],
        frame_width: int,
        frame_height: int,
        face_index: int = 0,
    ) -> np.ndarray:
        """
        Estrae le coordinate pixel dei 6 landmark di un occhio.

        Accede ai NormalizedLandmark dalla Tasks API e converte le coordinate
        normalizzate [0.0, 1.0] in coordinate pixel assolute.

        Args:
            result: FaceLandmarkerResult restituito da process_frame.
            eye_indices (list[int]): Lista di 6 indici landmark (RIGHT o LEFT
                EYE_LANDMARKS).
            frame_width (int): Larghezza del frame in pixel (es. 640).
            frame_height (int): Altezza del frame in pixel (es. 480).
            face_index (int): Indice del viso nella lista (0 = primo viso).

        Returns:
            np.ndarray: Array di shape (6, 2), dtype float64.
                Ogni riga è [x_pixel, y_pixel] nell'ordine p1..p6.

        Note accademiche:
            Nella Tasks API, i landmark sono accessibili come lista di
            NormalizedLandmark con attributi .x, .y, .z (tutti normalizzati).
            La de-normalizzazione (x*W, y*H) è necessaria per il calcolo
            delle distanze euclidee con np.linalg.norm in unità pixel coerenti.
        """
        # Accediamo alla lista di landmark del viso all'indice specificato.
        # result.face_landmarks[face_index] è una lista di NormalizedLandmark.
        face_lm = result.face_landmarks[face_index]

        # List comprehension: per ogni indice nella lista eye_indices,
        # estraiamo (x*width, y*height) per de-normalizzare in pixel.
        coords = np.array(
            [
                (face_lm[idx].x * frame_width, face_lm[idx].y * frame_height)
                for idx in eye_indices
            ],
            dtype=np.float64,
        )
        return coords  # shape: (6, 2)

    # -------------------------------------------------------------------------

    def extract_mouth_coords(
        self,
        result,
        mouth_indices: list[int],
        frame_width: int,
        frame_height: int,
        face_index: int = 0,
    ) -> np.ndarray:
        """
        Estrae le coordinate pixel degli 8 landmark della bocca.

        Funzionalmente analoga a extract_eye_coords, specializzata per
        gli 8 punti di MOUTH_LANDMARKS necessari al calcolo del MAR.

        Args:
            result: FaceLandmarkerResult restituito da process_frame.
            mouth_indices (list[int]): Lista di 8 indici (MOUTH_LANDMARKS).
            frame_width (int): Larghezza del frame in pixel.
            frame_height (int): Altezza del frame in pixel.
            face_index (int): Indice del viso nella lista (0 = primo viso).

        Returns:
            np.ndarray: Array di shape (8, 2), dtype float64.
                Ogni riga è [x_pixel, y_pixel] nell'ordine [G,H,A,D,B,E,C,F].
        """
        face_lm = result.face_landmarks[face_index]

        coords = np.array(
            [
                (face_lm[idx].x * frame_width, face_lm[idx].y * frame_height)
                for idx in mouth_indices
            ],
            dtype=np.float64,
        )
        return coords  # shape: (8, 2)

    # -------------------------------------------------------------------------

    def extract_landmark_coords(
        self,
        result,
        indices: list[int],
        frame_width: int,
        frame_height: int,
        face_index: int = 0,
    ) -> np.ndarray:
        """
        Metodo generico per estrarre le coordinate pixel di qualsiasi insieme
        di landmark dal FaceLandmarkerResult.

        Versione generalizzata di extract_eye_coords e extract_mouth_coords:
        accetta una lista di indici arbitraria e restituisce un array di
        shape (N, 2) dove N è la lunghezza di `indices`.
        Usato per estrarre i 6 landmark del Head Pose Estimation e
        i landmark dell'iride (indici 468-477) per il Gaze Direction.

        Args:
            result: FaceLandmarkerResult restituito da process_frame.
            indices (list[int]): Lista di N indici landmark (da 0 a 477).
            frame_width (int): Larghezza del frame in pixel.
            frame_height (int): Altezza del frame in pixel.
            face_index (int): Indice del viso (0 = primo viso rilevato).

        Returns:
            np.ndarray: Array di shape (N, 2), dtype float64.
                Ogni riga è [x_pixel, y_pixel] per il landmark all'indice corrispondente.
        """
        face_lm = result.face_landmarks[face_index]

        # De-normalizziamo: x ∈ [0,1] → x * frame_width pixel
        coords = np.array(
            [
                (face_lm[idx].x * frame_width, face_lm[idx].y * frame_height)
                for idx in indices
            ],
            dtype=np.float64,
        )
        return coords  # shape: (N, 2)

    # -------------------------------------------------------------------------

    def close(self) -> None:
        """
        Rilascia le risorse allocate dal FaceLandmarker.

        Deve essere chiamata nel blocco finally di main.py per evitare
        memory leak. Corrisponde alla chiamata __exit__ del context manager.

        Returns:
            None
        """
        # Chiudiamo il landmarker: libera i tensori allocati in memoria.
        self.landmarker.close()
        print("[INFO] MediaPipe FaceLandmarker: risorse rilasciate.")


# =============================================================================
# SEZIONE 3: Funzioni Geometriche — EAR e MAR
# =============================================================================

def compute_ear(eye_coords: np.ndarray) -> float:
    """
    Calcola l'Eye Aspect Ratio (EAR) dai 6 landmark dell'occhio.

    Formula (Soukupová & Čech, 2016, Eq. 1):

        EAR = ( ||p2 - p6|| + ||p3 - p5|| ) / ( 2 · ||p1 - p4|| )

    I punti p1..p6 corrispondono alle righe di eye_coords nell'ordine:
        p1 = eye_coords[0] → angolo esterno
        p2 = eye_coords[1] → alto-esterno (palpebra superiore, lato esterno)
        p3 = eye_coords[2] → alto-interno (palpebra superiore, lato interno)
        p4 = eye_coords[3] → angolo interno
        p5 = eye_coords[4] → basso-interno (palpebra inferiore, lato interno)
        p6 = eye_coords[5] → basso-esterno (palpebra inferiore, lato esterno)

    Args:
        eye_coords (np.ndarray): Array shape (6, 2) in pixel, ordine p1..p6.

    Returns:
        float: Valore EAR.
            - EAR ≈ 0.25–0.35 → occhio aperto.
            - EAR < EAR_THRESHOLD (0.25) → occhio chiuso.
            - EAR ≈ 0.0 → occhio completamente chiuso.

    Note accademiche:
        La normalizzazione con la distanza orizzontale (p1-p4) rende EAR
        invariante a: distanza soggetto-camera, dimensione viso nel frame,
        risoluzione. Due distanze verticali (non una) per robustezza geometrica.

    Riferimento:
        Soukupová & Čech (2016). CVWW.
    """
    # Distanza verticale lato esterno: p2 (alto-esterno) ↔ p6 (basso-esterno).
    # np.linalg.norm calcola la norma L2: sqrt((Δx)² + (Δy)²).
    dist_p2_p6 = np.linalg.norm(eye_coords[1] - eye_coords[5])

    # Distanza verticale lato interno: p3 (alto-interno) ↔ p5 (basso-interno).
    dist_p3_p5 = np.linalg.norm(eye_coords[2] - eye_coords[4])

    # Distanza orizzontale: p1 (angolo esterno) ↔ p4 (angolo interno).
    # Termine di normalizzazione: larghezza dell'occhio in pixel.
    dist_p1_p4 = np.linalg.norm(eye_coords[0] - eye_coords[3])

    # Formula EAR con +1e-6 per prevenire divisione per zero.
    ear = (dist_p2_p6 + dist_p3_p5) / (2.0 * dist_p1_p4 + 1e-6)

    return float(ear)


# -----------------------------------------------------------------------------

def compute_mar(mouth_coords: np.ndarray) -> float:
    """
    Calcola il Mouth Aspect Ratio (MAR) dagli 8 landmark della bocca.

    Formula:

        MAR = ( ||A-D|| + ||B-E|| + ||C-F|| ) / ( 2 · ||G-H|| )

    I punti corrispondono alle righe di mouth_coords nell'ordine:
        G = mouth_coords[0] → angolo sinistro (landmark 78)
        H = mouth_coords[1] → angolo destro   (landmark 308)
        A = mouth_coords[2] → labbro sup. sinistra (82)
        D = mouth_coords[3] → labbro inf. sinistra (87)
        B = mouth_coords[4] → labbro sup. centro   (13)
        E = mouth_coords[5] → labbro inf. centro   (14)
        C = mouth_coords[6] → labbro sup. destra   (312)
        F = mouth_coords[7] → labbro inf. destra   (317)

    Args:
        mouth_coords (np.ndarray): Array shape (8, 2) in pixel, ordine sopra.

    Returns:
        float: Valore MAR.
            - MAR ≈ 0.0–0.3 → bocca chiusa.
            - MAR > MAR_THRESHOLD (0.65) → bocca aperta (sbadiglio).

    Note accademiche:
        Tre coppie verticali (sinistra, centro, destra) per robustezza:
        una bocca che si apre asimmetricamente produce un MAR corretto
        perché la media delle tre coppie è più stabile di una misura singola.
    """
    # Distanza verticale sinistra: A ↔ D
    dist_A_D = np.linalg.norm(mouth_coords[2] - mouth_coords[3])

    # Distanza verticale centrale: B ↔ E (la più significativa per lo sbadiglio)
    dist_B_E = np.linalg.norm(mouth_coords[4] - mouth_coords[5])

    # Distanza verticale destra: C ↔ F
    dist_C_F = np.linalg.norm(mouth_coords[6] - mouth_coords[7])

    # Distanza orizzontale: G ↔ H (larghezza bocca, termine normalizzazione)
    dist_G_H = np.linalg.norm(mouth_coords[0] - mouth_coords[1])

    # Formula MAR con +1e-6 per prevenire divisione per zero.
    mar = (dist_A_D + dist_B_E + dist_C_F) / (2.0 * dist_G_H + 1e-6)

    return float(mar)


# -----------------------------------------------------------------------------

def compute_avg_ear(ear_right: float, ear_left: float) -> float:
    """
    Calcola l'EAR medio tra occhio destro e sinistro.

    L'EAR medio è il valore confrontato con EAR_THRESHOLD nel Modulo C.
    La media riduce i falsi positivi da asimmetrie fisiologiche o occlusioni.

    Args:
        ear_right (float): EAR occhio destro del soggetto.
        ear_left (float): EAR occhio sinistro del soggetto.

    Returns:
        float: Media aritmetica dei due valori EAR.

    Note accademiche:
        Giustificata dall'assunzione di sincronia binoculare (entrambi gli
        occhi si chiudono assieme). Un'asimmetria persistente potrebbe
        indicare ptosi palpebrale (da escludere nelle ipotesi sperimentali).
    """
    return (ear_right + ear_left) / 2.0


# =============================================================================
# SEZIONE 4: Funzioni di Visualizzazione — Annotazione del Frame
# =============================================================================

def draw_eye_contours(
    frame_bgr: np.ndarray,
    result,
    frame_width: int,
    frame_height: int,
    ear: float,
    face_index: int = 0,
) -> None:
    """
    Disegna i contorni degli occhi sul frame BGR con colore adattivo.

    Colore:
      - Verde  → EAR ≥ EAR_THRESHOLD (occhi aperti).
      - Rosso  → EAR <  EAR_THRESHOLD (occhi chiusi, potenziale allarme).

    Args:
        frame_bgr (np.ndarray): Frame BGR modificato IN PLACE.
        result: FaceLandmarkerResult da process_frame.
        frame_width (int): Larghezza frame in pixel.
        frame_height (int): Altezza frame in pixel.
        ear (float): EAR medio per determinare il colore.
        face_index (int): Indice del viso.

    Returns:
        None (frame modificato in-place).
    """
    face_lm = result.face_landmarks[face_index]

    # Colore adattivo: verde se occhio aperto, rosso se chiuso.
    eye_color = (0, 255, 0) if ear >= config.EAR_THRESHOLD else (0, 0, 255)

    # --- Contorno occhio DESTRO ---
    pts_right = np.array(
        [
            (int(face_lm[idx].x * frame_width), int(face_lm[idx].y * frame_height))
            for idx in RIGHT_EYE_CONTOUR
        ],
        dtype=np.int32,
    )
    # cv2.polylines disegna una polilinea chiusa che traccia il contorno dell'occhio.
    cv2.polylines(frame_bgr, [pts_right], isClosed=True, color=eye_color, thickness=1)

    # --- Contorno occhio SINISTRO ---
    pts_left = np.array(
        [
            (int(face_lm[idx].x * frame_width), int(face_lm[idx].y * frame_height))
            for idx in LEFT_EYE_CONTOUR
        ],
        dtype=np.int32,
    )
    cv2.polylines(frame_bgr, [pts_left], isClosed=True, color=eye_color, thickness=1)


def draw_mouth_contour(
    frame_bgr: np.ndarray,
    result,
    frame_width: int,
    frame_height: int,
    mar: float,
    face_index: int = 0,
) -> None:
    """
    Disegna il contorno della bocca sul frame BGR con colore adattivo.

    Colore:
      - Ciano    → MAR ≤ MAR_THRESHOLD (bocca chiusa).
      - Arancione → MAR >  MAR_THRESHOLD (bocca aperta, sbadiglio).

    Args:
        frame_bgr (np.ndarray): Frame BGR modificato IN PLACE.
        result: FaceLandmarkerResult da process_frame.
        frame_width (int): Larghezza frame in pixel.
        frame_height (int): Altezza frame in pixel.
        mar (float): MAR per determinare il colore.
        face_index (int): Indice del viso.

    Returns:
        None (frame modificato in-place).
    """
    face_lm = result.face_landmarks[face_index]

    # Ciano (255,255,0 in BGR) = bocca chiusa; Arancione (0,165,255) = aperta.
    mouth_color = (0, 165, 255) if mar > config.MAR_THRESHOLD else (255, 255, 0)

    pts_mouth = np.array(
        [
            (int(face_lm[idx].x * frame_width), int(face_lm[idx].y * frame_height))
            for idx in MOUTH_CONTOUR
        ],
        dtype=np.int32,
    )
    cv2.polylines(frame_bgr, [pts_mouth], isClosed=True, color=mouth_color, thickness=1)


def draw_metrics_overlay(
    frame_bgr: np.ndarray,
    ear: float,
    mar: float,
) -> None:
    """
    Sovrappone i valori numerici EAR e MAR come testo sul frame BGR.

    Funzione puramente diagnostica: permette la calibrazione visiva delle
    soglie durante i test sperimentali del Modulo D. Il colore del testo
    cambia in base allo stato (sotto/sopra soglia).

    Args:
        frame_bgr (np.ndarray): Frame BGR modificato IN PLACE.
        ear (float): Valore EAR medio da visualizzare.
        mar (float): Valore MAR da visualizzare.

    Returns:
        None (frame modificato in-place).
    """
    # Colore testo EAR: rosso se sotto soglia (occhio chiuso), verde se sopra.
    ear_color = (0, 0, 255) if ear < config.EAR_THRESHOLD else (0, 255, 0)

    # Colore testo MAR: arancione se sopra soglia (bocca aperta), verde se chiusa.
    mar_color = (0, 165, 255) if mar > config.MAR_THRESHOLD else (0, 255, 0)

    # Sfondo nero semitrasparente per migliorare la leggibilità del testo.
    cv2.rectangle(frame_bgr, (5, 5), (200, 75), (0, 0, 0), -1)

    # Testo EAR in alto a sinistra con 3 cifre decimali.
    cv2.putText(
        frame_bgr, f"EAR: {ear:.3f}",
        (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, ear_color, 2,
    )

    # Testo MAR subito sotto l'EAR con 3 cifre decimali.
    cv2.putText(
        frame_bgr, f"MAR: {mar:.3f}",
        (10, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.7, mar_color, 2,
    )


def draw_no_face_warning(frame_bgr: np.ndarray) -> None:
    """
    Visualizza un avviso sul frame quando nessun viso è rilevato.

    Fornisce feedback visivo immediato in caso di perdita del rilevamento
    (viso fuori campo, illuminazione insufficiente, occlusione).

    Args:
        frame_bgr (np.ndarray): Frame BGR modificato IN PLACE.

    Returns:
        None
    """
    frame_h, frame_w = frame_bgr.shape[:2]

    text = "VISO NON RILEVATO"

    # Calcoliamo la larghezza del testo per centrarlo orizzontalmente.
    (text_w, _), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.8, 2)
    text_x = (frame_w - text_w) // 2

    # Sfondo rosso per l'avviso.
    cv2.rectangle(frame_bgr, (text_x - 10, 10), (text_x + text_w + 10, 45), (0, 0, 180), -1)

    # Testo bianco sull'avviso rosso.
    cv2.putText(
        frame_bgr, text,
        (text_x, 35), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2,
    )


# =============================================================================
# SEZIONE 5: Head Pose Estimation — Roll, Pitch, Yaw
# =============================================================================
# La postura della testa è uno dei segnali più attendibili di fatica al volante:
#   - Roll elevato  → testa che cade di lato (addormentamento)
#   - Pitch negativo → testa che si abbassa verso il petto (addormentamento)
#   - Yaw elevato   → testa ruotata (distrazione, specchietti, cellulare)
#
# Algoritmo: Perspective-n-Point (PnP) tramite cv2.solvePnP.
# Dati un insieme di punti 3D noti (modello canonico del viso) e i corrispondenti
# punti 2D nel frame, solvePnP stima la rotazione e traslazione della testa
# rispetto alla camera. La rotazione viene poi convertita in angoli di Eulero.
# =============================================================================

# Indici dei 6 landmark usati per la Head Pose Estimation.
# Selezionati per garantire distribuzione spaziale ottimale sul viso
# (copertura: area nasale, fronte, occhi, bocca, mento).
HEAD_POSE_LANDMARK_IDS: list[int] = [1, 152, 33, 263, 61, 291]
# 1   = naso (punto centrale di riferimento, origine del sistema)
# 152 = mento (estremo inferiore)
# 33  = angolo esterno occhio destro soggetto (lato destro frame)
# 263 = angolo esterno occhio sinistro soggetto (lato sinistro frame)
# 61  = angolo sinistro bocca
# 291 = angolo destro bocca

# Coordinate 3D corrispondenti nel modello canonico del viso (unità: mm).
# Sistema di riferimento: X positivo = destra, Y positivo = su,
# Z positivo = fuori dallo schermo (verso la camera).
# I valori sono derivati da misure antropometriche medie di un viso adulto.
HEAD_POSE_3D_REFS: np.ndarray = np.array(
    [
        [  0.0,    0.0,    0.0],  # 1   - naso: origine
        [  0.0, -330.0,  -65.0],  # 152 - mento
        [ 225.0,  170.0, -135.0], # 33  - occhio destro esterno
        [-225.0,  170.0, -135.0], # 263 - occhio sinistro esterno
        [ 150.0, -150.0, -125.0], # 61  - bocca sinistra
        [-150.0, -150.0, -125.0], # 291 - bocca destra
    ],
    dtype=np.float64,
)


def compute_head_pose(
    face_2d_points: np.ndarray,
    frame_width: int,
    frame_height: int,
) -> tuple:
    """
    Stima i tre angoli di Eulero (Roll, Pitch, Yaw) dell'orientazione della testa.

    Utilizza l'algoritmo Perspective-n-Point (PnP) di OpenCV: dati i 6 punti 2D
    nel frame e i corrispondenti 6 punti 3D del modello canonico del viso,
    calcola la matrice di rotazione R e il vettore di traslazione t che
    minimizzano l'errore di riproiezione. Da R vengono estratti gli angoli di Eulero.

    Args:
        face_2d_points (np.ndarray): Array shape (6, 2) in pixel con le coordinate
            2D dei 6 landmark in HEAD_POSE_LANDMARK_IDS, nello stesso ordine.
            Ottenuto tramite face_detector.extract_landmark_coords(result,
            HEAD_POSE_LANDMARK_IDS, frame_width, frame_height).
        frame_width (int): Larghezza del frame in pixel (usata per la camera matrix).
        frame_height (int): Altezza del frame in pixel.

    Returns:
        tuple: (roll, pitch, yaw, rot_vec, trans_vec, cam_matrix) dove:
            - roll (float): angolo di inclinazione laterale in gradi.
                Positivo = testa inclinata a destra, negativo = sinistra.
                |roll| > ROLL_THRESHOLD → indicatore di addormentamento.
            - pitch (float): angolo di inclinazione verticale in gradi.
                Negativo = testa abbassata, positivo = testa alzata.
                pitch < PITCH_THRESHOLD → indicatore di addormentamento/telefono.
            - yaw (float): angolo di rotazione orizzontale in gradi.
                Positivo = testa verso destra (camera), negativo = sinistra.
                |yaw| > YAW_THRESHOLD → indicatore di distrazione.
            - rot_vec: vettore di rotazione Rodrigues (per draw_pose_axes).
            - trans_vec: vettore di traslazione (per draw_pose_axes).
            - cam_matrix: matrice intrinseca approssimata (per draw_pose_axes).

    Note accademiche:
        La camera matrix è approssimata assumendo focale = frame_width (in pixel)
        e centro ottico = centro del frame. Questa è un'approssimazione ragionevole
        per webcam integrate (tipicamente f ≈ W per sensori con FOV ≈ 60°).
        Per risultati più precisi, si può usare cv2.calibrateCamera con pattern
        a scacchiera, ma per il rilevamento della fatica l'approssimazione è
        sufficiente (errore di stima angolare < 5° per rotazioni < ±30°).

    Riferimento algoritmico:
        Lepetit, V., Moreno-Noguer, F., Fua, P. (2009). "EPnP: An accurate
        O(n) solution to the PnP problem." IJCV.
    """
    # --- Camera Matrix Approssimata ---
    # La lunghezza focale in pixel è stimata uguale alla larghezza del frame:
    # approssimazione valida per webcam con FOV orizzontale ≈ 60°.
    focal_length = float(frame_width)
    cam_matrix = np.array(
        [
            [focal_length, 0.0, frame_width / 2.0],
            [0.0, focal_length, frame_height / 2.0],
            [0.0, 0.0, 1.0],
        ],
        dtype=np.float64,
    )

    # Coefficienti di distorsione nulli: assumiamo lente ideale senza aberrazioni.
    # Per webcam di qualità, questa approssimazione introduce errori minimi.
    dist_coeffs = np.zeros((4, 1), dtype=np.float64)

    # --- Risoluzione del problema PnP ---
    # cv2.solvePnP trova R e t che minimizzano: min Σ ||p2d_i - proj(R,t,p3d_i)||²
    # SOLVEPNP_ITERATIVE usa l'algoritmo di Levenberg-Marquardt per la minimizzazione.
    success, rot_vec, trans_vec = cv2.solvePnP(
        HEAD_POSE_3D_REFS,    # punti 3D del modello canonico
        face_2d_points,       # punti 2D nel frame corrente
        cam_matrix,
        dist_coeffs,
        flags=cv2.SOLVEPNP_ITERATIVE,
    )

    # Se solvePnP fallisce (es. punti collineari), restituiamo angoli nulli.
    if not success:
        return 0.0, 0.0, 0.0, None, None, cam_matrix

    # --- Conversione Rodrigues → Matrice di Rotazione ---
    # rot_vec è un vettore di rotazione compatto (3D): rappresenta l'asse di
    # rotazione con la norma uguale all'angolo in radianti (formula di Rodrigues).
    # cv2.Rodrigues lo converte nella matrice di rotazione 3×3.
    rot_matrix, _ = cv2.Rodrigues(rot_vec)

    # --- Estrazione Angoli di Eulero (convenzione ZYX) ---
    # Dalla matrice di rotazione R, estraiamo gli angoli di Eulero usando
    # le formule analitiche per la decomposizione ZYX (yaw-pitch-roll).
    # sy è la "singularità condizionale": sy ≈ 0 indica gimbal lock (pitch ≈ ±90°).
    sy = np.sqrt(rot_matrix[0, 0] ** 2 + rot_matrix[1, 0] ** 2)

    if sy > 1e-6:  # caso normale (non singolare)
        # Roll: rotazione attorno all'asse Z (inclinazione laterale)
        roll  = np.degrees(np.arctan2( rot_matrix[2, 1],  rot_matrix[2, 2]))
        # Pitch: rotazione attorno all'asse X (inclinazione verticale)
        pitch = np.degrees(np.arctan2(-rot_matrix[2, 0],  sy))
        # Yaw: rotazione attorno all'asse Y (rotazione orizzontale)
        yaw   = np.degrees(np.arctan2( rot_matrix[1, 0],  rot_matrix[0, 0]))
    else:  # caso singolare (gimbal lock): pitch ≈ ±90°
        roll  = np.degrees(np.arctan2(-rot_matrix[1, 2],  rot_matrix[1, 1]))
        pitch = np.degrees(np.arctan2(-rot_matrix[2, 0],  sy))
        yaw   = 0.0

    return float(roll), float(pitch), float(yaw), rot_vec, trans_vec, cam_matrix


def draw_head_pose_overlay(
    frame_bgr: np.ndarray,
    roll: float,
    pitch: float,
    yaw: float,
) -> None:
    """
    Sovrappone i valori degli angoli di Eulero (Roll, Pitch, Yaw) sul frame.

    Il colore di ogni angolo cambia in base al superamento delle soglie
    definite in config.py, fornendo feedback visivo immediato.

    Codice colore:
      - Verde:   angolo nei limiti normali.
      - Giallo:  angolo vicino alla soglia (≥ 80% della soglia).
      - Rosso:   angolo supera la soglia → stato di allerta.

    Args:
        frame_bgr (np.ndarray): Frame BGR modificato IN PLACE.
        roll (float): Angolo di roll in gradi.
        pitch (float): Angolo di pitch in gradi.
        yaw (float): Angolo di yaw in gradi.

    Returns:
        None
    """
    # Funzione helper per determinare il colore in base alla soglia.
    def _angle_color(value: float, threshold: float, inverted: bool = False) -> tuple:
        """Restituisce il colore BGR in base alla distanza dalla soglia."""
        if inverted:  # per pitch: soglia negativa, allerta se < threshold
            ratio = value / (threshold + 1e-6)
        else:         # per roll/yaw: soglia positiva, allerta se |value| > threshold
            ratio = abs(value) / (threshold + 1e-6)

        if ratio >= 1.0:
            return (0, 0, 255)    # Rosso: soglia superata
        elif ratio >= 0.8:
            return (0, 165, 255)  # Arancione: vicino alla soglia
        else:
            return (0, 255, 0)    # Verde: nella norma

    # Colori adattivi per ogni angolo.
    roll_color  = _angle_color(roll,  config.ROLL_THRESHOLD)
    pitch_color = _angle_color(pitch, config.PITCH_THRESHOLD, inverted=True)
    yaw_color   = _angle_color(yaw,   config.YAW_THRESHOLD)

    # Sfondo semitrasparente nell'angolo in alto a destra del frame.
    frame_h, frame_w = frame_bgr.shape[:2]
    cv2.rectangle(frame_bgr, (frame_w - 210, 5), (frame_w - 5, 100), (0, 0, 0), -1)

    # Testi degli angoli con valori formattati a 1 decimale.
    cv2.putText(frame_bgr, f"Roll:  {roll:+.1f}deg",
                (frame_w - 205, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.55, roll_color, 2)
    cv2.putText(frame_bgr, f"Pitch: {pitch:+.1f}deg",
                (frame_w - 205, 58), cv2.FONT_HERSHEY_SIMPLEX, 0.55, pitch_color, 2)
    cv2.putText(frame_bgr, f"Yaw:   {yaw:+.1f}deg",
                (frame_w - 205, 88), cv2.FONT_HERSHEY_SIMPLEX, 0.55, yaw_color, 2)


def draw_pose_axes(
    frame_bgr: np.ndarray,
    rot_vec: np.ndarray,
    trans_vec: np.ndarray,
    cam_matrix: np.ndarray,
    nose_2d_point: np.ndarray,
) -> None:
    """
    Disegna i tre assi 3D (X, Y, Z) sul naso del soggetto per visualizzare
    l'orientazione stimata della testa in modo intuitivo.

    Proietta i vettori degli assi 3D nel sistema di riferimento del viso
    sul piano dell'immagine usando cv2.projectPoints.

    Colori degli assi (convenzione standard computer vision):
      - Rosso  → asse X (verso destra nel sistema del viso)
      - Verde  → asse Y (verso il basso nel sistema camera = verso la fronte)
      - Blu    → asse Z (fuori dallo schermo = verso la camera)

    Args:
        frame_bgr (np.ndarray): Frame BGR modificato IN PLACE.
        rot_vec: Vettore di rotazione Rodrigues da compute_head_pose.
        trans_vec: Vettore di traslazione da compute_head_pose.
        cam_matrix: Matrice intrinseca da compute_head_pose.
        nose_2d_point (np.ndarray): Coordinate 2D pixel del naso (landmark 1),
            usate come origine degli assi disegnati sul frame.

    Returns:
        None
    """
    # Definiamo i 3 vettori asse in coordinate 3D del modello del viso.
    # La lunghezza (500.0 unità) è scelta per essere visibile nel frame.
    axis_3d = np.float32(
        [
            [500, 0, 0],   # asse X (→ destra)
            [0, 500, 0],   # asse Y (→ basso nel sistema camera)
            [0, 0, 500],   # asse Z (→ verso la camera)
        ]
    )

    # Proiettiamo i punti finali degli assi 3D sul piano immagine 2D.
    # cv2.projectPoints applica: p2d = cam_matrix · (R · p3d + t)
    axis_2d, _ = cv2.projectPoints(
        axis_3d, rot_vec, trans_vec, cam_matrix, np.zeros((4, 1))
    )

    # Origine degli assi: coordinate pixel del naso (convertite da float a int).
    origin = tuple(nose_2d_point.astype(int))

    # Disegniamo i tre assi come frecce colorate partenti dal naso.
    # cv2.arrowedLine disegna una linea con punta a freccia al punto finale.
    cv2.arrowedLine(frame_bgr, origin,
                    tuple(axis_2d[0].ravel().astype(int)), (0, 0, 255), 2, tipLength=0.2)  # X rosso
    cv2.arrowedLine(frame_bgr, origin,
                    tuple(axis_2d[1].ravel().astype(int)), (0, 255, 0), 2, tipLength=0.2)  # Y verde
    cv2.arrowedLine(frame_bgr, origin,
                    tuple(axis_2d[2].ravel().astype(int)), (255, 0, 0), 2, tipLength=0.2)  # Z blu


# =============================================================================
# SEZIONE 6: Gaze Direction — Direzione dello Sguardo
# =============================================================================
# Il gaze detection stima la direzione dello sguardo misurando la posizione
# relativa dell'iride (centri landmark 468 e 473) rispetto ai bordi delle
# palpebre superiore e inferiore.
#
# Il modello face_landmarker.task include i 10 landmark dell'iride (468-477):
#   - Right iris: 468 (centro), 469, 470, 471, 472 (top, right, bottom, left)
#   - Left iris:  473 (centro), 474, 475, 476, 477 (top, right, bottom, left)
#
# Metrica: GAZE RATIO VERTICALE
#   gaze_vert = (iris_center_y - eyelid_top_y) / (eyelid_bottom_y - eyelid_top_y)
#   Interpretazione:
#     gaze_vert ≈ 0.5 → sguardo dritto (neutro)
#     gaze_vert > 0.68 (GAZE_DOWN_THRESHOLD) → sguardo verso il basso (es. telefono)
#     gaze_vert < 0.3  → sguardo verso l'alto
# =============================================================================

# Landmark del centro dell'iride DESTRA e SINISTRA.
# Parte dei 10 landmark iris aggiuntivi del modello face_landmarker.task.
RIGHT_IRIS_CENTER: int = 468
LEFT_IRIS_CENTER:  int = 473

# Landmark dei bordi centrali delle palpebre per calcolare la "finestra" dell'occhio.
# Il gaze ratio misura dove si trova l'iride in questa finestra verticale.
RIGHT_EYE_TOP_MID: int = 159   # centro del bordo palpebra superiore, occhio destro
RIGHT_EYE_BOT_MID: int = 145   # centro del bordo palpebra inferiore, occhio destro
LEFT_EYE_TOP_MID:  int = 386   # centro del bordo palpebra superiore, occhio sinistro
LEFT_EYE_BOT_MID:  int = 374   # centro del bordo palpebra inferiore, occhio sinistro


def compute_gaze(
    result,
    frame_height: int,
    face_index: int = 0,
) -> tuple:
    """
    Calcola il Gaze Ratio verticale per entrambi gli occhi.

    Il Gaze Ratio verticale misura la posizione normalizzata del centro
    dell'iride rispetto alla "finestra" verticale definita dai bordi delle
    palpebre superiore e inferiore.

    Formula per ogni occhio:

        gaze_vert = (iris_y - top_y) / (bottom_y - top_y)

    dove le coordinate y sono in pixel (asse Y verso il basso nell'immagine).

    Args:
        result: FaceLandmarkerResult da process_frame. Deve contenere i
            478 landmark (468 face + 10 iris) del modello face_landmarker.task.
        frame_height (int): Altezza del frame in pixel (per de-normalizzazione).
        face_index (int): Indice del viso nella lista (0 = primo viso).

    Returns:
        tuple: (gaze_vert_right, gaze_vert_left, gaze_vert_avg) dove:
            - gaze_vert_right (float): Gaze ratio verticale occhio destro.
            - gaze_vert_left (float): Gaze ratio verticale occhio sinistro.
            - gaze_vert_avg (float): Media dei due ratio: valore usato per il
              confronto con GAZE_DOWN_THRESHOLD nel Modulo C.

    Note accademiche:
        Il gaze ratio è calcolato solo sulla componente verticale perché:
        1. La lettura del telefono (use case principale) produce uno sguardo
           prevalentemente VERSO IL BASSO.
        2. La componente orizzontale sarebbe ridondante con lo YAW della head pose
           (quando si guarda di lato si ruota anche la testa).
        3. Il gaze verticale è robusto alle rotazioni della testa grazie alla
           normalizzazione per l'altezza della fessura palpebrale (che rimane
           approssimativamente costante durante la rotazione della testa).

    Interpretazione del risultato:
        - gaze_vert_avg ≈ 0.50 → sguardo dritto in avanti (neutro)
        - gaze_vert_avg > 0.68 → sguardo verso il basso (telefono/cruscotto)
        - gaze_vert_avg < 0.30 → sguardo verso l'alto
    """
    face_lm = result.face_landmarks[face_index]

    # --- Occhio DESTRO ---
    # De-normalizziamo la coordinata Y dell'iride e dei bordi delle palpebre.
    # Usiamo solo la componente Y perché stiamo calcolando il gaze VERTICALE.
    right_iris_y = face_lm[RIGHT_IRIS_CENTER].y * frame_height
    right_top_y  = face_lm[RIGHT_EYE_TOP_MID].y * frame_height
    right_bot_y  = face_lm[RIGHT_EYE_BOT_MID].y * frame_height

    # Gaze ratio verticale occhio destro.
    # +1e-6 previene la divisione per zero se i bordi delle palpebre coincidono
    # (es. occhio completamente chiuso → EAR ≈ 0).
    gaze_vert_right = (right_iris_y - right_top_y) / (right_bot_y - right_top_y + 1e-6)

    # --- Occhio SINISTRO ---
    left_iris_y = face_lm[LEFT_IRIS_CENTER].y * frame_height
    left_top_y  = face_lm[LEFT_EYE_TOP_MID].y * frame_height
    left_bot_y  = face_lm[LEFT_EYE_BOT_MID].y * frame_height

    gaze_vert_left = (left_iris_y - left_top_y) / (left_bot_y - left_top_y + 1e-6)

    # --- Media tra i due occhi ---
    # La media riduce i falsi positivi da asimmetrie dell'illuminazione o
    # da lievi occlusioni di un occhio (es. luce laterale che crea riflessi).
    gaze_vert_avg = (gaze_vert_right + gaze_vert_left) / 2.0

    return float(gaze_vert_right), float(gaze_vert_left), float(gaze_vert_avg)


def draw_gaze_overlay(
    frame_bgr: np.ndarray,
    gaze_vert_avg: float,
) -> None:
    """
    Sovrappone l'indicatore di direzione dello sguardo sul frame BGR.

    Visualizza il valore numerico del gaze ratio verticale medio e
    un'icona testuale che indica la direzione dello sguardo rilevata.

    Args:
        frame_bgr (np.ndarray): Frame BGR modificato IN PLACE.
        gaze_vert_avg (float): Gaze ratio verticale medio (da compute_gaze).

    Returns:
        None
    """
    # Determiniamo la direzione e il colore in base al gaze ratio.
    if gaze_vert_avg > config.GAZE_DOWN_THRESHOLD:
        gaze_label = "SGUARDO: GIU' (telefono?)"
        gaze_color = (0, 0, 255)    # Rosso: allerta
    elif gaze_vert_avg < 0.30:
        gaze_label = "SGUARDO: SU"
        gaze_color = (0, 165, 255)  # Arancione: segnalazione
    else:
        gaze_label = "SGUARDO: DRITTO"
        gaze_color = (0, 255, 0)    # Verde: normale

    # Sfondo semitrasparente a metà altezza del frame (lato sinistro).
    cv2.rectangle(frame_bgr, (5, 80), (310, 130), (0, 0, 0), -1)

    # Etichetta della direzione dello sguardo.
    cv2.putText(
        frame_bgr, gaze_label,
        (10, 102), cv2.FONT_HERSHEY_SIMPLEX, 0.6, gaze_color, 2,
    )

    # Valore numerico del gaze ratio per calibrazione sperimentale.
    cv2.putText(
        frame_bgr, f"Gaze ratio: {gaze_vert_avg:.3f}",
        (10, 125), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (200, 200, 200), 1,
    )
