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

        Args:
            static_image_mode (bool): Se True, tratta ogni frame come immagine statica
                                     (rallenta ma è ideale per immagini singole).
                                     Se False, usa il tracciamento temporale dei video.
            max_num_faces (int): Numero massimo di volti da rilevare (default: 1).
            refine_landmarks (bool): Se True, abilita i landmark raffinati attorno ad
                                    occhi, labbra e iride (fondamentali per EAR/MAR).
            min_detection_confidence (float): Soglia minima di affidabilità del rilevamento.
            min_tracking_confidence (float): Soglia minima di affidabilità del tracciamento.
        """
        # Carichiamo la classe FaceMesh dal modulo di MediaPipe se disponibile
        try:
            self.mp_face_mesh = mp.solutions.face_mesh
            
            # Istanziamo il modello Face Mesh configurato con i parametri accademici corretti
            self.face_mesh = self.mp_face_mesh.FaceMesh(
                static_image_mode=static_image_mode,
                max_num_faces=max_num_faces,
                refine_landmarks=refine_landmarks,
                min_detection_confidence=min_detection_confidence,
                min_tracking_confidence=min_tracking_confidence
            )

            # Inizializziamo le utility grafiche per il disegno dei punti
            self.mp_draw = mp.solutions.drawing_utils
            self.mp_drawing_styles = mp.solutions.drawing_styles
            self.has_legacy_solutions = True
        except AttributeError:
            # Fallback accademico per ambienti Python >= 3.12 / 3.14 in cui
            # la libreria MediaPipe legacy 'solutions' non è installata/compilata.
            # Questo garantisce che la suite di validazione matematica possa
            # comunque girare e testare EAR e MAR.
            self.mp_face_mesh = None
            self.face_mesh = None
            self.mp_draw = None
            self.mp_drawing_styles = None
            self.has_legacy_solutions = False
            print("[INFO] Ambiente di tracciamento legacy MediaPipe 'solutions' non disponibile.")

    def get_landmarks(self, frame_rgb: np.ndarray, width: int, height: int) -> Optional[List[np.ndarray]]:
        """
        Elabora il frame RGB ed estrae le coordinate pixel dei landmark del primo volto rilevato.

        Moltiplica le coordinate normalizzate (0-1) restituite da MediaPipe per la larghezza
        e l'altezza del frame. Questa operazione di riscalamento rimuove la distorsione geometrica
        dovuta all'aspect ratio non quadrato dello schermo, rendendo i calcoli EAR e MAR indipendenti
        dalla risoluzione o proporzione del video.

        Args:
            frame_rgb (np.ndarray): Frame video pre-processato in formato RGB.
            width (int): Larghezza effettiva del frame in pixel.
            height (int): Altezza effettiva del frame in pixel.

        Returns:
            Optional[List[np.ndarray]]: Una lista di array NumPy (uno per ogni landmark con coordinate [x_px, y_px, z_px]),
                                        oppure None se non viene rilevato alcun volto nel frame.

        Scopo Accademico:
            Mostrare la necessità della normalizzazione geometrica inversa (riscalamento pixel)
            per evitare errori sistematici di misura nelle distanze euclidee tridimensionali.
        """
        # Se non abbiamo la libreria Face Mesh compilata (es. Python 3.14), non possiamo elaborare
        if not self.has_legacy_solutions or self.face_mesh is None:
            return None

        # Eseguiamo l'inferenza del modello Face Mesh sul frame RGB corrente
        results = self.face_mesh.process(frame_rgb)

        # Verifichiamo se MediaPipe ha rilevato almeno un volto
        if not results.multi_face_landmarks:
            return None

        # Estraiamo i landmark relativi al primo volto rilevato
        face_landmarks = results.multi_face_landmarks[0]

        # Lista che conterrà le coordinate riscalate in pixel
        pixel_landmarks = []

        # Iteriamo su tutti i landmark restituiti dal volto (solitamente 468 o 478 con refine)
        for lm in face_landmarks.landmark:
            # Moltiplichiamo x per la larghezza dell'immagine per ottenere il pixel X reale
            x_px = lm.x * width
            
            # Moltiplichiamo y per l'altezza dell'immagine per ottenere il pixel Y reale
            y_px = lm.y * height
            
            # Lo z rappresenta la profondità (distanza dal piano focale della fotocamera).
            # Viene riscalato storicamente utilizzando la stessa scala dell'asse x
            z_px = lm.z * width

            # Aggiungiamo il punto tridimensionale come array NumPy per facilitare il calcolo vettoriale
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

    def close(self) -> None:
        """
        Rilascia le risorse allocate dall'istanza di MediaPipe Face Mesh.
        """
        if self.has_legacy_solutions and self.face_mesh is not None:
            self.face_mesh.close()
