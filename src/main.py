# =============================================================================
# main.py — Pipeline Principale: Modulo A + Modulo B
# =============================================================================
# Questo è il punto di ingresso dell'intero sistema di monitoraggio.
# Responsabilità attualmente implementate:
#   [A] 1. Inizializzare la webcam e leggere i frame in un loop continuo.
#   [A] 2. Pre-processare ogni frame (ridimensionamento, BGR→RGB).
#   [B] 3. Rilevare i landmark facciali con MediaPipe Face Mesh.
#   [B] 4. Calcolare EAR (Eye Aspect Ratio) e MAR (Mouth Aspect Ratio).
#   [B] 5. Annotare il frame con i contorni e i valori metrici.
#   [ ] 6. [Placeholder] Logica temporale con buffer deque (Modulo C).
#   [ ] 7. [Placeholder] Logging CSV (Modulo D).
#
# Compatibilità: macOS e Windows (nessuna dipendenza OS-specifica in uso qui).
# =============================================================================

import sys
import cv2
import numpy as np

# Importiamo la configurazione centralizzata (soglie, risoluzione, ecc.).
import config

# Importiamo il Modulo B: FaceDetector, funzioni EAR/MAR e visualizzazione.
import detector


def initialize_camera(camera_index: int, width: int, height: int, fps: int) -> cv2.VideoCapture:
    """
    Inizializza e configura la webcam tramite OpenCV.

    Apre il dispositivo di acquisizione video all'indice specificato e imposta
    la risoluzione e il frame rate desiderati. Verifica che l'apertura sia
    avvenuta con successo prima di restituire l'oggetto.

    Args:
        camera_index (int): Indice della webcam (0 = prima disponibile).
        width (int): Larghezza desiderata del frame in pixel.
        height (int): Altezza desiderata del frame in pixel.
        fps (int): Frame per secondo target richiesti al dispositivo.

    Returns:
        cv2.VideoCapture: Oggetto VideoCapture aperto e configurato.

    Raises:
        SystemExit: Termina il programma se la webcam non è accessibile.

    Note accademiche:
        OpenCV utilizza i codici CAP_PROP_* per impostare le proprietà del
        dispositivo di acquisizione. Non tutti i valori sono garantiti:
        la webcam potrebbe usare il valore più vicino supportato dall'hardware.
    """
    # Creiamo l'oggetto VideoCapture puntando all'indice della webcam.
    # cv2.VideoCapture(0) apre il primo dispositivo video trovato nel sistema.
    cap = cv2.VideoCapture(camera_index)

    # Verifichiamo immediatamente che il dispositivo sia stato aperto.
    # Se la webcam è occupata da un'altra app o non esiste, isOpened() ritorna False.
    if not cap.isOpened():
        print(
            f"[ERRORE] Impossibile aprire la webcam all'indice {camera_index}.\n"
            "Verificare che la webcam sia collegata e non usata da altre applicazioni."
        )
        sys.exit(1)

    # Impostiamo la larghezza del frame richiesta.
    # CAP_PROP_FRAME_WIDTH è la costante OpenCV per la proprietà "larghezza".
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)

    # Impostiamo l'altezza del frame richiesta.
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)

    # Impostiamo il frame rate target.
    # Nota: su alcune webcam questa impostazione viene ignorata dall'hardware.
    cap.set(cv2.CAP_PROP_FPS, fps)

    # Leggiamo i valori effettivi impostati dalla webcam (potrebbero differire
    # dai valori richiesti a causa dei limiti hardware del dispositivo).
    actual_width = cap.get(cv2.CAP_PROP_FRAME_WIDTH)
    actual_height = cap.get(cv2.CAP_PROP_FRAME_HEIGHT)
    actual_fps = cap.get(cv2.CAP_PROP_FPS)

    print(
        f"[INFO] Webcam inizializzata correttamente.\n"
        f"       Risoluzione effettiva: {int(actual_width)}x{int(actual_height)} px\n"
        f"       FPS effettivi:         {actual_fps:.1f}"
    )

    return cap


def preprocess_frame(frame: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """
    Pre-processa un singolo frame BGR proveniente da OpenCV.

    Esegue due operazioni fondamentali:
      1. Ridimensionamento alla risoluzione target definita in config.py.
      2. Conversione dello spazio colore da BGR (OpenCV) a RGB (MediaPipe).

    Restituisce ENTRAMBE le versioni: BGR per la visualizzazione con OpenCV
    e RGB per l'inferenza con MediaPipe.

    Args:
        frame (np.ndarray): Frame grezzo in formato BGR letto da VideoCapture,
                            con shape (H, W, 3).

    Returns:
        tuple[np.ndarray, np.ndarray]: Una coppia (frame_bgr, frame_rgb) dove:
            - frame_bgr: frame ridimensionato in BGR, usato per il rendering
                         delle annotazioni e la visualizzazione a schermo.
            - frame_rgb: frame ridimensionato in RGB, passato a MediaPipe
                         per l'estrazione dei landmark facciali.

    Note accademiche:
        OpenCV adotta storicamente la convenzione BGR perché era lo standard
        delle librerie di imaging degli anni '90. MediaPipe invece segue la
        convenzione moderna RGB. La conversione è obbligatoria per garantire
        la corretta interpretazione dei canali da parte del Face Mesh.
    """
    # Ridimensioniamo il frame alla risoluzione configurata.
    # cv2.INTER_AREA è l'algoritmo di interpolazione migliore per ridurre
    # le dimensioni (downscaling): preserva meglio i dettagli rispetto a INTER_LINEAR.
    frame_bgr = cv2.resize(
        frame,
        (config.FRAME_WIDTH, config.FRAME_HEIGHT),
        interpolation=cv2.INTER_AREA
    )

    # Convertiamo da BGR (formato nativo OpenCV) a RGB (richiesto da MediaPipe).
    # Senza questa conversione, i colori risultano invertiti e il Face Mesh
    # potrebbe non rilevare correttamente il viso o i landmark.
    frame_rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)

    return frame_bgr, frame_rgb


def release_resources(cap: cv2.VideoCapture) -> None:
    """
    Rilascia tutte le risorse hardware e chiude le finestre OpenCV.

    È fondamentale chiamare questa funzione alla fine del programma (o in caso
    di eccezione) per evitare che la webcam rimanga "occupata" e inaccessibile
    ad altre applicazioni anche dopo la chiusura del processo.

    Args:
        cap (cv2.VideoCapture): L'oggetto VideoCapture da rilasciare.

    Returns:
        None
    """
    # Rilasciamo l'oggetto VideoCapture, liberando l'accesso hardware alla webcam.
    cap.release()

    # Chiudiamo tutte le finestre GUI aperte da OpenCV (cv2.imshow).
    # Senza questa chiamata, le finestre potrebbero restare aperte a schermo.
    cv2.destroyAllWindows()

    print("[INFO] Risorse rilasciate. Programma terminato.")


def main() -> None:
    """
    Loop principale del sistema di monitoraggio della fatica.

    Coordina l'intera pipeline:
      1. [A] Inizializzazione della webcam.
      2. [B] Inizializzazione di MediaPipe Face Mesh.
      3. [A] Pre-processing di ogni frame (resize, BGR→RGB).
      4. [B] Rilevamento landmark facciali (Face Mesh).
      5. [B] Calcolo EAR medio e MAR.
      6. [B] Annotazione diagnostica del frame.
      7. [Placeholder] Logica temporale buffer deque (Modulo C).
      8. [Placeholder] Logging CSV (Modulo D).

    Il loop termina alla pressione del tasto 'q' oppure in caso di errore
    di lettura della webcam. Il blocco try/finally garantisce che le risorse
    vengano sempre rilasciate correttamente, incluso MediaPipe Face Mesh.

    Returns:
        None
    """
    # --- FASE 1: Inizializzazione Webcam (Modulo A) ---
    # Apriamo la webcam con i parametri definiti in config.py.
    cap = initialize_camera(
        camera_index=config.CAMERA_INDEX,
        width=config.FRAME_WIDTH,
        height=config.FRAME_HEIGHT,
        fps=config.FRAME_RATE_TARGET
    )

    # --- FASE 2: Inizializzazione MediaPipe Face Mesh (Modulo B) ---
    # Creiamo un'istanza di FaceDetector con i parametri di default.
    # static_image_mode=False attiva il tracker Kalman tra frame consecutivi
    # (modalità video), che è più efficiente rispetto al rilevamento indipendente
    # per ogni frame (modalità immagine statica).
    face_detector = detector.FaceDetector(
        num_faces=1,
        min_detection_confidence=0.5,
        min_tracking_confidence=0.5,
        output_face_blendshapes=False,
    )

    print("[INFO] Sistema avviato. Premi 'q' per uscire.")

    # Usiamo try/finally per garantire il rilascio delle risorse anche in
    # caso di eccezione non gestita (es. errore di runtime, Ctrl+C).
    # Il finally chiude ENTRAMBE le risorse: webcam E MediaPipe Face Mesh.
    try:
        # --- FASE 2: Loop di acquisizione continua ---
        while True:
            # Leggiamo un frame dalla webcam.
            # cap.read() restituisce una tupla (ret, frame):
            #   - ret: booleano, True se la lettura ha avuto successo.
            #   - frame: array NumPy con il frame in formato BGR, o None se ret=False.
            ret, frame = cap.read()

            # Controlliamo se la lettura è fallita (es. webcam disconnessa).
            if not ret:
                print("[ERRORE] Impossibile leggere il frame dalla webcam. Uscita.")
                break

            # --- FASE 3: Pre-processing (Modulo A) ---
            # Ridimensioniamo e convertiamo il frame.
            # frame_bgr → usato per visualizzare annotazioni a schermo.
            # frame_rgb → sarà passato a MediaPipe nel Modulo B.
            frame_bgr, frame_rgb = preprocess_frame(frame)

            # ----------------------------------------------------------------
            # MODULO B — Rilevamento Landmark e Calcolo Metriche
            # ----------------------------------------------------------------

            # Passiamo il frame_rgb al Face Mesh per l'inferenza.
            # process_frame restituisce i Results di MediaPipe oppure None
            # se nel frame non è stato rilevato alcun viso.
            results = face_detector.process_frame(frame_rgb)

            if results is not None:
                # Nella Tasks API il risultato è FaceLandmarkerResult.
                # Passiamo direttamente `results` alle funzioni del detector,
                # che internamente accedono a results.face_landmarks[face_index].

                # --- Estrazione Coordinate Pixel ---
                # Convertiamo le coordinate normalizzate [0.0, 1.0] di MediaPipe
                # in coordinate pixel assolute, necessarie per np.linalg.norm.
                right_eye_coords = face_detector.extract_eye_coords(
                    results,
                    detector.RIGHT_EYE_LANDMARKS,
                    config.FRAME_WIDTH,
                    config.FRAME_HEIGHT,
                )
                left_eye_coords = face_detector.extract_eye_coords(
                    results,
                    detector.LEFT_EYE_LANDMARKS,
                    config.FRAME_WIDTH,
                    config.FRAME_HEIGHT,
                )
                mouth_coords = face_detector.extract_mouth_coords(
                    results,
                    detector.MOUTH_LANDMARKS,
                    config.FRAME_WIDTH,
                    config.FRAME_HEIGHT,
                )

                # --- Calcolo EAR e MAR ---
                # Calcoliamo l'EAR per ogni occhio separatamente, poi la media.
                # La media riduce i falsi positivi da asimmetrie fisiologiche.
                ear_right = detector.compute_ear(right_eye_coords)
                ear_left  = detector.compute_ear(left_eye_coords)
                ear       = detector.compute_avg_ear(ear_right, ear_left)

                # Calcoliamo il MAR per rilevare l'apertura della bocca.
                mar = detector.compute_mar(mouth_coords)

                # --- HEAD POSE ESTIMATION (Roll / Pitch / Yaw) ---
                # Estraiamo i 6 landmark per la stima della posa della testa.
                pose_2d_points = face_detector.extract_landmark_coords(
                    results,
                    detector.HEAD_POSE_LANDMARK_IDS,
                    config.FRAME_WIDTH,
                    config.FRAME_HEIGHT,
                )
                # cv2.solvePnP restituisce gli angoli di Eulero in gradi.
                roll, pitch, yaw, rot_vec, trans_vec, cam_matrix = \
                    detector.compute_head_pose(
                        pose_2d_points, config.FRAME_WIDTH, config.FRAME_HEIGHT
                    )

                # --- GAZE DIRECTION (Direzione dello Sguardo) ---
                # Calcoliamo la posizione dell'iride rispetto alle palpebre.
                # Richiede i landmark iris (468-477) del modello face_landmarker.task.
                _, _, gaze_vert_avg = detector.compute_gaze(
                    results, config.FRAME_HEIGHT
                )

                # --- Annotazione Visiva del Frame (debug diagnostico) ---
                # Contorni occhi con colore adattivo (verde=aperto, rosso=chiuso).
                detector.draw_eye_contours(
                    frame_bgr, results,
                    config.FRAME_WIDTH, config.FRAME_HEIGHT, ear
                )
                # Contorno bocca con colore adattivo.
                detector.draw_mouth_contour(
                    frame_bgr, results,
                    config.FRAME_WIDTH, config.FRAME_HEIGHT, mar
                )
                # Overlay EAR / MAR in alto a sinistra.
                detector.draw_metrics_overlay(frame_bgr, ear, mar)

                # Overlay Roll / Pitch / Yaw in alto a destra.
                detector.draw_head_pose_overlay(frame_bgr, roll, pitch, yaw)

                # Overlay direzione sguardo sotto EAR/MAR.
                detector.draw_gaze_overlay(frame_bgr, gaze_vert_avg)

                # Assi 3D sul naso (coordinata 2D del naso = pose_2d_points[0]).
                # Visualizzazione intuitiva dell'orientamento stimato della testa.
                if rot_vec is not None:
                    detector.draw_pose_axes(
                        frame_bgr, rot_vec, trans_vec, cam_matrix, pose_2d_points[0]
                    )

            else:
                # Nessun viso rilevato: mostriamo un avviso visivo sul frame.
                # In assenza di landmark, tutte le metriche sono indefinite.
                ear, mar = 0.0, 0.0
                roll, pitch, yaw = 0.0, 0.0, 0.0
                gaze_vert_avg = 0.5
                detector.draw_no_face_warning(frame_bgr)

            # ----------------------------------------------------------------
            # [PLACEHOLDER - MODULO C]
            # Qui verrà inserita la logica temporale con buffer deque.
            # Segnali disponibili per il Modulo C:
            #   ear            → chiusura occhi (EAR medio)
            #   mar            → apertura bocca (MAR)
            #   roll           → inclinazione laterale testa
            #   pitch          → abbassamento testa (valori negativi = sonno)
            #   yaw            → rotazione orizzontale (distrazione)
            #   gaze_vert_avg  → direzione sguardo verticale (giù = telefono)
            #
            # Esempio logica futura:
            #   ear_buffer.append(ear)
            #   if mean(ear_buffer) < EAR_THRESHOLD → ALLERTA colpo di sonno
            #   if mar_counter > MAR_CONSEC_FRAMES  → ALLERTA sbadiglio
            #   if abs(roll) > ROLL_THRESHOLD       → ALLERTA testa inclinata
            #   if pitch < PITCH_THRESHOLD          → ALLERTA testa abbassata
            #   if gaze_vert_avg > GAZE_DOWN_THRESHOLD → ALLERTA sguardo basso
            # ----------------------------------------------------------------

            # ----------------------------------------------------------------
            # [PLACEHOLDER - MODULO D]
            # Qui verranno loggati i valori EAR/MAR e gli eventi rilevati
            # in un file CSV per l'analisi sperimentale.
            # ----------------------------------------------------------------

            # Mostriamo il frame (per ora non annotato) in una finestra GUI.
            # Il titolo della finestra è descrittivo per chiarezza.
            # Aggiorniamo il titolo della finestra per riflettere i moduli attivi.
            cv2.imshow("Driver Fatigue Monitor — Mod. A+B (EAR/MAR | Head Pose | Gaze)", frame_bgr)

            # Attendiamo 1 ms per un eventuale input da tastiera.
            # Se l'utente preme 'q', usciamo dal loop in modo pulito.
            # cv2.waitKey restituisce il codice ASCII del tasto premuto (ord('q') = 113).
            if cv2.waitKey(1) & 0xFF == ord('q'):
                print("[INFO] Tasto 'q' premuto. Uscita dal loop.")
                break

    finally:
        # --- FASE 4: Pulizia Risorse ---
        # Il blocco finally viene eseguito SEMPRE (uscita normale o eccezione).
        # Ordine di rilascio: prima MediaPipe (GPU/CPU), poi la webcam (hardware).

        # Rilasciamo le risorse di MediaPipe Face Mesh.
        face_detector.close()

        # Rilasciamo la webcam e chiudiamo le finestre OpenCV.
        release_resources(cap)


# Punto di ingresso standard Python.
# "__main__" assicura che main() venga chiamata solo quando il file viene
# eseguito direttamente (non quando viene importato come modulo).
if __name__ == "__main__":
    main()
