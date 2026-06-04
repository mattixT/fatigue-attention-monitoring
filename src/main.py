# =============================================================================
# main.py — Modulo A, B e C: Pipeline di Acquisizione, Estrazione e Allarmi
# =============================================================================
# Questo è il punto di ingresso principale dell'applicazione.
# Responsabilità di questo modulo:
#   1. Inizializzare la webcam tramite OpenCV (Modulo A).
#   2. Pre-processare e ridimensionare i frame video (Modulo A).
#   3. Istanziare il FaceMeshDetector ed estrarre i landmark (Modulo B).
#   4. Calcolare EAR e MAR in tempo reale (Modulo B).
#   5. Applicare la logica temporale sui frame consecutivi per abbattere i falsi
#      positivi dovuti ai battiti di ciglia fisiologici (Modulo C).
#   6. Riprodurre allarmi acustici non bloccanti e asincroni (Modulo C).
#   7. Renderizzare un'interfaccia utente standard a schermo con metriche e
#      allerta in formato testuale ad alto contrasto (Modulo C).
#
# Utilizzo da riga di comando:
#   python main.py                      → sessione completa (cambio label manuale)
#   python main.py --label 0            → mini-sessione "normal"
#   python main.py --label 1            → mini-sessione "drowsy"
#   python main.py --label 2            → mini-sessione "distracted"
#   python main.py --label 3            → mini-sessione "yawn"
#   python main.py --label drowsy       → equivalente a --label 1
#
# Compatibilità: Garantita cross-platform su macOS e Windows.
# =============================================================================

import sys
import argparse
import cv2
import time
import numpy as np

# Importiamo la configurazione centralizzata
import config

# Importiamo le utility cross-platform (es. allarme acustico asincrono)
from utils import play_alarm_sound

# Importiamo il rilevatore facciale basato su MediaPipe
from detector import FaceMeshDetector

# Importiamo il logger del Modulo D per la raccolta dati di training
from logger import SessionLogger, LABEL_MAP, LABEL_NAME_TO_ID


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
    """
    # Creiamo l'oggetto VideoCapture puntando all'indice della webcam.
    cap = cv2.VideoCapture(camera_index)

    # Verifichiamo immediatamente che il dispositivo sia stato aperto.
    if not cap.isOpened():
        print(
            f"[ERRORE] Impossibile aprire la webcam all'indice {camera_index}.\n"
            "Verificare che la webcam sia collegata e non usata da altre applicazioni."
        )
        sys.exit(1)

    # Impostiamo le proprietà fisiche della webcam
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
    cap.set(cv2.CAP_PROP_FPS, fps)

    # Leggiamo i valori effettivi impostati dall'hardware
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
        tuple[np.ndarray, np.ndarray]: Una coppia (frame_bgr, frame_rgb).
    """
    # Ridimensioniamo il frame alla risoluzione configurata usando l'interpolazione AREA
    frame_bgr = cv2.resize(
        frame,
        (config.FRAME_WIDTH, config.FRAME_HEIGHT),
        interpolation=cv2.INTER_AREA
    )

    # Convertiamo da BGR (formato nativo OpenCV) a RGB (richiesto da MediaPipe)
    frame_rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)

    return frame_bgr, frame_rgb


def release_resources(cap: cv2.VideoCapture, detector: FaceMeshDetector) -> None:
    """
    Rilascia tutte le risorse hardware, MediaPipe e chiude le finestre OpenCV.

    Args:
        cap (cv2.VideoCapture): L'oggetto VideoCapture da rilasciare.
        detector (FaceMeshDetector): L'istanza del detector MediaPipe da chiudere.
    """
    # Rilasciamo la webcam
    cap.release()

    # Rilasciamo le risorse interne di MediaPipe
    detector.close()

    # Chiudiamo tutte le finestre GUI aperte da OpenCV
    cv2.destroyAllWindows()

    print("[INFO] Risorse rilasciate. Programma terminato con successo.")


def parse_args() -> argparse.Namespace:
    """
    Analizza gli argomenti da riga di comando per configurare la sessione.

    Supporta l'argomento opzionale --label che permette di avviare una
    mini-sessione mono-label senza dover cambiare manualmente etichetta
    durante la registrazione.

    Valori accettati per --label:
      - Interi:  0 (normal), 1 (drowsy), 2 (distracted), 3 (yawn)
      - Stringhe: "normal", "drowsy", "distracted", "yawn"

    Returns:
        argparse.Namespace: Oggetto con l'attributo `label` (int o None).
    """
    parser = argparse.ArgumentParser(
        description="Driver Fatigue & Attention Monitoring System — Raccolta dati.",
        formatter_class=argparse.RawTextHelpFormatter,
        epilog=(
            "Esempi:\n"
            "  python main.py                   # Sessione completa (cambio label manuale)\n"
            "  python main.py --label 0         # Mini-sessione: solo 'normal'\n"
            "  python main.py --label drowsy    # Mini-sessione: solo 'drowsy'\n"
            "  python main.py --label 2         # Mini-sessione: solo 'distracted'\n"
        )
    )
    parser.add_argument(
        "--label",
        type=str,
        default=None,
        metavar="LABEL",
        help=(
            "Etichetta fissa per la mini-sessione mono-label.\n"
            "Accetta sia l'intero (0-3) sia il nome testuale:\n"
            "  0 / normal     → guida attenta\n"
            "  1 / drowsy     → fatica / colpo di sonno\n"
            "  2 / distracted → distrazione (testa/sguardo)\n"
            "  3 / yawn       → sbadiglio\n"
            "Se omesso, si avvia in modalità sessione completa."
        )
    )
    return parser.parse_args()


def resolve_label_arg(raw: str) -> int:
    """
    Converte il valore grezzo dell'argomento --label in un intero valido.

    Accetta sia la forma numerica ("0", "1", "2", "3") sia la forma
    testuale ("normal", "drowsy", "distracted", "yawn"), in modo da
    rendere il comando più leggibile per tutti i membri del gruppo.

    Args:
        raw (str): Stringa proveniente da argparse (es. "1" o "drowsy").

    Returns:
        int: L'indice numerico della label (0, 1, 2 o 3).

    Raises:
        SystemExit: Stampa un messaggio d'errore ed esce se il valore non
                    è riconoscibile come label valida.
    """
    # Proviamo prima a interpretare il valore come intero.
    try:
        label_id = int(raw)
        if label_id in LABEL_MAP:
            return label_id
    except ValueError:
        pass  # Non è un intero: proviamo con il nome testuale.

    # Proviamo a cercare il valore nella mappa inversa (nome → intero).
    # La ricerca è case-insensitive per comodità (es. "Drowsy" == "drowsy").
    label_lower = raw.lower()
    if label_lower in LABEL_NAME_TO_ID:
        return LABEL_NAME_TO_ID[label_lower]

    # Nessun match trovato: stampiamo l'errore e usciamo.
    print(
        f"[ERRORE] Valore --label non riconosciuto: '{raw}'.\n"
        f"         Valori accettati: {list(LABEL_MAP.keys())} "
        f"oppure {list(LABEL_MAP.values())}"
    )
    sys.exit(1)


def main() -> None:
    """
    Loop principale del sistema di monitoraggio integrato.

    Coordina la pipeline unificata dei moduli A, B e C:
      1. Analizza gli argomenti da riga di comando (--label per mini-sessioni).
      2. Inizializza la webcam (Modulo A) e il FaceMeshDetector (Modulo B).
      3. Inizializza i contatori consecutivi per EAR e MAR (Modulo C).
      4. Legge e preprocessa ciascun frame (Modulo A).
      5. Rileva i landmark facciali ed calcola EAR e MAR (Modulo B).
      6. Gestisce la logica temporale ed attiva gli allarmi asincroni (Modulo C).
      7. Renderizza l'interfaccia grafica standard con testi ad alto contrasto (Modulo C).
      8. Gestisce l'uscita pulita con il tasto 'q'.
    """
    # --- PARSING ARGOMENTI DA RIGA DI COMANDO ---
    # Determiniamo se siamo in modalità mini-sessione (--label specificata)
    # oppure in modalità sessione completa (nessun argomento).
    args = parse_args()

    # Convertiamo l'argomento grezzo in un intero valido (o None se non specificato).
    label_override: int | None = None
    if args.label is not None:
        label_override = resolve_label_arg(args.label)

    print("[INFO] Avvio del Driver Fatigue & Attention Monitoring System...")

    # --- INIZIALIZZAZIONE COMPONENTI (Moduli A e B) ---
    cap = initialize_camera(
        camera_index=config.CAMERA_INDEX,
        width=config.FRAME_WIDTH,
        height=config.FRAME_HEIGHT,
        fps=config.FRAME_RATE_TARGET
    )

    # Istanziamo il nostro detector facciale con MediaPipe
    detector = FaceMeshDetector(
        static_image_mode=False,
        max_num_faces=1,
        refine_landmarks=True,
        min_detection_confidence=0.5,
        min_tracking_confidence=0.5
    )

    # Inizializziamo il logger del Modulo D.
    # Se label_override è specificata, crea una mini-sessione mono-label
    # con nome file che include il suffisso della label (es. ..._drowsy.csv).
    # Se None, avvia una sessione completa con cambio label da tastiera.
    session_logger = SessionLogger(label_override=label_override)

    # --- INIZIALIZZAZIONE CONTATORI E STATI (Modulo C) ---

    # Contatori interni per tracciare i frame CONSECUTIVI in cui le metriche superano le soglie.
    # Fondamentale per la logica anti-falso-positivo richiesta dal professore.
    ear_consec_counter = 0
    mar_consec_counter = 0
    distraction_consec_counter = 0

    # Stato attivo dell'allarme per Fatica (Occhi Chiusi), Sbadiglio e Distrazione
    fatigue_alarm_active = False
    yawn_alarm_active = False
    distraction_alarm_active = False

    # Variabili per il calcolo del FPS effettivo a schermo
    prev_time = 0
    fps_display = 0.0

    print("[INFO] Sistema pronto. Inquadra il volto nella webcam.")
    print("[INFO] Premi il tasto 'q' sulla finestra video per uscire.")

    try:
        while True:
            # Acquisizione del frame dalla webcam
            ret, frame = cap.read()
            if not ret:
                print("[ERRORE] Impossibile leggere il frame dalla webcam. Interruzione loop.")
                break

            # --- PRE-PROCESSING (Modulo A) ---
            # frame_bgr -> usato per disegni OpenCV e rendering GUI
            # frame_rgb -> passato a MediaPipe per tracciare il volto
            frame_bgr, frame_rgb = preprocess_frame(frame)

            # --- ESTRAZIONE FEATURE (Modulo B) ---
            # Estraiamo l'elenco dei punti 3D scalati in pixel reali
            landmarks = detector.get_landmarks(
                frame_rgb=frame_rgb,
                width=config.FRAME_WIDTH,
                height=config.FRAME_HEIGHT
            )

            # --- ANALISI E LOGICA DI ALLARME (Modulo C) ---
            face_detected = landmarks is not None

            if face_detected:
                # 1. Calcoliamo EAR dell'occhio sinistro, destro e la media dei due
                ear_left, ear_right, ear_mean = detector.calculate_ear(landmarks)

                # 2. Calcoliamo MAR per valutare l'apertura delle labbra
                mar_val = detector.calculate_mar(landmarks)

                # 3. Calcoliamo posa della testa e direzione dello sguardo
                roll, pitch, yaw = detector.compute_head_pose(landmarks, config.FRAME_WIDTH, config.FRAME_HEIGHT)
                gaze_vert_avg, gaze_horiz_avg = detector.compute_gaze(landmarks)

                # 3. LOGICA TEMPORALE PER COLPO DI SONNO (FATICA)
                # Controlliamo se l'EAR medio è sceso sotto la soglia critica
                if ear_mean < config.EAR_THRESHOLD:
                    # Incrementiamo il contatore di frame consecutivi
                    ear_consec_counter += 1

                    # Se il conducente tiene gli occhi chiusi per un intervallo prolungato
                    # (più di EAR_CONSEC_FRAMES frame, es. 15 frame a 30 FPS ~ 0.5s)
                    if ear_consec_counter >= config.EAR_CONSEC_FRAMES:
                        # Attiviamo lo stato di allarme fatica
                        fatigue_alarm_active = True

                        # Riproduciamo il segnale acustico in background (asincrono e non bloccante)
                        # Frequenza acuta a 2200Hz per destare attenzione
                        play_alarm_sound(frequency=2200, duration_ms=300)
                else:
                    # Se l'EAR risale sopra la soglia, azzeriamo immediatamente il contatore.
                    # Questo garantisce che un normale battito di ciglia fisiologico (EAR basso
                    # per soli 5-10 frame) NON attivi mai l'allarme fatica, eliminando i falsi positivi!
                    ear_consec_counter = 0
                    fatigue_alarm_active = False

                # 4. LOGICA TEMPORALE PER LO SBADIGLIO (DISTRAZIONE)
                # Controlliamo se la bocca supera la soglia di apertura MAR
                if mar_val > config.MAR_THRESHOLD:
                    # Incrementiamo il contatore di frame consecutivi
                    mar_consec_counter += 1

                    # Se la bocca resta aperta continuativamente per più di MAR_CONSEC_FRAMES frame
                    # (es. 20 frame ~ 0.67s), confermiamo che si tratta di uno sbadiglio e non di parlato.
                    if mar_consec_counter >= config.MAR_CONSEC_FRAMES:
                        yawn_alarm_active = True

                        # Riproduciamo un suono a frequenza leggermente diversa (1600Hz)
                        play_alarm_sound(frequency=1600, duration_ms=300)
                else:
                    # Azzeriamo se il valore scende, filtrando movimenti veloci della bocca
                    mar_consec_counter = 0
                    yawn_alarm_active = False

                # 5. LOGICA TEMPORALE PER LA DISTRAZIONE (Posa + Sguardo)
                # Controlliamo se testa è ruotata, inclinata, abbassata, o lo sguardo è al telefono
                is_head_distracted = (
                    abs(yaw) > config.YAW_THRESHOLD or
                    abs(roll) > config.ROLL_THRESHOLD or
                    pitch < config.PITCH_THRESHOLD
                )

                # Logica di "Compensazione" (stile Tesla):
                # Le soglie sono state rese più stringenti (0.25 e 0.75) perché quando la testa
                # ruota, l'occhio si deforma in 2D falsando il calcolo.
                is_compensating = False
                if yaw > config.YAW_THRESHOLD and gaze_horiz_avg < 0.25:
                    is_compensating = True  # Testa a destra, sforzo oculare estremo a sinistra
                elif yaw < -config.YAW_THRESHOLD and gaze_horiz_avg > 0.75:
                    is_compensating = True  # Testa a sinistra, sforzo oculare estremo a destra
                elif pitch < config.PITCH_THRESHOLD and gaze_vert_avg < 0.35:
                    is_compensating = True  # Testa in giù, occhi molto in su

                is_distracted = (is_head_distracted and not is_compensating) or (gaze_vert_avg > config.GAZE_DOWN_THRESHOLD)

                if is_distracted:
                    distraction_consec_counter += 1

                    if distraction_consec_counter >= config.DISTRACTION_CONSEC_FRAMES:
                        distraction_alarm_active = True
                        # Suono di avviso basso e vibrante (es. 1000Hz)
                        play_alarm_sound(frequency=1000, duration_ms=400)
                else:
                    # LEAKY BUCKET: Invece di azzerare di botto a 0, facciamo "sgonfiare" il contatore.
                    # Questo stabilizza l'algoritmo se si balla sul limite della soglia.
                    distraction_consec_counter = max(0, distraction_consec_counter - 2)
                    if distraction_consec_counter == 0:
                        distraction_alarm_active = False

                # --- DISEGNO LANDMARK SUL VOLTO PER FEEDBACK VISIVO ---
                # Per mostrare all'utente che il Face Mesh sta tracciando correttamente,
                # disegniamo cerchietti colorati sui punti chiave usati nei calcoli.
                # Occhi (Verde/Rosso):
                eye_color = (0, 0, 255) if fatigue_alarm_active else (0, 255, 0)
                for idx in FaceMeshDetector.LEFT_EYE_INDICES:
                    pt = landmarks[idx]
                    cv2.circle(frame_bgr, (int(pt[0]), int(pt[1])), 2, eye_color, -1)
                for idx in FaceMeshDetector.RIGHT_EYE_INDICES:
                    pt = landmarks[idx]
                    cv2.circle(frame_bgr, (int(pt[0]), int(pt[1])), 2, eye_color, -1)

                # Bocca (Verde/Arancione):
                mouth_color = (0, 140, 255) if yawn_alarm_active else (0, 255, 0)
                # Disegniamo i punti orizzontali esterni
                for idx in FaceMeshDetector.MOUTH_HORIZ:
                    pt = landmarks[idx]
                    cv2.circle(frame_bgr, (int(pt[0]), int(pt[1])), 2, mouth_color, -1)
                # Disegniamo i punti verticali interni
                for p_top, p_bot in FaceMeshDetector.MOUTH_VERT_INDICES:
                    pt_t = landmarks[p_top]
                    pt_b = landmarks[p_bot]
                    cv2.circle(frame_bgr, (int(pt_t[0]), int(pt_t[1])), 2, mouth_color, -1)
                    cv2.circle(frame_bgr, (int(pt_b[0]), int(pt_b[1])), 2, mouth_color, -1)
            else:
                # Se il volto non viene rilevato, azzeriamo i contatori consecutivi
                # e mettiamo in allerta il sistema di puntamento
                ear_consec_counter = 0
                mar_consec_counter = 0
                distraction_consec_counter = 0
                fatigue_alarm_active = False
                yawn_alarm_active = False
                distraction_alarm_active = False

            # --- RENDERING INTERFACCIA UTENTE STANDARD (TESTUALE AD ALTO CONTRASTO) ---

            # 1. Indicatore dello Stato Generale (in alto a sinistra)
            if not face_detected:
                cv2.putText(frame_bgr, "STATO: VOLTO NON RILEVATO", (15, 35), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2, cv2.LINE_AA)
            elif fatigue_alarm_active:
                cv2.putText(frame_bgr, "STATO: ALLERTA FATICA / COLPO DI SONNO!", (15, 35), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2, cv2.LINE_AA)
            elif distraction_alarm_active:
                cv2.putText(frame_bgr, "STATO: DISTRAZIONE (SGUARDO/TESTA)!", (15, 35), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2, cv2.LINE_AA)
            elif yawn_alarm_active:
                cv2.putText(frame_bgr, "STATO: ALLERTA SBADIGLIO!", (15, 35), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 140, 255), 2, cv2.LINE_AA)
            else:
                cv2.putText(frame_bgr, "STATO: CONDUCENTE ATTENTO", (15, 35), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2, cv2.LINE_AA)

            # 2. Informazioni ed Indici (sul lato sinistro)
            if face_detected:
                # EAR Corrente
                ear_color = (0, 0, 255) if ear_mean < config.EAR_THRESHOLD else (0, 255, 0)
                cv2.putText(frame_bgr, f"EAR (Apertura Occhi): {ear_mean:.3f} / Soglia: {config.EAR_THRESHOLD}", (15, 75), cv2.FONT_HERSHEY_SIMPLEX, 0.55, ear_color, 2, cv2.LINE_AA)

                # MAR Corrente
                mar_color = (0, 140, 255) if mar_val > config.MAR_THRESHOLD else (0, 255, 0)
                cv2.putText(frame_bgr, f"MAR (Apertura Bocca): {mar_val:.3f} / Soglia: {config.MAR_THRESHOLD}", (15, 105), cv2.FONT_HERSHEY_SIMPLEX, 0.55, mar_color, 2, cv2.LINE_AA)

                # Pose e Gaze
                pose_color = (0, 0, 255) if is_head_distracted else (255, 255, 0)
                gaze_color = (0, 0, 255) if gaze_vert_avg > config.GAZE_DOWN_THRESHOLD else (255, 255, 0)
                cv2.putText(frame_bgr, f"Pitch: {pitch:.1f} | Yaw: {yaw:.1f}", (15, 135), cv2.FONT_HERSHEY_SIMPLEX, 0.5, pose_color, 1, cv2.LINE_AA)
                cv2.putText(frame_bgr, f"Gaze Vert: {gaze_vert_avg:.3f} | Horiz: {gaze_horiz_avg:.3f}", (15, 160), cv2.FONT_HERSHEY_SIMPLEX, 0.5, gaze_color, 1, cv2.LINE_AA)

                if is_compensating:
                    cv2.putText(frame_bgr, "[SGUARDO COMPENSATO]", (15, 185), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 1, cv2.LINE_AA)

                # Contatori consecutivi
                cv2.putText(frame_bgr, f"Frame Occhi Chiusi: {ear_consec_counter} / {config.EAR_CONSEC_FRAMES}", (15, 210), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1, cv2.LINE_AA)
                cv2.putText(frame_bgr, f"Frame Sbadigliando: {mar_consec_counter} / {config.MAR_CONSEC_FRAMES}", (15, 235), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1, cv2.LINE_AA)
                cv2.putText(frame_bgr, f"Frame Distratto: {distraction_consec_counter} / {config.DISTRACTION_CONSEC_FRAMES}", (15, 260), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1, cv2.LINE_AA)

            # --- CALCOLO E TRACCIAMENTO DEI FPS REALI ---
            curr_time = time.time()
            fps_display = 1.0 / (curr_time - prev_time + 1e-6)
            prev_time = curr_time

            # Visualizziamo i FPS effettivi in basso a sinistra in piccolo
            cv2.putText(
                frame_bgr,
                f"FPS: {fps_display:.1f}",
                (15, config.FRAME_HEIGHT - 15),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.4, (150, 150, 150), 1, cv2.LINE_AA
            )

            # --- BANNER ETICHETTA CORRENTE (Modulo D) ---
            # Mostriamo in basso a sinistra l'etichetta attiva e il numero totale di frame loggati.
            # I colori distinguono visivamente lo scenario corrente durante la registrazione.
            label_colors = {0: (180, 180, 180), 1: (0, 200, 255),
                            2: (0, 100, 255),   3: (255, 200, 0)}
            lbl_id    = session_logger.get_label()
            lbl_name  = session_logger.get_label_name().upper()
            lbl_color = label_colors[lbl_id]

            # In modalità mono-label aggiungiamo il suffisso "[LOCKED]" per
            # ricordare all'operatore che la label NON è modificabile da tastiera.
            locked_suffix = " [LOCKED]" if session_logger.is_label_locked else ""
            cv2.putText(
                frame_bgr,
                f"[REC] Label: {lbl_id}-{lbl_name}{locked_suffix}  frames: {session_logger.total_frames}",
                (15, config.FRAME_HEIGHT - 35),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.45, lbl_color, 1, cv2.LINE_AA
            )

            # Visualizzazione del frame in una finestra grafica standard
            cv2.imshow("Driver Fatigue & Attention Monitoring - AI LAB", frame_bgr)

            # --- GESTIONE TASTIERA ---
            # cv2.waitKey(1) restituisce il codice ASCII del tasto premuto.
            # Mascheriamo con 0xFF per compatibilità con sistemi a 64-bit.
            key = cv2.waitKey(1) & 0xFF

            # Tasto 'q': uscita pulita dal loop
            if key == ord('q'):
                print("[INFO] Tasto 'q' premuto. Chiusura pipeline...")
                break

            # Tasti 0-3: cambio etichetta manuale (Modulo D).
            # In modalità mono-label (is_label_locked=True), set_label() stamperà
            # un avviso e ignorerà la richiesta, senza modificare la label.
            elif key == ord('0'):
                session_logger.set_label(0)  # normal
            elif key == ord('1'):
                session_logger.set_label(1)  # drowsy
            elif key == ord('2'):
                session_logger.set_label(2)  # distracted
            elif key == ord('3'):
                session_logger.set_label(3)  # yawn

            # --- LOGGING MODULO D ---
            # Scriviamo una riga CSV per ogni frame processato.
            # I valori di default (0.0 / False) vengono usati quando il viso non è rilevato.
            session_logger.log_frame(
                face_detected=face_detected,
                ear_left=ear_left if face_detected else 0.0,
                ear_right=ear_right if face_detected else 0.0,
                ear_mean=ear_mean if face_detected else 0.0,
                mar=mar_val if face_detected else 0.0,
                roll=roll if face_detected else 0.0,
                pitch=pitch if face_detected else 0.0,
                yaw=yaw if face_detected else 0.0,
                gaze_vert=gaze_vert_avg if face_detected else 0.5,
                gaze_horiz=gaze_horiz_avg if face_detected else 0.5,
                ear_consec=ear_consec_counter,
                mar_consec=mar_consec_counter,
                distraction_consec=distraction_consec_counter,
                fatigue_alarm=fatigue_alarm_active,
                yawn_alarm=yawn_alarm_active,
                distraction_alarm=distraction_alarm_active,
            )

            # Flush su disco ogni 150 frame (~5 secondi a 30 FPS) per sicurezza.
            # Previene la perdita di dati in caso di interruzione improvvisa.
            if session_logger.total_frames % 150 == 0:
                session_logger.flush()

    except KeyboardInterrupt:
        print("[INFO] Interruzione da tastiera rilevata (Ctrl+C).")

    finally:
        # --- RILASCIO RISORSE E CHIUSURA LOGGER ---
        # Ordine: prima il logger (scrive le statistiche), poi webcam e MediaPipe.
        session_logger.close()
        release_resources(cap, detector)


if __name__ == "__main__":
    main()
