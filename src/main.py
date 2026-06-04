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
import pickle
import pandas as pd
from collections import deque
from pathlib import Path

# Importiamo la configurazione centralizzata
import config

# Importiamo le utility cross-platform (es. allarme acustico asincrono)
from utils import play_alarm_sound

# Importiamo il rilevatore facciale basato su MediaPipe
from detector import FaceMeshDetector

# Importiamo il logger del Modulo D per la raccolta dati di training
# (Non lo usiamo più in main.py, l'abbiamo spostato in auto_collector.py)
# from logger import SessionLogger, LABEL_MAP, LABEL_NAME_TO_ID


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
    Analizza gli argomenti da riga di comando per configurare l'esecuzione.
    """
    parser = argparse.ArgumentParser(
        description="Driver Fatigue & Attention Monitoring System — Demo Live.",
        formatter_class=argparse.RawTextHelpFormatter
    )
    parser.add_argument(
        "--mode",
        type=str,
        default="cv",
        choices=["cv", "ml"],
        help="Modalità di esecuzione: 'cv' (soglie geometriche) o 'ml' (Random Forest su finestre temporali)."
    )
    return parser.parse_args()


def main() -> None:
    """
    Loop principale del sistema di monitoraggio integrato.

    Coordina la pipeline unificata dei moduli A, B e C:
      1. Analizza gli argomenti da riga di comando (--mode cv o ml).
      2. Inizializza la webcam (Modulo A) e il FaceMeshDetector (Modulo B).
      3. Legge e preprocessa ciascun frame (Modulo A).
      4. Rileva i landmark facciali ed calcola EAR e MAR (Modulo B).
      5. Gestisce la logica (CV fissa o ML) ed attiva gli allarmi asincroni (Modulo C).
      6. Renderizza l'interfaccia grafica standard con testi ad alto contrasto.
      7. Gestisce l'uscita pulita con il tasto 'q'.
    """
    # --- PARSING ARGOMENTI DA RIGA DI COMANDO ---
    args = parse_args()

    print(f"[INFO] Avvio del Driver Fatigue & Attention Monitoring System in modalità: {args.mode.upper()}")

    # --- CARICAMENTO MODELLO ML (SE RICHIESTO) ---
    rf_model = None
    if args.mode == "ml":
        model_path = Path(__file__).parent.parent / "models" / "rf_model.pkl"
        if not model_path.exists():
            print(f"[ERRORE] Modello ML non trovato in {model_path}. Eseguire prima src/train_model.py.")
            sys.exit(1)
        with open(model_path, "rb") as f:
            rf_model = pickle.load(f)
        print("[INFO] Modello Random Forest caricato con successo per l'inferenza real-time.")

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

    # --- INIZIALIZZAZIONE CONTATORI E STATI (Modulo C) ---

    # Contatori interni per tracciare i frame CONSECUTIVI in cui le metriche superano le soglie.
    # Fondamentale per la logica anti-falso-positivo richiesta dal professore.
    ear_consec_counter = 0
    mar_consec_counter = 0
    distraction_consec_counter = 0

    # Buffer temporale per la modalità ML
    window_size = 15
    temporal_buffer = deque(maxlen=window_size)
    ml_confidence_str = ""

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

                # Calcolo distrazione base usato sia da UI che da CV mode
                is_head_distracted = (
                    abs(yaw) > config.YAW_THRESHOLD or
                    abs(roll) > config.ROLL_THRESHOLD or
                    pitch < config.PITCH_THRESHOLD
                )

                is_compensating = False
                if yaw > config.YAW_THRESHOLD and gaze_horiz_avg < 0.25:
                    is_compensating = True
                elif yaw < -config.YAW_THRESHOLD and gaze_horiz_avg > 0.75:
                    is_compensating = True
                elif pitch < config.PITCH_THRESHOLD and gaze_vert_avg < 0.35:
                    is_compensating = True

                is_distracted = (is_head_distracted and not is_compensating) or (gaze_vert_avg > config.GAZE_DOWN_THRESHOLD)

                # --- AGGIORNAMENTO CONTATORI (Visivo per tutti, Logico solo per CV) ---
                if ear_mean < config.EAR_THRESHOLD:
                    ear_consec_counter += 1
                else:
                    ear_consec_counter = 0

                if mar_val > config.MAR_THRESHOLD:
                    mar_consec_counter += 1
                else:
                    mar_consec_counter = 0

                if is_distracted:
                    distraction_consec_counter += 1
                else:
                    distraction_consec_counter = max(0, distraction_consec_counter - 2)


                # --- LOGICA DEGLI ALLARMI ---
                if args.mode == "cv":
                    # =========================================================================
                    # APPROCCIO GEOMETRICO CON FINESTRA TEMPORALE (Soglie fisse)
                    # =========================================================================
                    
                    if ear_consec_counter >= config.EAR_CONSEC_FRAMES:
                        fatigue_alarm_active = True
                        play_alarm_sound(frequency=2200, duration_ms=300)
                    else:
                        fatigue_alarm_active = False

                    if mar_consec_counter >= config.MAR_CONSEC_FRAMES:
                        yawn_alarm_active = True
                        play_alarm_sound(frequency=1600, duration_ms=300)
                    else:
                        yawn_alarm_active = False

                    if distraction_consec_counter >= config.DISTRACTION_CONSEC_FRAMES:
                        distraction_alarm_active = True
                        play_alarm_sound(frequency=1000, duration_ms=400)
                    elif distraction_consec_counter == 0:
                        distraction_alarm_active = False

                else:
                    # =========================================================================
                    # APPROCCIO MACHINE LEARNING (Random Forest su Buffer Temporale)
                    # =========================================================================
                    current_features = {
                        'ear_mean': ear_mean,
                        'mar': mar_val,
                        'pitch': pitch,
                        'yaw': yaw,
                        'roll': roll,
                        'gaze_vert': gaze_vert_avg,
                        'gaze_horiz': gaze_horiz_avg
                    }
                    temporal_buffer.append(current_features)
                    
                    # Resettiamo sempre gli allarmi all'inizio del frame in ML mode
                    fatigue_alarm_active = False
                    yawn_alarm_active = False
                    distraction_alarm_active = False
                    
                    if len(temporal_buffer) == window_size:
                        df_temp = pd.DataFrame(list(temporal_buffer))
                        df_mean = df_temp.mean().add_suffix('_mean')
                        df_std = df_temp.std(ddof=1).add_suffix('_std')
                        X = pd.concat([df_mean, df_std]).to_frame().T
                        
                        pred_label = rf_model.predict(X)[0]
                        pred_proba = rf_model.predict_proba(X)[0]

                        
                        if pred_label == 1:
                            fatigue_alarm_active = True
                            play_alarm_sound(frequency=2200, duration_ms=300)
                        elif pred_label == 2:
                            distraction_alarm_active = True
                            play_alarm_sound(frequency=1000, duration_ms=400)
                        elif pred_label == 3:
                            yawn_alarm_active = True
                            play_alarm_sound(frequency=1600, duration_ms=300)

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
                if args.mode == "ml":
                    temporal_buffer.clear()
                    ml_confidence_str = ""
                    
                fatigue_alarm_active = False
                yawn_alarm_active = False
                distraction_alarm_active = False

            # --- RENDERING INTERFACCIA UTENTE STANDARD (TESTUALE AD ALTO CONTRASTO) ---

            # 1. Indicatore dello Stato Generale (in alto a sinistra)
            mode_prefix = "[ML] " if args.mode == "ml" else "[CV] "
            if not face_detected:
                cv2.putText(frame_bgr, mode_prefix + "STATO: VOLTO NON RILEVATO", (15, 35), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2, cv2.LINE_AA)
            elif fatigue_alarm_active:
                cv2.putText(frame_bgr, mode_prefix + "STATO: ALLERTA FATICA / COLPO DI SONNO!", (15, 35), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2, cv2.LINE_AA)
            elif distraction_alarm_active:
                cv2.putText(frame_bgr, mode_prefix + "STATO: DISTRAZIONE (SGUARDO/TESTA)!", (15, 35), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2, cv2.LINE_AA)
            elif yawn_alarm_active:
                cv2.putText(frame_bgr, mode_prefix + "STATO: ALLERTA SBADIGLIO!", (15, 35), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 140, 255), 2, cv2.LINE_AA)
            else:
                cv2.putText(frame_bgr, mode_prefix + "STATO: CONDUCENTE ATTENTO", (15, 35), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2, cv2.LINE_AA)

            # Disegna la confidenza se siamo in ML mode e il volto è rilevato
            if args.mode == "ml" and face_detected:
                cv2.putText(frame_bgr, ml_confidence_str, (15, 65), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 100, 255), 2, cv2.LINE_AA)

            # 2. Informazioni ed Indici (sul lato sinistro)
            if face_detected:
                # Spostiamo tutto in basso per far spazio alla stringa di confidenza
                y_offset = 30 if args.mode == "ml" else 0
                
                # EAR Corrente
                ear_color = (0, 0, 255) if ear_mean < config.EAR_THRESHOLD else (0, 255, 0)
                cv2.putText(frame_bgr, f"EAR (Apertura Occhi): {ear_mean:.3f} / Soglia: {config.EAR_THRESHOLD}", (15, 75 + y_offset), cv2.FONT_HERSHEY_SIMPLEX, 0.55, ear_color, 2, cv2.LINE_AA)

                # MAR Corrente
                mar_color = (0, 140, 255) if mar_val > config.MAR_THRESHOLD else (0, 255, 0)
                cv2.putText(frame_bgr, f"MAR (Apertura Bocca): {mar_val:.3f} / Soglia: {config.MAR_THRESHOLD}", (15, 105 + y_offset), cv2.FONT_HERSHEY_SIMPLEX, 0.55, mar_color, 2, cv2.LINE_AA)

                # Pose e Gaze
                pose_color = (0, 0, 255) if is_head_distracted else (255, 255, 0)
                gaze_color = (0, 0, 255) if gaze_vert_avg > config.GAZE_DOWN_THRESHOLD else (255, 255, 0)
                cv2.putText(frame_bgr, f"Pitch: {pitch:.1f} | Yaw: {yaw:.1f}", (15, 135 + y_offset), cv2.FONT_HERSHEY_SIMPLEX, 0.5, pose_color, 1, cv2.LINE_AA)
                cv2.putText(frame_bgr, f"Gaze Vert: {gaze_vert_avg:.3f} | Horiz: {gaze_horiz_avg:.3f}", (15, 160 + y_offset), cv2.FONT_HERSHEY_SIMPLEX, 0.5, gaze_color, 1, cv2.LINE_AA)

                if is_compensating:
                    cv2.putText(frame_bgr, "[SGUARDO COMPENSATO]", (15, 185 + y_offset), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 1, cv2.LINE_AA)

                # Contatori consecutivi
                cv2.putText(frame_bgr, f"Frame Occhi Chiusi: {ear_consec_counter} / {config.EAR_CONSEC_FRAMES}", (15, 210 + y_offset), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1, cv2.LINE_AA)
                cv2.putText(frame_bgr, f"Frame Sbadigliando: {mar_consec_counter} / {config.MAR_CONSEC_FRAMES}", (15, 235 + y_offset), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1, cv2.LINE_AA)
                cv2.putText(frame_bgr, f"Frame Distratto: {distraction_consec_counter} / {config.DISTRACTION_CONSEC_FRAMES}", (15, 260 + y_offset), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1, cv2.LINE_AA)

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

    except KeyboardInterrupt:
        print("[INFO] Interruzione da tastiera rilevata (Ctrl+C).")

    finally:
        # --- RILASCIO RISORSE ---
        release_resources(cap, detector)


if __name__ == "__main__":
    main()
