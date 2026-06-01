# =============================================================================
# main.py — Modulo A: Acquisizione e Pre-processing del Video
# =============================================================================
# Questo è il punto di ingresso dell'intero sistema di monitoraggio.
# Responsabilità di questo modulo:
#   1. Inizializzare la connessione con la webcam tramite OpenCV.
#   2. Leggere i frame in un loop continuo (pipeline di acquisizione).
#   3. Pre-processare ogni frame (conversione colore, ridimensionamento)
#      per renderlo compatibile con MediaPipe Face Mesh (Modulo B).
#   4. Gestire in modo sicuro la chiusura delle risorse (webcam, finestre).
#
# Compatibilità: macOS e Windows (nessuna dipendenza OS-specifica in uso qui).
# =============================================================================

import sys
import cv2
import numpy as np

# Importiamo le costanti di configurazione dal modulo centralizzato.
# In questo modo, per cambiare la risoluzione basta modificare config.py.
import config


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
      1. Inizializzazione della webcam (Modulo A).
      2. Pre-processing di ogni frame (Modulo A).
      3. [Placeholder] Estrazione dei landmark (Modulo B).
      4. [Placeholder] Analisi temporale e allarmi (Modulo C).
      5. [Placeholder] Logging dei dati (Modulo D).

    Il loop termina alla pressione del tasto 'q' oppure in caso di errore
    di lettura della webcam. Il blocco try/finally garantisce che le risorse
    vengano sempre rilasciate correttamente.

    Returns:
        None
    """
    # --- FASE 1: Inizializzazione (Modulo A) ---
    # Apriamo la webcam con i parametri definiti in config.py.
    cap = initialize_camera(
        camera_index=config.CAMERA_INDEX,
        width=config.FRAME_WIDTH,
        height=config.FRAME_HEIGHT,
        fps=config.FRAME_RATE_TARGET
    )

    print("[INFO] Sistema avviato. Premi 'q' per uscire.")

    # Usiamo try/finally per garantire il rilascio delle risorse anche in
    # caso di eccezione non gestita (es. errore di runtime, Ctrl+C).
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
            # [PLACEHOLDER - MODULO B]
            # Qui verrà inserita la chiamata al detector di MediaPipe Face Mesh
            # per estrarre i landmark facciali dal frame_rgb.
            # Esempio futuro:
            #   results = face_mesh.process(frame_rgb)
            #   landmarks = extract_landmarks(results)
            # ----------------------------------------------------------------

            # ----------------------------------------------------------------
            # [PLACEHOLDER - MODULO B/C]
            # Qui verranno calcolati EAR e MAR e applicata la logica temporale
            # con il buffer deque per rilevare colpi di sonno e sbadigli.
            # ----------------------------------------------------------------

            # ----------------------------------------------------------------
            # [PLACEHOLDER - MODULO D]
            # Qui verranno loggati i valori EAR/MAR e gli eventi rilevati
            # in un file CSV per l'analisi sperimentale.
            # ----------------------------------------------------------------

            # Mostriamo il frame (per ora non annotato) in una finestra GUI.
            # Il titolo della finestra è descrittivo per chiarezza.
            cv2.imshow("Driver Fatigue Monitor — Modulo A (Pre-processing)", frame_bgr)

            # Attendiamo 1 ms per un eventuale input da tastiera.
            # Se l'utente preme 'q', usciamo dal loop in modo pulito.
            # cv2.waitKey restituisce il codice ASCII del tasto premuto (ord('q') = 113).
            if cv2.waitKey(1) & 0xFF == ord('q'):
                print("[INFO] Tasto 'q' premuto. Uscita dal loop.")
                break

    finally:
        # --- FASE 4: Pulizia risorse ---
        # Il blocco finally viene eseguito SEMPRE, sia in caso di uscita
        # normale che in caso di eccezione, garantendo la pulizia delle risorse.
        release_resources(cap)


# Punto di ingresso standard Python.
# "__main__" assicura che main() venga chiamata solo quando il file viene
# eseguito direttamente (non quando viene importato come modulo).
if __name__ == "__main__":
    main()
