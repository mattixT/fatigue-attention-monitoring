# =============================================================================
# config.py — Configurazione Centralizzata del Progetto
# =============================================================================
# Questo file raccoglie tutte le costanti e i parametri configurabili del
# sistema di monitoraggio. Centralizzare la configurazione è una best practice:
# permette di modificare soglie e parametri in un unico posto senza dover
# toccare la logica nei moduli. È il primo file da leggere per capire il
# comportamento del sistema.
# =============================================================================

# --- MODULO A: Parametri di Acquisizione Video ---

# Indice della webcam da utilizzare. 0 = prima webcam disponibile nel sistema.
# Su alcune macchine con più videocamere potrebbe essere necessario usare 1 o 2.
CAMERA_INDEX: int = 0

# Larghezza del frame video in pixel. Valore di compromesso tra qualità e
# performance: 640px è sufficiente per il Face Mesh di MediaPipe e mantiene
# l'elaborazione fluida (>25 FPS) anche su hardware non dedicato.
FRAME_WIDTH: int = 640

# Altezza del frame video in pixel. Il rapporto 640x480 corrisponde al
# formato VGA (4:3), standard supportato da quasi tutte le webcam integrate.
FRAME_HEIGHT: int = 480

# FPS target richiesti alla webcam. OpenCV tenterà di impostare questo valore,
# ma il FPS effettivo dipende dall'hardware. Usato anche come riferimento
# per calibrare le finestre temporali del Modulo C.
FRAME_RATE_TARGET: int = 30


# --- MODULO B: Soglie Geometriche per il Rilevamento ---

# Path al file del modello FaceLandmarker di MediaPipe Tasks API (≥ 0.10.x).
# Il file .task viene scaricato una volta nella cartella models/ con:
#   curl -L -o models/face_landmarker.task \
#     https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/1/face_landmarker.task
# Usiamo pathlib.Path per garantire la compatibilità macOS/Windows.
from pathlib import Path
MODEL_PATH: Path = Path(__file__).parent.parent / "models" / "face_landmarker.task"

# Soglia dell'Eye Aspect Ratio (EAR). Se il valore EAR scende sotto questa
# soglia, l'occhio è considerato "chiuso". Il valore 0.25 è un riferimento
# dalla letteratura scientifica (Soukupová & Čech, 2016). Da calibrare
# sperimentalmente durante i test (vedi Modulo D).
EAR_THRESHOLD: float = 0.25

# Soglia del Mouth Aspect Ratio (MAR). Se il valore MAR supera questa soglia,
# la bocca è considerata "aperta" (possibile sbadiglio). Valore empirico.
MAR_THRESHOLD: float = 0.65

# --- MODULO B: Soglie Head Pose Estimation ---
# L'orientazione della testa è descritta da tre angoli di Eulero (in gradi)
# calcolati tramite cv2.solvePnP con 6 landmark facciali e un modello 3D canonico.

# Soglia ROLL: inclinazione laterale della testa (asse Z).
# Aumentata a 30.0 per tollerare posture di guida asimmetriche/storte.
ROLL_THRESHOLD: float = 30.0

# Soglia PITCH: inclinazione verticale (asse X). Valori negativi = testa abbassata.
# Aumentata la tolleranza a -20.0° (prima era -12.0°) per permettere piccoli sguardi al tachimetro.
PITCH_THRESHOLD: float = -20.0

# Soglia YAW: rotazione orizzontale (asse Y). Valori assoluti = distrazione laterale.
# Aumentata a 35.0° (prima era 25.0°) per permettere controlli agli specchietti più ampi.
YAW_THRESHOLD: float = 35.0

# --- MODULO B: Soglie Gaze Direction (Direzione dello Sguardo) ---
# Il gaze ratio verticale misura la posizione relativa dell'iride rispetto
# al bordo superiore e inferiore della palpebra: 0.0 = sguardo verso l'alto,
# 0.5 = sguardo dritto (neutro), 1.0 = sguardo verso il basso.

# Soglia verticale: se gaze_vert_avg > soglia → sguardo diretto verso il basso.
# Correlato con la lettura del telefono sul grembo o sul cruscotto.
GAZE_DOWN_THRESHOLD: float = 0.68


# --- MODULO C: Parametri della Finestra Temporale ---

# Numero di frame consecutivi da mantenere nel buffer temporale (deque).
# Con 30 FPS, un buffer di 15 frame copre ~0.5 secondi.
# Un battito di ciglia fisiologico dura ~150-400ms (<= 12 frame a 30 FPS):
# se l'EAR resta basso per PIÙ di EAR_CONSEC_FRAMES frame, è un colpo di sonno.
EAR_CONSEC_FRAMES: int = 15

# Numero di frame consecutivi con MAR alto per confermare uno sbadiglio.
# Uno sbadiglio dura tipicamente 2-6 secondi: usiamo una soglia conservativa.
MAR_CONSEC_FRAMES: int = 20

# Numero di frame consecutivi in cui testa e/o sguardo indicano distrazione.
# Impostato alto (es. 45 frame = 1.5s a 30 FPS) per tollerare brevi occhiate 
# agli specchietti o al tachimetro senza generare falsi positivi.
DISTRACTION_CONSEC_FRAMES: int = 45


# --- MODULO D: Logging e Output ---

# Nome della sottocartella dove verranno salvati i file CSV con i dati
# registrati durante le sessioni di test. Il percorso assoluto viene
# costruito dinamicamente in utils.py usando pathlib.Path.
DATA_OUTPUT_DIR: str = "data"

# Nome del file CSV di output principale per la sessione corrente.
CSV_FILENAME: str = "session_log.csv"
