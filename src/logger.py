# =============================================================================
# logger.py — Modulo D: Logging e Raccolta Dati per il Training ML
# =============================================================================
# Questo modulo implementa il sistema di registrazione dei dati per il
# progetto di studio sperimentale sulla riduzione dei falsi positivi.
#
# Responsabilità:
#   1. Creare un file CSV con nome univoco per ogni sessione di registrazione.
#   2. Scrivere una riga di dati per ogni frame elaborato (tutte le metriche).
#   3. Supportare l'etichettatura manuale in tempo reale tramite tastiera.
#   4. Stampare statistiche riassuntive a fine sessione.
#
# I file CSV generati saranno usati come dataset per:
#   a) Generare i grafici di analisi con matplotlib (relazione finale).
#   b) Addestrare il classificatore Random Forest del Modulo C - Approccio 2.
#
# Formato del file CSV: una riga = un frame = un campione di training.
#
# Modalità di sessione:
#   - Sessione COMPLETA: si avvia senza label_override. L'utente cambia
#     etichetta manualmente premendo i tasti 0/1/2/3 durante la registrazione.
#     Nome file: session_YYYYMMDD_HHMMSS.csv
#   - Mini-sessione MONO-LABEL: si avvia passando label_override. La label è
#     fissa per tutta la sessione e non modificabile da tastiera. Ideale per
#     raccogliere campioni di un singolo comportamento in tempi brevi.
#     Nome file: session_YYYYMMDD_HHMMSS_<label_name>.csv
#
# Compatibilità: macOS e Windows (usa pathlib.Path per i percorsi).
# =============================================================================

import csv
import time
from pathlib import Path
from datetime import datetime
from typing import Optional

import config


# =============================================================================
# Costanti: Etichette e Colonne CSV
# =============================================================================

# Dizionario delle etichette numeriche e i loro nomi testuali.
# I tasti 0, 1, 2, 3 sul tastierino permettono di cambiare scenario
# durante la registrazione senza interrompere il loop video.
LABEL_MAP: dict[int, str] = {
    0: "normal",       # Guida attenta: occhi aperti, sguardo dritto
    1: "drowsy",       # Fatica/sonno: occhi chiusi, testa abbassata/inclinata
    2: "distracted",   # Distrazione: sguardo laterale o verso il basso (telefono)
    3: "yawn",         # Sbadiglio: bocca vistosamente aperta
}

# Mappa inversa: nome testuale → indice numerico.
# Utile per convertire l'argomento --label da riga di comando (es. "drowsy" → 1).
LABEL_NAME_TO_ID: dict[str, int] = {v: k for k, v in LABEL_MAP.items()}

# Colonne del file CSV nell'ordine in cui vengono scritte.
# Ogni colonna corrisponde a una feature del vettore di training per il Modulo C-2.
CSV_COLUMNS: list[str] = [
    # --- Metadati di sessione ---
    "timestamp_ms",        # Timestamp relativo all'inizio della sessione (ms)

    # --- Modulo B: Metriche geometriche grezze ---
    "ear_left",            # Eye Aspect Ratio occhio sinistro
    "ear_right",           # Eye Aspect Ratio occhio destro
    "ear_mean",            # Media EAR (valore principale per il rilevamento sonno)
    "mar",                 # Mouth Aspect Ratio (sbadiglio)

    # --- Modulo B: Head Pose (angoli di Eulero in gradi) ---
    "roll",                # Inclinazione laterale della testa
    "pitch",               # Inclinazione verticale (negativo = testa abbassata)
    "yaw",                 # Rotazione orizzontale (distrazione laterale)

    # --- Modulo B: Gaze Direction (ratio 0.0-1.0) ---
    "gaze_vert",           # Sguardo verticale (>0.68 = guardare in basso)
    "gaze_horiz",          # Sguardo orizzontale (0.5 = centro, <0.3 o >0.7 = laterale)

    # --- Modulo C: Contatori consecutivi (feature temporali chiave) ---
    "ear_consec",          # Frame consecutivi con EAR sotto soglia
    "mar_consec",          # Frame consecutivi con MAR sopra soglia
    "distraction_consec",  # Frame consecutivi con testa/sguardo distratto

    # --- Modulo C: Stati di allarme attivi (0 o 1) ---
    "fatigue_alarm",       # 1 se allarme fatica attivo, 0 altrimenti
    "yawn_alarm",          # 1 se allarme sbadiglio attivo, 0 altrimenti
    "distraction_alarm",   # 1 se allarme distrazione attivo, 0 altrimenti

    # --- Ground Truth (Etichetta Manuale) ---
    "label",               # Etichetta numerica (0=normal, 1=drowsy, 2=distracted, 3=yawn)
    "label_name",          # Etichetta testuale (per leggibilità del CSV)
    "face_detected",       # 1 se il viso è stato rilevato nel frame, 0 altrimenti
]

# Aggiungiamo colonne per i conteggi delle attivazioni degli allarmi
CSV_COLUMNS += [
    "fatigue_alarm_count",
    "yawn_alarm_count",
    "distraction_alarm_count",
]


# =============================================================================
# Classe Principale: SessionLogger
# =============================================================================

class SessionLogger:
    """
    Gestore della sessione di registrazione dati per il Modulo D.

    Crea un file CSV univoco per ogni sessione, scrive una riga per frame
    con tutte le metriche estratte dai Moduli B e C, e supporta la
    classificazione manuale in tempo reale tramite tastiera.

    Supporta due modalità operative:
      - Sessione COMPLETA (label_override=None): l'utente alterna le etichette
        0/1/2/3 durante la registrazione per coprire tutti gli scenari.
        Nome file: session_YYYYMMDD_HHMMSS.csv
      - Mini-sessione MONO-LABEL (label_override=<int>): la label è fissa
        per tutta la durata della sessione. Utile quando si vuole registrare
        velocemente un solo comportamento (es. solo "drowsy") senza dover
        gestire manualmente il cambio etichetta.
        Nome file: session_YYYYMMDD_HHMMSS_<label_name>.csv

    I file prodotti dalle mini-sessioni possono essere concatenati insieme
    (pandas.concat / numpy.vstack) prima del training del Random Forest,
    esattamente come un file di sessione completa.

    Utilizzo tipico in main.py:
        # Sessione completa:
        logger = SessionLogger()
        # Mini-sessione mono-label:
        logger = SessionLogger(label_override=1)   # solo "drowsy"

        # Nel loop:
        logger.log_frame(ear_mean=..., mar=..., ...)
        # Fine sessione:
        logger.close()

    Scopo Accademico:
        Questo modulo implementa il concetto di "data collection pipeline":
        il processo sistematico di raccolta di dati etichettati necessari per
        addestrare modelli di Machine Learning supervisionato (Approccio 2).
        Senza dati etichettati, non è possibile calcolare né l'accuratezza
        né la matrice di confusione del classificatore.
    """

    def __init__(self, label_override: Optional[int] = None) -> None:
        """
        Inizializza la sessione di logging e crea il file CSV.

        Genera un nome file univoco basato sul timestamp corrente. Se viene
        specificata una label_override, la sessione è in modalità mono-label:
        il nome file include il nome dell'etichetta come suffisso e il cambio
        label da tastiera è disabilitato per tutta la sessione.

        Formati del nome file:
          - Sessione completa:   session_YYYYMMDD_HHMMSS.csv
          - Mini-sessione:       session_YYYYMMDD_HHMMSS_<label_name>.csv
            (es. session_20260604_143000_drowsy.csv)

        Crea la cartella `data/` se non esiste già (usando pathlib per
        garantire la compatibilità cross-platform tra macOS e Windows).

        Args:
            label_override (Optional[int]): Se specificato, forza la label
                per tutta la sessione (0=normal, 1=drowsy, 2=distracted, 3=yawn).
                Se None, la label è modificabile via tastiera (0/1/2/3).

        Returns:
            None
        """
        # Costruiamo il percorso assoluto della cartella data/ usando pathlib.
        # __file__ è il percorso di logger.py, .parent è src/, .parent di nuovo è la root del progetto.
        project_root = Path(__file__).parent.parent
        data_dir = project_root / config.DATA_OUTPUT_DIR

        # Creiamo la cartella data/ se non esiste (exist_ok=True evita errori se già presente).
        data_dir.mkdir(parents=True, exist_ok=True)

        # Generiamo il timestamp di inizio sessione (usato nel nome file).
        session_timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")

        # Determiniamo la modalità della sessione in base a label_override.
        if label_override is not None:
            # --- MODALITÀ MINI-SESSIONE MONO-LABEL ---
            # Verifichiamo che il valore passato sia una label valida.
            if label_override not in LABEL_MAP:
                raise ValueError(
                    f"label_override={label_override!r} non valida. "
                    f"Valori accettati: {list(LABEL_MAP.keys())} "
                    f"oppure nomi: {list(LABEL_MAP.values())}"
                )
            # Salviamo la label fissa e impostiamo il flag di blocco.
            self._current_label: int = label_override
            # Il flag _label_locked impedisce la modifica tramite set_label().
            self._label_locked: bool = True
            # Il nome file include il nome della label per rendere il file
            # immediatamente identificabile senza aprirlo (es. ..._drowsy.csv).
            label_suffix = LABEL_MAP[label_override]
            filename = f"session_{session_timestamp}_{label_suffix}.csv"
        else:
            # --- MODALITÀ SESSIONE COMPLETA ---
            # La label parte da 0 ("normal") e può essere cambiata da tastiera.
            self._current_label = 0
            self._label_locked = False
            filename = f"session_{session_timestamp}.csv"

        # Percorso completo del file CSV di questa sessione.
        self._csv_path: Path = data_dir / filename

        # Timestamp assoluto di inizio sessione (in ms), usato per calcolare
        # il timestamp relativo di ogni frame (timestamp_ms).
        self._session_start_ms: float = time.perf_counter() * 1000.0

        # Contatori interni per le statistiche di fine sessione.
        self._total_frames: int = 0
        self._frames_per_label: dict[int, int] = {k: 0 for k in LABEL_MAP}
        # Contatori per il numero di attivazioni (transizioni False -> True)
        self._fatigue_alarm_count: int = 0
        self._yawn_alarm_count: int = 0
        self._distraction_alarm_count: int = 0

        # Stati precedenti degli allarmi per rilevare transizioni
        self._prev_fatigue_alarm: bool = False
        self._prev_yawn_alarm: bool = False
        self._prev_distraction_alarm: bool = False

        # Apriamo il file CSV in modalità scrittura (newline='' richiesto da csv.writer su Windows).
        # Il file rimane aperto per tutta la durata della sessione per efficienza.
        self._csv_file = open(self._csv_path, mode="w", newline="", encoding="utf-8")

        # Creiamo il writer CSV con delimitatore virgola (standard).
        self._writer = csv.DictWriter(self._csv_file, fieldnames=CSV_COLUMNS)

        # Scriviamo la riga di intestazione (header) come prima riga del CSV.
        self._writer.writeheader()

        # Stampiamo un banner di avvio diverso in base alla modalità.
        print(f"\n[MODULO D] Sessione di logging avviata.")
        print(f"           File: {self._csv_path}")
        if self._label_locked:
            # Mini-sessione: comunichiamo chiaramente che la label è fissa.
            print(f"           Modalità: MINI-SESSIONE MONO-LABEL")
            print(f"           Label fissa: {self._current_label} ({LABEL_MAP[self._current_label].upper()})")
            print(f"           (Il cambio label da tastiera è disabilitato)")
        else:
            # Sessione completa: ricordiamo i tasti disponibili.
            print(f"           Modalità: SESSIONE COMPLETA")
            print(f"           Tasti: 0=Normal | 1=Drowsy | 2=Distracted | 3=Yawn")

    # -------------------------------------------------------------------------

    def set_label(self, label: int) -> None:
        """
        Imposta l'etichetta manuale corrente per i frame successivi.

        In modalità SESSIONE COMPLETA: cambia la label corrente e la applica
        a tutti i frame successivi fino alla prossima chiamata.

        In modalità MINI-SESSIONE (label_locked=True): l'operazione viene
        ignorata e viene stampato un avviso esplicativo. Questo garantisce
        che l'utente non possa accidentalmente contaminare una mini-sessione
        mono-label premendo i tasti 0-3 durante la registrazione.

        Args:
            label (int): Valore dell'etichetta da impostare.
                         Deve essere una chiave valida di LABEL_MAP (0, 1, 2 o 3).

        Returns:
            None
        """
        # In modalità mono-label, il cambio label è disabilitato.
        if self._label_locked:
            print(
                f"[MODULO D] ⚠ Cambio label ignorato: sessione mono-label bloccata su "
                f"{self._current_label} ({LABEL_MAP[self._current_label].upper()}). "
                f"Premi 'q' per terminare."
            )
            return

        # Verifichiamo che l'etichetta sia valida prima di impostarla.
        if label not in LABEL_MAP:
            print(f"[MODULO D] Etichetta {label} non valida. Valori accettati: {list(LABEL_MAP.keys())}")
            return

        self._current_label = label
        print(f"[MODULO D] Etichetta impostata → {label} ({LABEL_MAP[label].upper()})")

    # -------------------------------------------------------------------------

    def get_label(self) -> int:
        """
        Restituisce l'etichetta manuale attualmente attiva.

        Returns:
            int: Etichetta corrente (0, 1, 2 o 3).
        """
        return self._current_label

    def get_label_name(self) -> str:
        """
        Restituisce il nome testuale dell'etichetta attualmente attiva.

        Returns:
            str: Nome dell'etichetta corrente (es. "normal", "drowsy").
        """
        return LABEL_MAP[self._current_label]

    @property
    def is_label_locked(self) -> bool:
        """
        Indica se la sessione è in modalità mono-label con label bloccata.

        Usato da main.py per decidere se mostrare il banner "LOCKED" nell'UI
        e se ignorare i tasti 0-3 nel loop di acquisizione.

        Returns:
            bool: True se la label è fissa (mini-sessione), False altrimenti.
        """
        return self._label_locked

    # -------------------------------------------------------------------------

    def log_frame(
        self,
        face_detected: bool,
        ear_left: float = 0.0,
        ear_right: float = 0.0,
        ear_mean: float = 0.0,
        mar: float = 0.0,
        roll: float = 0.0,
        pitch: float = 0.0,
        yaw: float = 0.0,
        gaze_vert: float = 0.5,
        gaze_horiz: float = 0.5,
        ear_consec: int = 0,
        mar_consec: int = 0,
        distraction_consec: int = 0,
        fatigue_alarm: bool = False,
        yawn_alarm: bool = False,
        distraction_alarm: bool = False,
    ) -> None:
        """
        Scrive una riga nel file CSV con le metriche del frame corrente.

        Chiamata una volta per frame nel loop principale di main.py,
        immediatamente dopo il calcolo delle metriche da Modulo B e C.
        Ogni riga rappresenta un campione (sample) del dataset di training.

        Args:
            face_detected (bool): True se il viso è stato rilevato nel frame.
            ear_left (float): EAR occhio sinistro [0.0, 1.0].
            ear_right (float): EAR occhio destro [0.0, 1.0].
            ear_mean (float): Media EAR tra i due occhi [0.0, 1.0].
            mar (float): Mouth Aspect Ratio [0.0, ∞).
            roll (float): Angolo di roll in gradi.
            pitch (float): Angolo di pitch in gradi.
            yaw (float): Angolo di yaw in gradi.
            gaze_vert (float): Ratio verticale dello sguardo [0.0, 1.0].
            gaze_horiz (float): Ratio orizzontale dello sguardo [0.0, 1.0].
            ear_consec (int): Contatore frame consecutivi EAR sotto soglia.
            mar_consec (int): Contatore frame consecutivi MAR sopra soglia.
            distraction_consec (int): Contatore frame consecutivi di distrazione.
            fatigue_alarm (bool): True se l'allarme fatica è attivo.
            yawn_alarm (bool): True se l'allarme sbadiglio è attivo.
            distraction_alarm (bool): True se l'allarme distrazione è attivo.

        Returns:
            None

        Note accademiche:
            Il timestamp_ms è calcolato come tempo trascorso dall'inizio della
            sessione (non il timestamp Unix assoluto): questo rende il CSV
            direttamente utilizzabile per analisi temporali senza conversioni,
            e garantisce che sessioni diverse abbiano tempi confrontabili.
        """
        # Calcoliamo il timestamp relativo all'inizio della sessione in millisecondi.
        timestamp_ms = (time.perf_counter() * 1000.0) - self._session_start_ms

        # If the face was not detected, write empty strings for numeric
        # features so that pandas will interpret them as NaN instead of 0.0.
        # This avoids confusing frames-without-face with valid zero-valued
        # measurements (e.g. a real EAR of 0.0).
        if not face_detected:
            ear_left_val = ""
            ear_right_val = ""
            ear_mean_val = ""
            mar_val = ""
            roll_val = ""
            pitch_val = ""
            yaw_val = ""
            gaze_vert_val = ""
            gaze_horiz_val = ""
        else:
            ear_left_val = round(ear_left, 5)
            ear_right_val = round(ear_right, 5)
            ear_mean_val = round(ear_mean, 5)
            mar_val = round(mar, 5)
            roll_val = round(roll, 3)
            pitch_val = round(pitch, 3)
            yaw_val = round(yaw, 3)
            gaze_vert_val = round(gaze_vert, 4)
            gaze_horiz_val = round(gaze_horiz, 4)

        # Costruiamo il dizionario della riga (chiavi = nomi colonne CSV).
        row = {
            "timestamp_ms":       round(timestamp_ms, 2),
            "ear_left":           ear_left_val,
            "ear_right":          ear_right_val,
            "ear_mean":           ear_mean_val,
            "mar":                mar_val,
            "roll":               roll_val,
            "pitch":              pitch_val,
            "yaw":                yaw_val,
            "gaze_vert":          gaze_vert_val,
            "gaze_horiz":         gaze_horiz_val,
            "ear_consec":         ear_consec,
            "mar_consec":         mar_consec,
            "distraction_consec": distraction_consec,
            # Convertiamo i booleani in interi (1/0) per compatibilità con pandas e sklearn.
            "fatigue_alarm":      int(fatigue_alarm),
            "yawn_alarm":         int(yawn_alarm),
            "distraction_alarm":  int(distraction_alarm),
            "label":              self._current_label,
            "label_name":         LABEL_MAP[self._current_label],
            "face_detected":      int(face_detected),
            "fatigue_alarm_count": self._fatigue_alarm_count,
            "yawn_alarm_count": self._yawn_alarm_count,
            "distraction_alarm_count": self._distraction_alarm_count,
        }

        # Scriviamo la riga nel file CSV tramite il DictWriter.
        self._writer.writerow(row)

        # Aggiorniamo i contatori interni per le statistiche finali.
        self._total_frames += 1
        self._frames_per_label[self._current_label] += 1

        # Rileviamo transizioni False -> True e incrementiamo i conteggi
        # Le transizioni vengono rilevate dopo aver scritto la riga corrente
        # in modo che la riga contenente l'attivazione riporti il conteggio
        # inclusivo (cioè comprenda l'attivazione attuale).
        if fatigue_alarm and not self._prev_fatigue_alarm:
            self._fatigue_alarm_count += 1
        if yawn_alarm and not self._prev_yawn_alarm:
            self._yawn_alarm_count += 1
        if distraction_alarm and not self._prev_distraction_alarm:
            self._distraction_alarm_count += 1

        # Aggiorniamo gli stati precedenti per il prossimo frame
        self._prev_fatigue_alarm = bool(fatigue_alarm)
        self._prev_yawn_alarm = bool(yawn_alarm)
        self._prev_distraction_alarm = bool(distraction_alarm)

    # -------------------------------------------------------------------------

    def flush(self) -> None:
        """
        Forza la scrittura del buffer interno sul disco.

        Utile per garantire che i dati vengano salvati anche in caso di
        interruzione anomala (es. Ctrl+C) senza aspettare la chiusura.
        Chiamata periodicamente ogni N frame in main.py.

        Returns:
            None
        """
        # Svuotiamo il buffer interno del file CSV sul disco.
        self._csv_file.flush()

    # -------------------------------------------------------------------------

    def close(self) -> None:
        """
        Chiude il file CSV e stampa le statistiche riassuntive della sessione.

        Deve essere chiamata nel blocco finally di main.py per garantire
        che tutti i dati vengano scritti e il file venga chiuso correttamente.

        Returns:
            None
        """
        # Forziamo la scrittura del buffer e chiudiamo il file.
        self._csv_file.flush()
        self._csv_file.close()

        # Calcoliamo la durata totale della sessione in secondi.
        duration_s = (time.perf_counter() * 1000.0 - self._session_start_ms) / 1000.0

        # Stampiamo le statistiche finali per la relazione accademica.
        print("\n" + "=" * 60)
        print("[MODULO D] SESSIONE DI LOGGING TERMINATA")
        print("=" * 60)
        print(f"  File salvato:     {self._csv_path}")
        print(f"  Modalità:         {'MONO-LABEL (' + LABEL_MAP[self._current_label].upper() + ')' if self._label_locked else 'COMPLETA (multi-label)'}")
        print(f"  Durata sessione:  {duration_s:.1f} secondi")
        print(f"  Frame totali:     {self._total_frames}")
        print(f"  FPS medio:        {self._total_frames / max(duration_s, 0.001):.1f}")
        print()
        print("  Distribuzione dei campioni per etichetta:")
        for label_id, label_name in LABEL_MAP.items():
            count = self._frames_per_label[label_id]
            pct = (count / max(self._total_frames, 1)) * 100
            bar = "█" * int(pct / 2)
            print(f"    [{label_id}] {label_name:<12} → {count:>6} frame ({pct:5.1f}%)  {bar}")
        print("=" * 60)

    # -------------------------------------------------------------------------

    @property
    def session_path(self) -> Path:
        """
        Restituisce il percorso assoluto del file CSV della sessione corrente.

        Returns:
            Path: Percorso del file CSV.
        """
        return self._csv_path

    @property
    def total_frames(self) -> int:
        """
        Restituisce il numero totale di frame loggati nella sessione corrente.

        Returns:
            int: Numero di frame scritti nel CSV.
        """
        return self._total_frames
