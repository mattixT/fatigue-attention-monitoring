# =============================================================================
# utils.py — Utility di Supporto Cross-Platform e Gestione Risorse
# =============================================================================
# Questo modulo fornisce funzioni di utilità generali per l'applicazione,
# concentrandosi sulla compatibilità cross-platform (Windows / macOS) e
# sulla gestione efficiente delle risorse di sistema.
#
# Logica di Allarme: viene gestita in modo asincrono tramite Thread per
# evitare blocchi nel thread di rendering video (OpenCV).
# =============================================================================

import sys
import platform
import subprocess
import threading
from pathlib import Path

# --- Variabili Globali e Lock per la Gestione dei Thread ---

# Un Lock garantisce la sincronizzazione sicura delle variabili condivise tra thread.
# Impedisce che più thread modifichino contemporaneamente lo stato dell'allarme.
_alarm_lock = threading.Lock()

# Flag booleano per verificare se un thread di riproduzione audio è attualmente attivo.
# Evita di accumulare ed eseguire allarmi sovrapposti in parallelo, che provocherebbero
# rallentamenti del sistema e rumori sgradevoli e cacofonici.
_alarm_active = False


def _play_sound_sync(frequency: int, duration_ms: int) -> None:
    """
    Funzione ausiliaria sincrona eseguita all'interno di un thread separato.
    Intercetta il sistema operativo a runtime ed esegue il comando audio nativo.

    Args:
        frequency (int): Frequenza del beep acustico in Hz (usata su Windows).
        duration_ms (int): Durata del beep in millisecondi (usata su Windows).

    Scopo Accademico:
        Dimostrare come aggirare le limitazioni hardware dei singoli sistemi operativi
        in modo pulito e trasparente per l'utente, isolando la logica di runtime.
    """
    global _alarm_active
    
    # Rilevamento in tempo reale del sistema operativo host
    current_os = platform.system().lower()

    try:
        if "windows" in current_os:
            # Su Windows usiamo la libreria standard winsound.
            # winsound.Beep è sincrono e blocca il thread corrente per 'duration_ms'.
            import winsound
            winsound.Beep(frequency, duration_ms)
            
        elif "darwin" in current_os:
            # Su macOS (Apple Silicon/Intel) eseguiamo l'utilità di sistema 'afplay'.
            # Riproduciamo un suono standard ad alta frequenza e udibilità.
            # L'input standard e gli errori vengono rediretti a DEVNULL per mantenere la console pulita.
            subprocess.run(
                ["afplay", "/System/Library/Sounds/Ping.aiff"],
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL
            )
            
        else:
            # Su Linux o altri sistemi POSIX usiamo il carattere ASCII Bell '\a'.
            # Scrive il carattere speciale che stimola la notifica sonora del terminale.
            sys.stdout.write('\a')
            sys.stdout.flush()
            
    except Exception as e:
        # Se qualcosa fallisce (es. privilegi, audio disattivato), usiamo il Bell standard
        sys.stdout.write('\a')
        sys.stdout.flush()
        
    finally:
        # Quando il suono termina (sincronamente), rilasciamo il lock
        # impostando il flag di allarme attivo nuovamente su False.
        with _alarm_lock:
            _alarm_active = False


def play_alarm_sound(frequency: int = 2000, duration_ms: int = 300) -> None:
    """
    Avvia la riproduzione asincrona di un allarme acustico in background.

    La funzione controlla se un allarme è già in corso di riproduzione.
    Se sì, ignora la richiesta per non intasare la coda di sistema.
    Se no, istanzia e avvia un Thread "daemon" dedicato alla riproduzione acustica,
    garantendo che il loop video principale di OpenCV rimanga fluido (>25 FPS).

    Args:
        frequency (int): Frequenza del beep in Hz. default = 2000 Hz.
        duration_ms (int): Durata del beep in ms. default = 300 ms.

    Returns:
        None

    Scopo Accademico:
        Spiegare e dimostrare l'utilità del multithreading nei sistemi Real-Time.
        In assenza di threading, un'interruzione di 300ms a ogni frame ridurrebbe
        il frame rate effettivo a soli 3 FPS, invalidando l'efficacia del monitoraggio.
    """
    global _alarm_active

    # Sezione critica protetta da Lock: controlliamo e settiamo il flag
    with _alarm_lock:
        if _alarm_active:
            # Un allarme sta già suonando, non ne creiamo un altro
            return
        # Impostiamo il flag per bloccare altre chiamate concorrenti
        _alarm_active = True

    # Creiamo un thread asincrono separato per riprodurre il suono in background.
    # Il parametro daemon=True garantisce che, se l'utente chiude l'app principale,
    # il thread dell'allarme venga arrestato immediatamente senza bloccare la terminazione del processo.
    alarm_thread = threading.Thread(
        target=_play_sound_sync,
        args=(frequency, duration_ms),
        daemon=True
    )
    
    # Avviamo l'esecuzione asincrona
    alarm_thread.start()
