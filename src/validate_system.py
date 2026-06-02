# =============================================================================
# validate_system.py — Script di Test e Validazione Automatica delle Componenti
# =============================================================================
# Questo script esegue test unitari e di integrazione sulle componenti core
# del sistema (Modulo B e C) per garantirne l'integrità matematica ed informatica.
# Permette di testare l'applicazione in ambienti headless (es. macchine di test)
# senza richiedere una webcam fisica collegata.
# =============================================================================

import sys
import time
import numpy as np

# Aggiungiamo il percorso corrente per assicurarci di importare i file locali
from detector import FaceMeshDetector
from utils import play_alarm_sound


def test_detector_instantiation() -> None:
    """
    Verifica che il modulo MediaPipe FaceMesh venga caricato ed istanziato correttamente.
    """
    print("[TEST 1/4] Inizializzazione FaceMeshDetector...")
    try:
        detector = FaceMeshDetector()
        print("    -> FaceMeshDetector istanziato con successo.")
    except Exception as e:
        print(f"    -> [ERRORE] Impossibile istanziare FaceMeshDetector: {e}")
        sys.exit(1)


def test_ear_calculation_accuracy() -> None:
    """
    Testa l'accuratezza matematica del calcolo EAR con landmark fittizi impostati ad arte.
    Formula: EAR = (dv1 + dv2) / (2 * dh)
    """
    print("[TEST 2/4] Validazione Matematica EAR...")
    detector = FaceMeshDetector()

    # Creiamo 478 landmark mock (tutti inizializzati a zero)
    landmarks = [np.array([0.0, 0.0, 0.0]) for _ in range(478)]

    # --- Configurazione Landmark Occhio Sinistro ad arte ---
    # LEFT_EYE_HORIZ = (362, 263) -> Distanza orizzontale = 10.0 pixel
    landmarks[362] = np.array([10.0, 0.0, 0.0])
    landmarks[263] = np.array([20.0, 0.0, 0.0])

    # LEFT_EYE_VERT_1 = (385, 380) -> Distanza verticale 1 = 2.0 pixel
    landmarks[385] = np.array([0.0, 4.0, 0.0])
    landmarks[380] = np.array([0.0, 6.0, 0.0])

    # LEFT_EYE_VERT_2 = (387, 373) -> Distanza verticale 2 = 2.0 pixel
    landmarks[387] = np.array([0.0, 4.0, 0.0])
    landmarks[373] = np.array([0.0, 6.0, 0.0])

    # Calcolo EAR atteso:
    # dv1 = || [0, 4, 0] - [0, 6, 0] || = 2.0
    # dv2 = || [0, 4, 0] - [0, 6, 0] || = 2.0
    # dh = || [10, 0, 0] - [20, 0, 0] || = 10.0
    # EAR_atteso = (2.0 + 2.0) / (2 * 10.0) = 4.0 / 20.0 = 0.20
    
    # --- Configurazione Landmark Occhio Destro ad arte (uguale per semplicità) ---
    landmarks[33] = np.array([10.0, 0.0, 0.0])
    landmarks[133] = np.array([20.0, 0.0, 0.0])
    landmarks[159] = np.array([0.0, 4.0, 0.0])
    landmarks[145] = np.array([0.0, 6.0, 0.0])
    landmarks[158] = np.array([0.0, 4.0, 0.0])
    landmarks[153] = np.array([0.0, 6.0, 0.0])

    # Calcolo effettivo
    ear_left, ear_right, ear_mean = detector.calculate_ear(landmarks)
    
    print(f"    -> EAR Sinistro calcolato: {ear_left:.4f} (Atteso: 0.2000)")
    print(f"    -> EAR Destro calcolato:   {ear_right:.4f} (Atteso: 0.2000)")
    print(f"    -> EAR Medio calcolato:    {ear_mean:.4f} (Atteso: 0.2000)")

    # Verifica con asserzione con tolleranza per float
    assert abs(ear_mean - 0.20) < 1e-5, f"[ERRORE] Incoerenza di calcolo EAR: {ear_mean}"
    print("    -> [SUPERATO] Il calcolo EAR è matematicamente corretto.")


def test_mar_calculation_accuracy() -> None:
    """
    Testa l'accuratezza matematica del calcolo MAR con landmark fittizi.
    Formula: MAR = (dv1 + dv2 + dv3) / (3 * dh)
    """
    print("[TEST 3/4] Validazione Matematica MAR...")
    detector = FaceMeshDetector()

    # Creiamo 478 landmark mock
    landmarks = [np.array([0.0, 0.0, 0.0]) for _ in range(478)]

    # --- Configurazione Labbra ad arte ---
    # MOUTH_HORIZ = (78, 308) -> Distanza orizzontale = 30.0 pixel
    landmarks[78] = np.array([10.0, 0.0, 0.0])
    landmarks[308] = np.array([40.0, 0.0, 0.0])

    # MOUTH_VERT_1 = (13, 14) -> Distanza verticale 1 = 9.0 pixel
    landmarks[13] = np.array([0.0, 1.0, 0.0])
    landmarks[14] = np.array([0.0, 10.0, 0.0])

    # MOUTH_VERT_2 = (81, 178) -> Distanza verticale 2 = 9.0 pixel
    landmarks[81] = np.array([0.0, 1.0, 0.0])
    landmarks[178] = np.array([0.0, 10.0, 0.0])

    # MOUTH_VERT_3 = (311, 402) -> Distanza verticale 3 = 9.0 pixel
    landmarks[311] = np.array([0.0, 1.0, 0.0])
    landmarks[402] = np.array([0.0, 10.0, 0.0])

    # Calcolo MAR atteso:
    # dv_mean = (9.0 + 9.0 + 9.0) / 3.0 = 9.0
    # dh = 30.0
    # MAR_atteso = 9.0 / 30.0 = 0.30

    mar_val = detector.calculate_mar(landmarks)
    print(f"    -> MAR calcolato: {mar_val:.4f} (Atteso: 0.3000)")

    assert abs(mar_val - 0.30) < 1e-5, f"[ERRORE] Incoerenza di calcolo MAR: {mar_val}"
    print("    -> [SUPERATO] Il calcolo MAR è matematicamente corretto.")


def test_asynchronous_alarm() -> None:
    """
    Testa che il meccanismo di allarme acustico in background (asincrono)
    venga avviato senza sollevare eccezioni o bloccare il thread corrente.
    """
    print("[TEST 4/4] Avvio Allarme Asincrono Cross-Platform...")
    try:
        start_time = time.time()
        
        # Avviamo un suono di prova a 2000Hz per 150ms
        play_alarm_sound(frequency=2000, duration_ms=150)
        
        elapsed_time = time.time() - start_time
        print(f"    -> Chiamata completata in {elapsed_time*1000:.2f} ms (dovrebbe essere <5ms se asincrona).")
        
        # Se la chiamata ci mette più di 50ms, significa che è bloccante!
        assert elapsed_time < 0.05, f"[ERRORE] L'allarme è BLOCCANTE (ha impiegato {elapsed_time:.3f}s)"
        
        print("    -> [SUPERATO] L'allarme è asincrono e non bloccante.")
        
        # Attendiamo che il beep termini in background prima di uscire
        time.sleep(0.3)
    except Exception as e:
        print(f"    -> [ERRORE] Test allarme fallito: {e}")
        sys.exit(1)


if __name__ == "__main__":
    print("=================================================================")
    print("   DRIVER FATIGUE & ATTENTION MONITORING - SUITE DI VALIDAZIONE  ")
    print("=================================================================")
    
    test_detector_instantiation()
    print("-" * 65)
    test_ear_calculation_accuracy()
    print("-" * 65)
    test_mar_calculation_accuracy()
    print("-" * 65)
    test_asynchronous_alarm()
    
    print("=================================================================")
    print("      COMPILAZIONE E VALIDAZIONE SUPERATE CON SUCCESSO! [100%]   ")
    print("=================================================================")
