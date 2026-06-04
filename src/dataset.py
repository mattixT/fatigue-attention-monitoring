"""
dataset.py — Modulo per la preparazione e il processamento temporale dei dati.
Responsabilità:
- Caricare i file CSV generati dal logger.
- Pulire i dati (rimuovere frame senza volto).
- Estrarre "finestre temporali" (rolling windows) calcolando media e varianza
  di EAR, MAR, Pitch, Yaw per catturare la *dinamica* del movimento.
"""

import pandas as pd
import numpy as np
from pathlib import Path
from typing import Tuple, List
import config
from logger import LABEL_MAP

def load_and_preprocess_csv(file_path: Path) -> pd.DataFrame:
    """
    Carica un singolo file CSV e pulisce i dati.
    """
    df = pd.read_csv(file_path)
    
    # Rimuoviamo i frame in cui il volto non è stato rilevato
    if 'face_detected' in df.columns:
        df = df[df['face_detected'] == 1].copy()
        
    # Convertiamo le colonne numeriche (potrebbero essere state lette come object se c'erano stringhe vuote)
    numeric_cols = ['ear_mean', 'mar', 'roll', 'pitch', 'yaw', 'gaze_vert', 'gaze_horiz']
    for col in numeric_cols:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors='coerce')
            
    # Droppiamo eventuali NaN residui
    df = df.dropna(subset=numeric_cols).copy()
    
    # Ordiniamo per timestamp
    if 'timestamp_ms' in df.columns:
        df = df.sort_values('timestamp_ms').reset_index(drop=True)
        
    return df

def extract_temporal_features(df: pd.DataFrame, window_size: int = 15) -> pd.DataFrame:
    """
    Trasforma un dataset frame-based in un dataset window-based calcolando
    statistiche mobili (rolling statistics) su una finestra di frame.
    
    Args:
        df: Il DataFrame pulito di una singola sessione.
        window_size: Numero di frame della finestra temporale (15 frame ~ 0.5s a 30fps).
        
    Returns:
        DataFrame contenente le feature estratte per ogni finestra valida.
    """
    if len(df) < window_size:
        return pd.DataFrame() # Troppo corto per estrarre finestre
        
    # Feature base che vogliamo analizzare nel tempo
    features_to_roll = ['ear_mean', 'mar', 'pitch', 'yaw', 'roll', 'gaze_vert', 'gaze_horiz']
    
    # Calcoliamo medie e deviazioni standard mobili
    rolling = df[features_to_roll].rolling(window=window_size)
    
    df_mean = rolling.mean().add_suffix('_mean')
    df_std = rolling.std().add_suffix('_std')
    
    # Uniamo le feature
    df_features = pd.concat([df_mean, df_std], axis=1)
    
    # Manteniamo la label originale del frame alla fine della finestra
    if 'label' in df.columns:
        df_features['label'] = df['label']
        
    # Le prime (window_size - 1) righe conterranno NaN perché la finestra non era piena. Le rimuoviamo.
    df_features = df_features.dropna().reset_index(drop=True)
    
    return df_features

def create_dataset(data_dir: str = 'data', window_size: int = 15) -> pd.DataFrame:
    """
    Carica tutti i CSV nella cartella data, estrae le feature temporali
    per ciascun file separatamente e li concatena in un unico dataset.
    """
    project_root = Path(__file__).parent.parent
    data_path = project_root / data_dir
    
    csv_files = list(data_path.glob('*.csv'))
    
    if not csv_files:
        print(f"[ERRORE] Nessun file CSV trovato in {data_path}")
        return pd.DataFrame()
        
    print(f"[DATASET] Trovati {len(csv_files)} file CSV. Estrazione feature in corso...")
    
    all_features = []
    
    for file in csv_files:
        df_raw = load_and_preprocess_csv(file)
        if len(df_raw) > 0:
            df_feats = extract_temporal_features(df_raw, window_size=window_size)
            if len(df_feats) > 0:
                all_features.append(df_feats)
                
    if not all_features:
        print("[ERRORE] Nessun dato valido estratto dai CSV.")
        return pd.DataFrame()
        
    final_df = pd.concat(all_features, ignore_index=True)
    print(f"[DATASET] Dataset generato con successo: {len(final_df)} finestre temporali totali.")
    
    # Stampa distribuzione
    print("[DATASET] Distribuzione delle classi nel dataset finale:")
    for label_id, name in LABEL_MAP.items():
        count = len(final_df[final_df['label'] == label_id])
        print(f"  - {name} ({label_id}): {count} campioni")
        
    return final_df

if __name__ == "__main__":
    # Test veloce
    df = create_dataset(window_size=15)
    if not df.empty:
        print(df.head())
