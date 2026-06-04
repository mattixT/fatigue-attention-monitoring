"""
train_model.py — Modulo per l'addestramento del modello di Machine Learning (Random Forest).
Responsabilità:
- Caricare il dataset temporale tramite dataset.py.
- Dividere i dati in Training e Test set.
- Addestrare il RandomForestClassifier.
- Valutare le prestazioni (Accuratezza, Classification Report).
- Salvare il modello su disco per l'utilizzo in real-time.
"""

import os
import pickle
from pathlib import Path
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, accuracy_score, confusion_matrix

from dataset import create_dataset
from logger import LABEL_MAP

def train_and_evaluate(window_size: int = 15):
    print(f"\n========================================================")
    print(f" AVVIO TRAINING PIPELINE (Window Size: {window_size})")
    print(f"========================================================")
    
    # 1. Caricamento Dataset
    df = create_dataset(window_size=window_size)
    if df.empty:
        print("\n[ERRORE] Impossibile procedere con il training: dataset vuoto.")
        return

    # 2. Preparazione X (feature) e y (etichette)
    # Rimuoviamo la colonna label per ottenere X
    X = df.drop(columns=['label'])
    y = df['label']
    
    # 3. Train/Test Split (80% training, 20% test)
    # random_state assicura la riproducibilità dei risultati
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)
    
    print(f"\n[TRAINING] Dati divisi: {len(X_train)} train, {len(X_test)} test.")
    
    # 4. Inizializzazione e Addestramento Random Forest
    # n_estimators=100 e max_depth=10 sono ottimi parametri di partenza per evitare overfitting
    print("[TRAINING] Addestramento Random Forest in corso...")
    rf_model = RandomForestClassifier(n_estimators=100, max_depth=10, random_state=42, n_jobs=-1)
    rf_model.fit(X_train, y_train)
    
    # 5. Valutazione sul Test Set
    print("[VALUTAZIONE] Valutazione del modello sul test set...")
    y_pred = rf_model.predict(X_test)
    
    acc = accuracy_score(y_test, y_pred)
    print(f"\n>> ACCURATEZZA GLOBALE: {acc * 100:.2f}% <<\n")
    
    # Mappiamo i target names assicurandoci di avere quelli presenti in y_test
    present_classes = sorted(y_test.unique())
    target_names = [LABEL_MAP[c] for c in present_classes]
    
    print("CLASSIFICATION REPORT:")
    print(classification_report(y_test, y_pred, target_names=target_names))
    
    # 6. Salvataggio del modello
    project_root = Path(__file__).parent.parent
    models_dir = project_root / 'models'
    models_dir.mkdir(exist_ok=True)
    
    model_path = models_dir / 'rf_model.pkl'
    with open(model_path, 'wb') as f:
        pickle.dump(rf_model, f)
        
    print(f"[SALVATAGGIO] Modello salvato con successo in: {model_path}")
    print("Il modello è pronto per essere integrato nella pipeline in real-time!")
    
if __name__ == "__main__":
    train_and_evaluate(window_size=15)
