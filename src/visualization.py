"""
visualization.py — Modulo per la generazione di grafici accademici.
Responsabilità:
- Leggere i dati tramite dataset.py.
- Produrre grafici vettoriali (o alta risoluzione) per la relazione accademica.
- Esportare in cartella plots/.
"""

import os
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path
from sklearn.metrics import confusion_matrix
import pickle

from dataset import create_dataset, load_and_preprocess_csv
from logger import LABEL_MAP

# Imposta lo stile di Seaborn per grafici più accademici ed eleganti
sns.set_theme(style="whitegrid", palette="muted")

def plot_class_distribution(df: pd.DataFrame, output_dir: Path):
    """Genera un bar chart della distribuzione delle classi."""
    plt.figure(figsize=(8, 6))
    
    # Mappiamo i numeri ai nomi
    df['label_name'] = df['label'].map(LABEL_MAP)
    
    ax = sns.countplot(data=df, x='label_name', order=[LABEL_MAP[i] for i in range(4)])
    plt.title("Distribuzione delle Classi nel Dataset (Finestre Temporali)", fontsize=14, pad=15)
    plt.xlabel("Comportamento", fontsize=12)
    plt.ylabel("Numero di Campioni (Finestre)", fontsize=12)
    
    # Aggiungi i numeri sopra le barre
    for p in ax.patches:
        ax.annotate(f'{int(p.get_height())}', (p.get_x() + p.get_width() / 2., p.get_height()),
                    ha='center', va='center', xytext=(0, 5), textcoords='offset points')
                    
    plt.tight_layout()
    plt.savefig(output_dir / "class_distribution.png", dpi=300)
    plt.close()
    print("[GRAFICI] Salvato class_distribution.png")

def plot_feature_boxplots(df: pd.DataFrame, output_dir: Path):
    """Genera boxplot per EAR_mean e MAR_mean per mostrare la separabilità."""
    fig, axes = plt.subplots(1, 2, figsize=(14, 6))
    df['label_name'] = df['label'].map(LABEL_MAP)
    
    # Plot EAR_mean_mean (media dell'EAR nella finestra)
    sns.boxplot(data=df, x='label_name', y='ear_mean_mean', ax=axes[0])
    axes[0].set_title("Distribuzione EAR (Eye Aspect Ratio) per Classe", fontsize=12)
    axes[0].set_ylabel("EAR Mean (Finestra 15 frame)")
    axes[0].set_xlabel("")
    
    # Plot MAR_mean_mean (media del MAR nella finestra)
    sns.boxplot(data=df, x='label_name', y='mar_mean', ax=axes[1])
    axes[1].set_title("Distribuzione MAR (Mouth Aspect Ratio) per Classe", fontsize=12)
    axes[1].set_ylabel("MAR Mean (Finestra 15 frame)")
    axes[1].set_xlabel("")
    
    plt.tight_layout()
    plt.savefig(output_dir / "feature_boxplots.png", dpi=300)
    plt.close()
    print("[GRAFICI] Salvato feature_boxplots.png")

def plot_confusion_matrix(output_dir: Path, window_size: int = 15):
    """Carica il modello addestrato e genera la matrice di confusione sul dataset intero (o sul test set)."""
    project_root = output_dir.parent
    model_path = project_root / 'models' / 'rf_model.pkl'
    
    if not model_path.exists():
        print("[ERRORE] Impossibile generare matrice confusione: modello rf_model.pkl non trovato.")
        return
        
    print("[GRAFICI] Generazione matrice di confusione in corso...")
    with open(model_path, 'rb') as f:
        model = pickle.load(f)
        
    df = create_dataset(window_size=window_size)
    if df.empty:
        return
        
    X = df.drop(columns=['label'])
    y_true = df['label']
    y_pred = model.predict(X)
    
    cm = confusion_matrix(y_true, y_pred)
    present_classes = sorted(y_true.unique())
    labels = [LABEL_MAP[c] for c in present_classes]
    
    plt.figure(figsize=(8, 6))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', xticklabels=labels, yticklabels=labels)
    plt.title("Matrice di Confusione (Intero Dataset)", fontsize=14, pad=15)
    plt.ylabel('Etichetta Reale')
    plt.xlabel('Etichetta Predetta')
    
    plt.tight_layout()
    plt.savefig(output_dir / "confusion_matrix.png", dpi=300)
    plt.close()
    print("[GRAFICI] Salvato confusion_matrix.png")

def plot_temporal_example(output_dir: Path):
    """
    Trova un file CSV e genera un grafico temporale dell'EAR per mostrare
    la differenza visiva tra battiti di ciglia e colpi di sonno.
    Questo grafico è importantissimo per la tesi!
    """
    project_root = output_dir.parent
    data_path = project_root / 'data'
    csv_files = list(data_path.glob('*.csv'))
    
    if not csv_files:
        return
        
    # Prendiamo il primo CSV disponibile
    df = load_and_preprocess_csv(csv_files[0])
    if 'timestamp_ms' not in df.columns or 'ear_mean' not in df.columns:
        return
        
    # Convertiamo timestamp in secondi per leggibilità
    df['time_s'] = df['timestamp_ms'] / 1000.0
    
    # Prendiamo i primi 60 secondi come esempio
    df_sample = df[df['time_s'] <= 60.0]
    
    if df_sample.empty:
        df_sample = df
        
    plt.figure(figsize=(14, 5))
    plt.plot(df_sample['time_s'], df_sample['ear_mean'], label='EAR Medio', color='blue', linewidth=1.5)
    
    # Evidenziamo le zone di colpo di sonno (label == 1)
    drowsy_mask = df_sample['label'] == 1
    if drowsy_mask.any():
        plt.fill_between(df_sample['time_s'], 0, df_sample['ear_mean'].max(), 
                         where=drowsy_mask, color='red', alpha=0.3, label='Colpo di Sonno (Drowsy)')
                         
    # Evidenziamo sbadiglio (label == 3) se presente, con il MAR
    yawn_mask = df_sample['label'] == 3
    if yawn_mask.any() and 'mar' in df_sample.columns:
        plt.plot(df_sample['time_s'], df_sample['mar'], label='MAR', color='orange', linewidth=1.5)
        plt.fill_between(df_sample['time_s'], 0, df_sample['mar'].max(), 
                         where=yawn_mask, color='orange', alpha=0.3, label='Sbadiglio (Yawn)')
                         
    plt.axhline(y=0.20, color='r', linestyle='--', alpha=0.5, label='Soglia EAR Critica')
    
    plt.title("Andamento Temporale di EAR e MAR (Esempio Sessione)", fontsize=14)
    plt.xlabel("Tempo (secondi)", fontsize=12)
    plt.ylabel("Aspect Ratio", fontsize=12)
    plt.legend(loc="upper right")
    
    plt.tight_layout()
    plt.savefig(output_dir / "temporal_series_example.png", dpi=300)
    plt.close()
    print("[GRAFICI] Salvato temporal_series_example.png")


def generate_all_plots():
    print(f"\n========================================================")
    print(f" AVVIO GENERAZIONE GRAFICI ACCADEMICI")
    print(f"========================================================")
    
    project_root = Path(__file__).parent.parent
    output_dir = project_root / 'plots'
    output_dir.mkdir(exist_ok=True)
    
    df = create_dataset(window_size=15)
    if df.empty:
        print("\n[ERRORE] Nessun dato trovato. Impossibile generare grafici.")
        return
        
    plot_class_distribution(df, output_dir)
    plot_feature_boxplots(df, output_dir)
    
    # La matrice di confusione richiede che il modello sia già stato addestrato
    model_path = project_root / 'models' / 'rf_model.pkl'
    if model_path.exists():
        plot_confusion_matrix(output_dir)
    else:
        print("[GRAFICI] Salto la confusion_matrix.png (addestra prima il modello con train_model.py)")
        
    plot_temporal_example(output_dir)
    
    print(f"\n[SUCCESSO] Tutti i grafici sono stati salvati nella cartella: {output_dir}")

if __name__ == "__main__":
    generate_all_plots()
