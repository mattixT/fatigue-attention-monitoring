"""
visualization.py — Module for generating graphs.
- Read data using dataset.py.
- Produce vector (or high-resolution) graphs for the paper.
- Export to the plots/ folder.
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

# Set Seaborn style for more academic and elegant graphs
sns.set_theme(style="whitegrid", palette="muted")

def plot_class_distribution(df: pd.DataFrame, output_dir: Path):
    """Generate a bar chart of the class distribution."""
    plt.figure(figsize=(8, 6))
    
    # Map numbers to names
    df['label_name'] = df['label'].map(LABEL_MAP)
    
    ax = sns.countplot(data=df, x='label_name', order=[LABEL_MAP[i] for i in range(4)])
    plt.title("Distribution of Classes in the Dataset (Time Windows)", fontsize=14, pad=15)
    plt.xlabel("Behavior", fontsize=12)
    plt.ylabel("Number of Samples (Windows)", fontsize=12)
    
    # Add numbers on top of bars
    for p in ax.patches:
        ax.annotate(f'{int(p.get_height())}', (p.get_x() + p.get_width() / 2., p.get_height()),
                    ha='center', va='center', xytext=(0, 5), textcoords='offset points')

    # Save the plot
    plt.tight_layout()
    plt.savefig(output_dir / "class_distribution.png", dpi=300)
    plt.close()
    print("[PLOTS] Saved class_distribution.png")

def plot_feature_boxplots(df: pd.DataFrame, output_dir: Path):
    """Generate boxplots for EAR_mean and MAR_mean to show separability."""
    fig, axes = plt.subplots(1, 2, figsize=(14, 6))
    df['label_name'] = df['label'].map(LABEL_MAP)
    
    # Plot EAR_mean_mean (mean EAR in the window)
    sns.boxplot(data=df, x='label_name', y='ear_mean_mean', ax=axes[0])
    axes[0].set_title("Distribution of EAR (Eye Aspect Ratio) by Class", fontsize=12)
    axes[0].set_ylabel("EAR Mean (15 frame window)")
    axes[0].set_xlabel("")
    
    # Plot MAR_mean_mean (mean MAR in the window)
    sns.boxplot(data=df, x='label_name', y='mar_mean', ax=axes[1])
    axes[1].set_title("Distribution of MAR (Mouth Aspect Ratio) by Class", fontsize=12)
    axes[1].set_ylabel("MAR Mean (15 frame window)")
    axes[1].set_xlabel("")
    
    # Save the plot
    plt.tight_layout()
    plt.savefig(output_dir / "feature_boxplots.png", dpi=300)
    plt.close()
    print("[PLOTS] Saved feature_boxplots.png")

def plot_confusion_matrix(output_dir: Path, window_size: int = 15):
    """Load the trained model and generate the confusion matrix on the entire dataset."""
    project_root = output_dir.parent
    model_path = project_root / 'models' / 'rf_model.pkl'
    
    if not model_path.exists():
        print("[ERROR] Could not generate confusion matrix: rf_model.pkl model not found.")
        return
        
    print("[PLOTS] Generating confusion matrix...")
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
    plt.title("Confusion Matrix (Full Dataset)", fontsize=14, pad=15)
    plt.ylabel('Real Label')
    plt.xlabel('Predicted Label')
    
    # Save the plot
    plt.tight_layout()
    plt.savefig(output_dir / "confusion_matrix.png", dpi=300)
    plt.close()
    print("[PLOTS] Saved confusion_matrix.png")

def plot_temporal_example(output_dir: Path):
    """
    Find a CSV file and generate a temporal EAR graph to show
    the visual difference between blinks and drowsiness.
    """
    project_root = output_dir.parent
    data_path = project_root / 'data'
    csv_files = list(data_path.glob('*.csv'))
    
    if not csv_files:
        return
        
    # Take the first available CSV
    df = load_and_preprocess_csv(csv_files[0])
    if 'timestamp_ms' not in df.columns or 'ear_mean' not in df.columns:
        return
        
    # Convert timestamp to seconds for readability
    df['time_s'] = df['timestamp_ms'] / 1000.0
    
    # Take the first 60 seconds as an example
    df_sample = df[df['time_s'] <= 60.0]
    
    if df_sample.empty:
        df_sample = df
        
    plt.figure(figsize=(14, 5))
    plt.plot(df_sample['time_s'], df_sample['ear_mean'], label='Mean EAR', color='blue', linewidth=1.5)
    
    # Highlight drowsy zones (label == 1)
    drowsy_mask = df_sample['label'] == 1
    if drowsy_mask.any():
        plt.fill_between(df_sample['time_s'], 0, df_sample['ear_mean'].max(), 
                         where=drowsy_mask, color='red', alpha=0.3, label='Drowsy (Drowsy)')
                         
    # Highlight yawn (label == 3) if present, with MAR
    yawn_mask = df_sample['label'] == 3
    if yawn_mask.any() and 'mar' in df_sample.columns:
        plt.plot(df_sample['time_s'], df_sample['mar'], label='MAR', color='orange', linewidth=1.5)
        plt.fill_between(df_sample['time_s'], 0, df_sample['mar'].max(), 
                         where=yawn_mask, color='orange', alpha=0.3, label='Yawn (Yawn)')
                         
    plt.axhline(y=0.20, color='r', linestyle='--', alpha=0.5, label='Critical EAR Threshold')
    
    plt.title("Temporal trend of EAR and MAR (Example Session)", fontsize=14)
    plt.xlabel("Time (seconds)", fontsize=12)
    plt.ylabel("Aspect Ratio", fontsize=12)
    plt.legend(loc="upper right")
    
    # Save the plot
    plt.tight_layout()
    plt.savefig(output_dir / "temporal_series_example.png", dpi=300)
    plt.close()
    print("[PLOTS] Saved temporal_series_example.png")


def generate_all_plots():
    print(f"\n========================================================")
    print(f" START GENERATION OF PLOTS")
    print(f"========================================================")
    
    project_root = Path(__file__).parent.parent
    output_dir = project_root / 'plots'
    output_dir.mkdir(exist_ok=True)
    
    df = create_dataset(window_size=15)
    if df.empty:
        print("\n[ERROR] No data found. Impossible to generate plots.")
        return
        
    plot_class_distribution(df, output_dir)
    plot_feature_boxplots(df, output_dir)
    
    # The confusion matrix requires the model to be trained beforehand
    model_path = project_root / 'models' / 'rf_model.pkl'
    if model_path.exists():
        plot_confusion_matrix(output_dir)
    else:
        print("[PLOTS] Skipping confusion_matrix.png")
        
    plot_temporal_example(output_dir)
    
    print(f"\n[SUCCESS] All plots have been saved in the folder: {output_dir}")

if __name__ == "__main__":
    generate_all_plots()
