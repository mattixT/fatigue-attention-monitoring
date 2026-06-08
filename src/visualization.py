# =============================================================================
# visualization.py — Academic Plots and Confusion Matrix Generator
# =============================================================================
# Generates scientific plots and charts from the logged session datasets.
# Responsibilities:
# - Load dataset files via dataset.py.
# - Generate high-resolution figures (distribution, boxplots, confusion matrix, time-series).
# - Export figures to the project's plots/ directory for use in research reports.
# =============================================================================

import os
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path
from sklearn.metrics import confusion_matrix
import pickle

from dataset import create_dataset, load_and_preprocess_csv
from logger import LABEL_MAP

# Set Seaborn theme and palette for professional academic styling
sns.set_theme(style="whitegrid", palette="muted")


def plot_class_distribution(df: pd.DataFrame, output_dir: Path):
    """
    Generates a bar chart of the class sample distribution across temporal windows.

    Plots a count chart representing the frequency of each category (normal,
    drowsy, distracted, yawn) to evaluate class representation and balance.

    Args:
        df (pd.DataFrame): The pre-processed dataset with extracted temporal window features.
        output_dir (Path): The output directory where the plot PNG image will be saved.

    Returns:
        None

    Academic purpose:
        Provides a visualization of class distribution. Identifying whether classes
        are balanced or imbalanced helps justify model training techniques (such as
        stratified splits) and explains potential bias in classification metrics.
    """
    plt.figure(figsize=(8, 6))
    
    # Map numerical labels to their corresponding string names
    df['label_name'] = df['label'].map(LABEL_MAP)
    
    # Plot class counts ordering them by their standard ID mapping
    ax = sns.countplot(data=df, x='label_name', order=[LABEL_MAP[i] for i in range(4)])
    plt.title("Distribution of Classes in the Dataset (Time Windows)", fontsize=14, pad=15)
    plt.xlabel("Behavioral State", fontsize=12)
    plt.ylabel("Number of Samples (Windows)", fontsize=12)
    
    # Annotate bar heights on top of each category bar
    for p in ax.patches:
        ax.annotate(f'{int(p.get_height())}', (p.get_x() + p.get_width() / 2., p.get_height()),
                    ha='center', va='center', xytext=(0, 5), textcoords='offset points')

    # Apply tight layout and save figure with high resolution (300 DPI)
    plt.tight_layout()
    plt.savefig(output_dir / "class_distribution.png", dpi=300)
    plt.close()
    print("[PLOTS] Saved class_distribution.png")


def plot_feature_boxplots(df: pd.DataFrame, output_dir: Path):
    """
    Generates side-by-side boxplots for EAR and MAR across different classes.

    Renders a comparative distribution plot to visually assess the separability
    of geometric features across various driver behaviors.

    Args:
        df (pd.DataFrame): The pre-processed dataset with rolling statistics features.
        output_dir (Path): The output directory where the boxplot PNG image will be saved.

    Returns:
        None

    Academic purpose:
        Demonstrates feature separability. By displaying the distribution spread
        and overlap of EAR and MAR across different behavioral classes, it shows
        why fixed thresholding (Approach 1) yields false positives (e.g. natural
        blinks overlapping with drowsiness) and motivates using Machine Learning.
    """
    fig, axes = plt.subplots(1, 2, figsize=(14, 6))
    df['label_name'] = df['label'].map(LABEL_MAP)
    
    # Left subplot: EAR distribution (Mean of the sliding temporal window)
    sns.boxplot(data=df, x='label_name', y='ear_mean_mean', ax=axes[0])
    axes[0].set_title("Distribution of EAR (Eye Aspect Ratio) by Class", fontsize=12)
    axes[0].set_ylabel("EAR Mean (15-frame window)")
    axes[0].set_xlabel("")
    
    # Right subplot: MAR distribution (Mean of the sliding temporal window)
    sns.boxplot(data=df, x='label_name', y='mar_mean', ax=axes[1])
    axes[1].set_title("Distribution of MAR (Mouth Aspect Ratio) by Class", fontsize=12)
    axes[1].set_ylabel("MAR Mean (15-frame window)")
    axes[1].set_xlabel("")
    
    # Save the boxplots figure
    plt.tight_layout()
    plt.savefig(output_dir / "feature_boxplots.png", dpi=300)
    plt.close()
    print("[PLOTS] Saved feature_boxplots.png")


def plot_confusion_matrix(output_dir: Path, window_size: int = 15):
    """
    Loads the trained model and plots a confusion matrix on the entire dataset.

    Computes predicted labels, compares them with ground truth, and renders
    a heatmap visualizing true positives, false positives, and false negatives.

    Args:
        output_dir (Path): The output directory where the heatmap PNG image will be saved.
        window_size (int): Temporal window size (number of frames) used in dataset creation.

    Returns:
        None

    Academic purpose:
        Presents the key classifier evaluation metric. Displays which classes are
        frequently confused (such as drowsiness vs yawning) to highlight the model's
        predictive strengths and guide improvements in feature extraction.
    """
    project_root = output_dir.parent
    model_path = project_root / 'models' / 'rf_model.pkl'
    
    # Validate model path before evaluating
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
    
    # Compute confusion matrix and labels
    cm = confusion_matrix(y_true, y_pred)
    present_classes = sorted(y_true.unique())
    labels = [LABEL_MAP[c] for c in present_classes]
    
    # Render confusion matrix heatmap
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
    Locates a session CSV file and generates a temporal EAR/MAR trend graph.

    Plots aspect ratio values over time, highlighting regions annotated as
    drowsy or yawning to visually contrast brief blinks from prolonged events.

    Args:
        output_dir (Path): The output directory where the time-series PNG image will be saved.

    Returns:
        None

    Academic purpose:
        Provides temporal qualitative analysis. Visually contrasts a short, natural
        physiological eye blink from a sustained drowsiness drop (microsleep),
        illustrating why temporal buffering or sequence classifiers are necessary.
    """
    project_root = output_dir.parent
    data_path = project_root / 'data'
    csv_files = list(data_path.glob('*.csv'))
    
    # Ensure at least one dataset CSV is present
    if not csv_files:
        return
        
    # Process the first available session log
    df = load_and_preprocess_csv(csv_files[0])
    if 'timestamp_ms' not in df.columns or 'ear_mean' not in df.columns:
        return
        
    # Convert timestamps from milliseconds to seconds
    df['time_s'] = df['timestamp_ms'] / 1000.0
    
    # Select the first 60 seconds of the recording for display clarity
    df_sample = df[df['time_s'] <= 60.0]
    
    if df_sample.empty:
        df_sample = df
        
    plt.figure(figsize=(14, 5))
    plt.plot(df_sample['time_s'], df_sample['ear_mean'], label='Mean EAR', color='blue', linewidth=1.5)
    
    # Highlight drowsy intervals (annotated label == 1) in light red
    drowsy_mask = df_sample['label'] == 1
    if drowsy_mask.any():
        plt.fill_between(df_sample['time_s'], 0, df_sample['ear_mean'].max(), 
                         where=drowsy_mask, color='red', alpha=0.3, label='Drowsy State (Ground Truth)')
                         
    # Highlight yawning intervals (annotated label == 3) and plot MAR if available
    yawn_mask = df_sample['label'] == 3
    if yawn_mask.any() and 'mar' in df_sample.columns:
        plt.plot(df_sample['time_s'], df_sample['mar'], label='MAR', color='orange', linewidth=1.5)
        plt.fill_between(df_sample['time_s'], 0, df_sample['mar'].max(), 
                         where=yawn_mask, color='orange', alpha=0.3, label='Yawn State (Ground Truth)')
                         
    # Plot standard critical threshold line (0.20/0.25 standard)
    plt.axhline(y=0.20, color='r', linestyle='--', alpha=0.5, label='Critical EAR Threshold')
    
    plt.title("Temporal trend of EAR and MAR (Example Session)", fontsize=14)
    plt.xlabel("Time (seconds)", fontsize=12)
    plt.ylabel("Aspect Ratio Value", fontsize=12)
    plt.legend(loc="upper right")
    
    # Save the time-series plot
    plt.tight_layout()
    plt.savefig(output_dir / "temporal_series_example.png", dpi=300)
    plt.close()
    print("[PLOTS] Saved temporal_series_example.png")


def generate_all_plots():
    """
    Orchestrates the creation and export of all scientific visualization plots.

    Loads the dataset, creates the plots directory, and executes individual
    plotting functions for class distribution, boxplots, confusion matrices, and
    temporal series.

    Args:
        None

    Returns:
        None

    Academic purpose:
        Serves as the main plotting pipeline, generating high-resolution vector
        graphics and confusion matrices suitable for academic publication and reports.
    """
    print(f"\n========================================================")
    print(f" STARTING GENERATION OF PLOTS")
    print(f"========================================================")
    
    project_root = Path(__file__).parent.parent
    output_dir = project_root / 'plots'
    output_dir.mkdir(exist_ok=True)
    
    # Create the dataset utilizing standard 15-frame window sizes
    df = create_dataset(window_size=15)
    if df.empty:
        print("\n[ERROR] No data found. Unable to generate plots.")
        return
        
    plot_class_distribution(df, output_dir)
    plot_feature_boxplots(df, output_dir)
    
    # Confusion matrix generation depends on a trained random forest model pkl file
    model_path = project_root / 'models' / 'rf_model.pkl'
    if model_path.exists():
        plot_confusion_matrix(output_dir)
    else:
        print("[PLOTS] Skipping confusion_matrix.png (model not trained yet)")
        
    plot_temporal_example(output_dir)
    
    print(f"\n[SUCCESS] All plots successfully generated and saved in: {output_dir}")


if __name__ == "__main__":
    generate_all_plots()
