# =============================================================================
# train_model.py — Machine Learning Model Training (Random Forest)
# =============================================================================
# Implements the offline training pipeline for Approach 2.
# Loads the structured temporal dataset, splits it into training and test sets,
# trains a RandomForestClassifier, evaluates its performance, and serialises
# the model to disk for real-time inference in main.py.
# =============================================================================

import os
import pickle
from pathlib import Path
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, accuracy_score, confusion_matrix

from dataset import create_dataset
from logger import LABEL_MAP

def train_and_evaluate(window_size: int = 15):
    """
    Runs the complete model training and evaluation pipeline.

    Loads the dataset generated from the temporal window features, splits
    it into train/test sets using stratification, trains a Random Forest
    classifier, prints classification reports, and saves the trained model.

    Args:
        window_size (int): Temporal window size (number of frames) to aggregate.

    Returns:
        None

    Academic purpose:
        Demonstrates the machine learning approach (Approach 2) for classifying
        temporal patterns in driving behaviour, highlighting how sequence-based
        classification helps suppress brief physiological spikes (like natural
        blinks) and reduces false alarms compared to static thresholds.
    """
    print(f"\n========================================================")
    print(f" STARTING TRAINING PIPELINE (Window Size: {window_size})")
    print(f"========================================================")
    
    # 1. Load dataset containing temporal window features
    df = create_dataset(window_size=window_size)
    if df.empty:
        print("\n[ERROR] Unable to proceed with training: empty dataset.")
        return

    # 2. Prepare X (feature vector) and y (ground truth labels)
    # Remove target column 'label' to get the feature matrix X
    X = df.drop(columns=['label'])
    y = df['label']
    
    # 3. Train/Test Split (80% training, 20% test)
    # Stratification ensures that classes are represented in equal proportions in both sets.
    # random_state ensures reproducibility of dataset partitions.
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)
    
    print(f"\n[TRAINING] Data split completed: {len(X_train)} train samples, {len(X_test)} test samples.")
    
    # 4. Initialize and Train the Random Forest Classifier
    # n_estimators=100 and max_depth=10 provide strong generalization capabilities.
    # n_jobs=-1 enables parallel computing using all available CPU cores.
    print("[TRAINING] Training Random Forest model...")
    rf_model = RandomForestClassifier(n_estimators=100, max_depth=10, random_state=42, n_jobs=-1)
    rf_model.fit(X_train, y_train)
    
    # 5. Evaluate Performance on the Unseen Test Set
    print("[EVALUATION] Evaluating model on the test set...")
    y_pred = rf_model.predict(X_test)
    
    acc = accuracy_score(y_test, y_pred)
    print(f"\n>> GLOBAL ACCURACY: {acc * 100:.2f}% <<\n")
    
    # Map class IDs to their text names, ensuring we only include classes present in the test partition
    present_classes = sorted(y_test.unique())
    target_names = [LABEL_MAP[c] for c in present_classes]
    
    print("CLASSIFICATION REPORT:")
    print(classification_report(y_test, y_pred, target_names=target_names))
    
    # 6. Serialise and Save the Trained Model to Disk
    project_root = Path(__file__).parent.parent
    models_dir = project_root / 'models'
    models_dir.mkdir(exist_ok=True)
    
    model_path = models_dir / 'rf_model.pkl'
    with open(model_path, 'wb') as f:
        pickle.dump(rf_model, f)
        
    print(f"[SAVING] Model successfully saved to: {model_path}")
    print("The model is ready to be integrated into the real-time inference pipeline!")
    
if __name__ == "__main__":
    train_and_evaluate(window_size=15)

