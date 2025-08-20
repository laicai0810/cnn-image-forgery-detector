# ps_detector/evaluation/metrics.py
import numpy as np
from sklearn.metrics import (classification_report, confusion_matrix, roc_auc_score,
                             precision_score, recall_score, f1_score)
from collections import Counter


def evaluate_predictions_detailed(y_true, y_pred_label, y_pred_prob=None, model_name="Model"):
    """
    Calculates and prints a detailed evaluation of model predictions.
    """
    print(f"\n===== {model_name} Performance Evaluation =====")

    y_true = np.array(y_true).astype(int)
    y_pred_label = np.array(y_pred_label).astype(int)

    if len(y_true) != len(y_pred_label) or len(y_true) == 0:
        print("  Evaluation Error: Input arrays have mismatched lengths or are empty.")
        return

    print(f"  Total samples evaluated: {len(y_true)}")
    print(f"  True label distribution: {Counter(y_true)}")
    print(f"  Predicted label distribution: {Counter(y_pred_label)}")

    if len(set(y_true)) < 2:
        print("  Warning: Only one class present in true labels. Some metrics are not applicable.")
        return

    try:
        print("\n  Confusion Matrix:")
        print(confusion_matrix(y_true, y_pred_label))

        print("\n  Classification Report:")
        print(classification_report(y_true, y_pred_label, target_names=['Real (0)', 'Forged (1)'], zero_division=0))

        print("--- Forgery Class (1) Specific Metrics ---")
        precision_ps = precision_score(y_true, y_pred_label, pos_label=1, zero_division=0)
        recall_ps = recall_score(y_true, y_pred_label, pos_label=1, zero_division=0)
        f1_ps = f1_score(y_true, y_pred_label, pos_label=1, zero_division=0)

        print(f"  Precision: {precision_ps:.4f}")
        print(f"  Recall (Sensitivity): {recall_ps:.4f}")
        print(f"  F1-Score: {f1_ps:.4f}")

        if y_pred_prob is not None:
            y_pred_prob = np.array(y_pred_prob).astype(float)
            if len(y_true) == len(y_pred_prob):
                auc_val = roc_auc_score(y_true, y_pred_prob)
                print(f"\n  Area Under ROC Curve (AUC): {auc_val:.4f}")

    except Exception as e:
        print(f"  An error occurred during evaluation: {e}")

    print("=" * 45)

