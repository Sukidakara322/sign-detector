"""
Train the letter/control classifier from data/gestures.csv.

Reads the recorded samples, trains a small scikit-learn pipeline
(StandardScaler + SVM with probability estimates), reports how accurate it is
via cross-validation, and saves the result to sign_model.joblib.

The trained model maps a 86-length feature vector (from handcore.hands_to_features)
to a class label (a letter A-Z, or a control: SPACE / BACKSP / MODE).

Run:  python train_model.py
"""

import os
import csv
import numpy as np
import joblib

from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.neighbors import KNeighborsClassifier
from sklearn.model_selection import cross_val_score

import handcore as hc

HERE = os.path.dirname(os.path.abspath(__file__))
CSV_PATH = os.path.join(HERE, "data", "gestures.csv")
MODEL_OUT = os.path.join(HERE, "sign_model.joblib")

MIN_PER_CLASS = 10  # warn below this


def load_dataset(path):
    X, y = [], []
    with open(path, newline="") as f:
        reader = csv.reader(f)
        next(reader, None)  # header
        for row in reader:
            if not row:
                continue
            y.append(row[0])
            X.append([float(v) for v in row[1:]])
    return np.array(X, dtype=np.float32), np.array(y)


def train(csv_path=CSV_PATH, model_out=MODEL_OUT):
    """Train and save the model. Returns a human-readable report string.

    Safe to call from the menu app; never raises for the common empty/too-few
    cases, just returns an explanatory message instead.
    """
    if not os.path.exists(csv_path):
        return "No dataset found. Record some signs first (Collect Data)."

    X, y = load_dataset(csv_path)
    if len(X) == 0:
        return "Dataset is empty. Record some signs first."

    lines = []
    if X.shape[1] != hc.FEATURE_LEN:
        lines.append(f"WARNING: feature length {X.shape[1]} != {hc.FEATURE_LEN}; "
                     "you may need to re-record.")

    classes, counts = np.unique(y, return_counts=True)
    lines.append("Classes / samples:")
    for c, n in zip(classes, counts):
        flag = "  (too few)" if n < MIN_PER_CLASS else ""
        lines.append(f"  {c:6} {n}{flag}")

    if len(classes) < 2:
        lines.append("")
        lines.append("Need at least 2 different classes to train.")
        return "\n".join(lines)

    # KNN on normalized landmarks: native predict_proba (neighbor vote gives us
    # a confidence), trains instantly, and is a strong baseline for this task.
    n_neighbors = int(min(5, counts.min()))
    model = make_pipeline(
        StandardScaler(),
        KNeighborsClassifier(n_neighbors=max(1, n_neighbors), weights="distance"),
    )

    min_count = counts.min()
    if min_count >= 3 and len(X) >= 10:
        k = int(min(5, min_count))
        scores = cross_val_score(model, X, y, cv=k)
        lines.append("")
        lines.append(f"Cross-val accuracy ({k}-fold): "
                     f"{scores.mean()*100:.1f}% (+/- {scores.std()*100:.1f}%)")
    else:
        lines.append("")
        lines.append("(Too few samples for an accuracy estimate.)")

    model.fit(X, y)
    joblib.dump({"model": model, "feature_len": hc.FEATURE_LEN,
                 "classes": list(classes)}, model_out)
    lines.append("")
    lines.append("Model saved. LETTER mode is ready.")
    return "\n".join(lines)


def main():
    print(train())


if __name__ == "__main__":
    main()
