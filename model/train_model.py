"""
Attritio — Dynamic ML Model Training Engine
Supports dynamic training on user-uploaded CSV datasets with custom feature selection,
imputation, scaling, model evaluation (Logistic Regression & Random Forest), and feature importance extraction.
"""

import os
import json
import joblib
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score, confusion_matrix
)

MODEL_DIR = os.path.dirname(__file__)
RANDOM_STATE = 42

DEFAULT_FEATURES = [
    "attendance_pct",
    "avg_quiz_score",
    "assignment_submission_delay_days",
    "participation_score",
    "grade_trend",
    "prev_semester_gpa",
]
DEFAULT_TARGET = "dropout_risk"


def generate_sample_dataset(n=1000):
    """Generates a realistic synthetic student dataset template."""
    rng = np.random.default_rng(RANDOM_STATE)
    student_ids = [f"STU-{1000 + i}" for i in range(n)]
    names = [
        "Aditi Rao", "Marcus Ibe", "Priya Nandan", "Tomás Rivera", "Wen Zhao",
        "Fatima Siddiqui", "Elena Petrova", "James Wilson", "Aarav Sharma", "Sofia Rossi",
        "Chen Wei", "Amara Okeke", "Lucas Silva", "Zoe Kowalski", "Yusuf Hassan"
    ]
    student_names = [rng.choice(names) + f" ({i+1})" for i in range(n)]

    attendance = rng.normal(78, 14, n).clip(20, 100).round(1)
    quiz = rng.normal(68, 16, n).clip(0, 100).round(1)
    delay = rng.exponential(2.5, n).clip(0, 20).round(1)
    participation = rng.normal(64, 18, n).clip(0, 100).round(1)
    grade_trend = rng.normal(0.5, 4, n).round(2)
    prev_gpa = rng.normal(2.9, 0.65, n).clip(0, 4).round(2)

    risk_score = (
        -0.04 * attendance
        - 0.03 * quiz
        + 0.16 * delay
        - 0.02 * participation
        - 0.05 * grade_trend
        - 0.65 * prev_gpa
    )
    risk_prob = 1 / (1 + np.exp(-(risk_score - risk_score.mean()) / risk_score.std()))
    dropout = rng.binomial(1, risk_prob)

    df = pd.DataFrame({
        "student_id": student_ids,
        "student_name": student_names,
        "attendance_pct": attendance,
        "avg_quiz_score": quiz,
        "assignment_submission_delay_days": delay,
        "participation_score": participation,
        "grade_trend": grade_trend,
        "prev_semester_gpa": prev_gpa,
        "dropout_risk": dropout,
    })
    return df


def save_sample_template_csv():
    """Saves a sample template CSV for users to download."""
    df = generate_sample_dataset(n=200)
    template_path = os.path.join(MODEL_DIR, "sample_students_template.csv")
    df.to_csv(template_path, index=False)
    return template_path


def detect_target_and_features(df):
    """Auto-detects target column and numeric feature candidates."""
    cols = df.columns.tolist()
    target_candidates = ["dropout_risk", "target", "dropout", "output", "label", "at_risk"]
    target_col = None
    for cand in target_candidates:
        matched = [c for c in cols if c.strip().lower() == cand]
        if matched:
            target_col = matched[0]
            break

    if not target_col:
        target_col = cols[-1]

    feature_cols = []
    for c in cols:
        if c == target_col:
            continue
        c_lower = c.lower()
        if any(w in c_lower for w in ["student_id", "student_name"]) and not pd.api.types.is_numeric_dtype(df[c]):
            continue
        if pd.api.types.is_numeric_dtype(df[c]):
            feature_cols.append(c)

    return target_col, feature_cols


def prepare_target_vector(y_raw):
    """Converts raw target values (numbers or strings) to binary 0/1 integers."""
    if pd.api.types.is_numeric_dtype(y_raw):
        unique_vals = np.sort(y_raw.dropna().unique())
        if len(unique_vals) == 2:
            val_map = {unique_vals[0]: 0, unique_vals[1]: 1}
            return y_raw.map(val_map).values
        else:
            median_val = y_raw.median()
            return (y_raw > median_val).astype(int).values
    else:
        y_str = y_raw.astype(str).str.strip().str.lower()
        positive_words = ["1", "true", "yes", "dropout", "risk", "high", "at risk", "positive"]
        y_binary = y_str.isin(positive_words).astype(int).values
        return y_binary


def train_custom_model(df: pd.DataFrame, target_col: str = None, feature_cols: list = None):
    """
    Trains Logistic Regression and Random Forest models on any input DataFrame.
    Saves model.pkl, scaler.pkl, imputer.pkl, and model_meta.json.
    """
    df = df.copy()
    df.columns = [c.strip() for c in df.columns]

    if not target_col or target_col not in df.columns:
        auto_target, auto_features = detect_target_and_features(df)
        target_col = target_col if (target_col and target_col in df.columns) else auto_target
        if not feature_cols:
            feature_cols = auto_features

    if not feature_cols:
        target_col, feature_cols = detect_target_and_features(df)

    if not feature_cols:
        raise ValueError("No numeric feature columns found in dataset.")

    X_raw = df[feature_cols]
    y_binary = prepare_target_vector(df[target_col])

    # Impute missing numeric values
    imputer = SimpleImputer(strategy="median")
    X_imputed = imputer.fit_transform(X_raw)

    # Calculate dataset feature baselines & correlation directions
    baselines = {}
    directions = {}
    for i, col in enumerate(feature_cols):
        col_series = pd.Series(X_imputed[:, i])
        baselines[col] = float(col_series.median())
        corr = col_series.corr(pd.Series(y_binary))
        directions[col] = 1 if (pd.isna(corr) or corr >= 0) else -1

    # Split dataset
    stratify_arg = y_binary if len(np.unique(y_binary)) > 1 and np.min(np.bincount(y_binary)) > 1 else None
    X_train, X_test, y_train, y_test = train_test_split(
        X_imputed, y_binary, test_size=0.2, random_state=RANDOM_STATE, stratify=stratify_arg
    )

    # Scale features
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    # Model 1: Logistic Regression
    lr = LogisticRegression(max_iter=1000, random_state=RANDOM_STATE)
    lr.fit(X_train_scaled, y_train)
    lr_preds = lr.predict(X_test_scaled)
    lr_recall = recall_score(y_test, lr_preds, zero_division=0)
    lr_acc = accuracy_score(y_test, lr_preds)
    lr_prec = precision_score(y_test, lr_preds, zero_division=0)
    lr_f1 = f1_score(y_test, lr_preds, zero_division=0)

    # Model 2: Random Forest
    rf = RandomForestClassifier(
        n_estimators=150, max_depth=6, random_state=RANDOM_STATE, class_weight="balanced"
    )
    rf.fit(X_train, y_train)
    rf_preds = rf.predict(X_test)
    rf_recall = recall_score(y_test, rf_preds, zero_division=0)
    rf_acc = accuracy_score(y_test, rf_preds)
    rf_prec = precision_score(y_test, rf_preds, zero_division=0)
    rf_f1 = f1_score(y_test, rf_preds, zero_division=0)

    # Choose model prioritizing Recall
    if rf_recall > lr_recall or (rf_recall == lr_recall and rf_f1 >= lr_f1):
        chosen_name = "random_forest"
        chosen_model = rf
        needs_scaler = False
        importances = dict(zip(feature_cols, [round(float(v), 4) for v in rf.feature_importances_]))
        test_preds = rf_preds
        metrics = {
            "accuracy": round(float(rf_acc), 4),
            "precision": round(float(rf_prec), 4),
            "recall": round(float(rf_recall), 4),
            "f1": round(float(rf_f1), 4),
        }
    else:
        chosen_name = "logistic_regression"
        chosen_model = lr
        needs_scaler = True
        importances = dict(zip(feature_cols, [round(float(abs(v)), 4) for v in lr.coef_[0]]))
        test_preds = lr_preds
        metrics = {
            "accuracy": round(float(lr_acc), 4),
            "precision": round(float(lr_prec), 4),
            "recall": round(float(lr_recall), 4),
            "f1": round(float(lr_f1), 4),
        }

    conf_mat = confusion_matrix(y_test, test_preds).tolist()

    # Save artifacts
    joblib.dump(chosen_model, os.path.join(MODEL_DIR, "model.pkl"))
    joblib.dump(scaler, os.path.join(MODEL_DIR, "scaler.pkl"))
    joblib.dump(imputer, os.path.join(MODEL_DIR, "imputer.pkl"))

    meta = {
        "model_name": chosen_name,
        "needs_scaler": needs_scaler,
        "target_col": target_col,
        "features": feature_cols,
        "feature_importances": importances,
        "feature_baselines": baselines,
        "feature_directions": directions,
        "test_metrics": metrics,
        "confusion_matrix": conf_mat,
        "dataset_rows": len(df),
        "at_risk_ratio": round(float(np.mean(y_binary)), 3),
    }

    with open(os.path.join(MODEL_DIR, "model_meta.json"), "w") as f:
        json.dump(meta, f, indent=2)

    return meta


if __name__ == "__main__":
    print("Generating sample dataset and training baseline model...")
    df_sample = generate_sample_dataset()
    save_sample_template_csv()
    meta_info = train_custom_model(df_sample)
    print("Training completed successfully!")
    print(f"Selected model: {meta_info['model_name']} (Recall: {meta_info['test_metrics']['recall']:.2%})")