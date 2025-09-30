# src/train_intrusion_svm.py
#!/usr/bin/env python3
"""
Train an SVM on the network intrusion CSVs (Kaggle chethuhn/network-intrusion-dataset).

Usage (example):
  python src/train_intrusion_svm.py --data_dir data --output_dir models/svm_intrusion --sample_frac 0.5

Defaults use LinearSVC + CalibratedClassifierCV (fast SVM with probabilities).
"""
import argparse, json, sys
from pathlib import Path
import pandas as pd, numpy as np
from sklearn.model_selection import train_test_split
from sklearn.svm import LinearSVC, SVC
from sklearn.calibration import CalibratedClassifierCV
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix, classification_report, roc_auc_score
from joblib import dump
import warnings
warnings.filterwarnings("ignore")

COMMON_LABEL_NAMES = ["label", "Label", "LabelName", "attack", "Attack", "class", "Class", "Result", "result"]

def find_csvs(data_dir: Path):
    return list(data_dir.glob("**/*.csv"))

def detect_label_col(df: pd.DataFrame):
    for c in COMMON_LABEL_NAMES:
        if c in df.columns:
            return c
    # fallback: pick object dtype column with small unique values
    for c in df.columns:
        if df[c].dtype == object:
            nunq = df[c].nunique(dropna=True)
            if 2 <= nunq <= 200:
                return c
    return None

def load_and_concat(csv_paths, sample_frac=1.0, max_rows=None, random_state=42):
    dfs = []
    total = 0
    for p in csv_paths:
        df = pd.read_csv(p, low_memory=False)
        if sample_frac < 1.0:
            df = df.sample(frac=sample_frac, random_state=random_state)
        if max_rows:
            if total >= max_rows:
                break
            need = max_rows - total
            if len(df) > need:
                df = df.sample(n=need, random_state=random_state)
        dfs.append(df)
        total += len(df)
    if not dfs:
        raise RuntimeError("No dataframes loaded.")
    return pd.concat(dfs, ignore_index=True)

def map_label_to_binary(series: pd.Series):
    # maps BENIGN -> 0, everything else -> 1
    if series.dtype == object:
        s = series.fillna("").astype(str).str.lower()
        return s.apply(lambda x: 0 if "benign" in x else 1).astype(int)
    else:
        # numeric: treat 0 as benign, non-zero as attack
        return (series.fillna(0) != 0).astype(int).astype(int)

def build_feature_matrix(df: pd.DataFrame):
    # Keep numeric columns only (common for intrusion datasets)
    num = df.select_dtypes(include=[np.number]).copy()
    # Drop columns with >50% NaN
    thresh = int(0.5 * len(num))
    # replace infinities with NaN so they count toward the NaN threshold
    num = num.replace([np.inf, -np.inf], np.nan)
    num = num.loc[:, num.isna().sum() <= thresh]
    # Fill remaining NaNs with column median (robust) then replace any leftover non-finite
    if num.shape[1] == 0:
        raise RuntimeError("No numeric features available after filtering.")
    # compute medians and fill
    medians = num.median(axis=0)
    num = num.fillna(medians)
    # ensure finite values: replace any remaining inf/nan with 0
    num = num.replace([np.inf, -np.inf], np.nan).fillna(0)
    # clip extremely large values to a safe range to avoid float overflows in sklearn
    CLIP_VAL = 1e12
    num = num.clip(lower=-CLIP_VAL, upper=CLIP_VAL)
    return num

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data_dir", type=str, default="data", help="Folder with dataset CSVs")
    parser.add_argument("--output_dir", type=str, default="models/svm_intrusion", help="where to save model+metrics")
    parser.add_argument("--sample_frac", type=float, default=1.0, help="sample fraction for speed (0-1)")
    parser.add_argument("--max_rows", type=int, default=None, help="cap total rows (for quick tests)")
    parser.add_argument("--test_size", type=float, default=0.2)
    parser.add_argument("--random_state", type=int, default=42)
    parser.add_argument("--use_svc", action="store_true", help="If set, use sklearn.svm.SVC(probability=True) instead of LinearSVC (slower)")
    args = parser.parse_args()

    data_dir = Path(args.data_dir)
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    csvs = find_csvs(data_dir)
    if not csvs:
        raise RuntimeError(f"No CSV files found under {data_dir}. Download and unzip the Kaggle dataset into this folder.")
    print(f"Found {len(csvs)} CSV(s). Loading & concatenating...")
    df = load_and_concat(csvs, sample_frac=args.sample_frac, max_rows=args.max_rows, random_state=args.random_state)
    print("Full dataframe shape:", df.shape)

    label_col = detect_label_col(df)
    if not label_col:
        raise RuntimeError("Could not detect label column automatically. Inspect df.columns and set label manually in code.")
    print("Detected label column:", label_col)

    y = map_label_to_binary(df[label_col])
    X_df = df.drop(columns=[label_col])
    X = build_feature_matrix(X_df)   # numeric features
    print("Feature matrix shape:", X.shape)

    # train/test split (stratify if possible)
    strat = y if len(np.unique(y)) > 1 else None
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=args.test_size, random_state=args.random_state, stratify=strat)
    print("Train/test sizes:", X_train.shape, X_test.shape)

    # Build SVM pipeline
    if args.use_svc:
        print("Using SVC(probability=True) — slower on large data.")
        svm_clf = SVC(probability=True, class_weight="balanced", random_state=args.random_state)
        pipeline = Pipeline([("scale", StandardScaler()), ("clf", svm_clf)])
    else:
        # LinearSVC + CalibratedClassifierCV (fast + gives predict_proba)
        print("Using LinearSVC + CalibratedClassifierCV (fast linear SVM with probabilities).")
        base = Pipeline([("scale", StandardScaler()), ("svc", LinearSVC(class_weight="balanced", max_iter=10000, random_state=args.random_state))])
        calibrated = CalibratedClassifierCV(base, cv=3)  # fits base inside; returns probabilities
        pipeline = calibrated

    print("Fitting model (this can take a while)...")
    pipeline.fit(X_train, y_train)
    print("Fitting complete.")

    # Predictions & metrics
    y_pred = pipeline.predict(X_test)
    y_proba = None
    try:
        y_proba = pipeline.predict_proba(X_test)[:, 1]
    except Exception:
        y_proba = None

    metrics = {
        "n_test": int(len(y_test)),
        "accuracy": float(accuracy_score(y_test, y_pred)),
        "precision": float(precision_score(y_test, y_pred, zero_division=0)),
        "recall": float(recall_score(y_test, y_pred, zero_division=0)),
        "f1": float(f1_score(y_test, y_pred, zero_division=0)),
        "confusion_matrix": confusion_matrix(y_test, y_pred).tolist(),
        "classification_report": classification_report(y_test, y_pred, output_dict=True),
        "roc_auc": float(roc_auc_score(y_test, y_proba)) if (y_proba is not None and len(np.unique(y_test)) > 1) else None
    }

    # Save model and metrics
    model_path = out_dir / "svm_pipeline.joblib"
    dump(pipeline, model_path)
    with open(out_dir / "metrics.json", "w") as f:
        json.dump(metrics, f, indent=2)

    print("Saved model to:", model_path)
    print("Saved metrics to:", out_dir / "metrics.json")
    print("Metrics:", json.dumps(metrics, indent=2))

if __name__ == "__main__":
    main()
