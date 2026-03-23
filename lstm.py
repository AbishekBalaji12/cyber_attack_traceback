
import time
import numpy as np
import pandas as pd
from sklearn.kernel_approximation import RBFSampler
from sklearn.ensemble import IsolationForest
from sklearn.neighbors import LocalOutlierFactor
from sklearn.covariance import EllipticEnvelope
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix, classification_report
import matplotlib.pyplot as plt
import seaborn as sns
import pickle
import os

# ----------------------- Config -----------------------
DATA_PATH = "UNSW_NB15_training-set.csv"   # path to dataset (csv). Replace if needed.
OUTPUT_DIR = "ids_rff_ensemble_output"
os.makedirs(OUTPUT_DIR, exist_ok=True)

RFF_COMPONENTS = 500   # more components => more expressive; 200-1000 typical
RFF_GAMMA = 0.1       # RBF gamma (1 / (2 * sigma^2)); tune if needed

IF_N_ESTIMATORS = 200
LOF_N_NEIGHBORS = 35
ELLIPTIC_SUPPORT_FRACTION = 0.9  # robust covariance

THRESHOLD_PERCENTILE = 95  # percentile of train anomaly scores to mark anomaly

RANDOM_STATE = 42
# ------------------------------------------------------

def load_and_prepare(path):
    df = pd.read_csv(path)
    print("Loaded:", path, "shape:", df.shape)

    # Try to detect label columns
    label_col = None
    for c in df.columns:
        if c.lower().strip() in ("attack_cat","attack category","attack-cat","label"):
            label_col = c
            break
    if label_col is None and 'label' in df.columns:
        label_col = 'label'
    print("Detected label column:", label_col)

    # If attack_cat exists (multi-class), create a binary label: 0=normal, 1=attack
    y = None
    if label_col:
        if df[label_col].dtype == object:
            # 'Normal' vs others
            y = (df[label_col].astype(str) != 'Normal').astype(int)
        else:
            # assume numeric 0/1
            y = (df[label_col] != 0).astype(int)

    # Drop id-like or textual fields that are not useful directly (keep needed)
    drop_cols = []
    for c in df.columns:
        if c.lower() in ('id','flow_id','srcip','dstip','sport','dport','label','attack_cat'):
            drop_cols.append(c)
    # Also drop columns with single value
    for c in df.columns:
        if df[c].nunique() <= 1:
            drop_cols.append(c)
    drop_cols = list(set(drop_cols))
    X = df.drop(columns=drop_cols, errors='ignore')

    # Encode categorical columns quickly with LabelEncoder (safe, fast)
    cat_cols = X.select_dtypes(include=['object']).columns.tolist()
    for c in cat_cols:
        X[c] = LabelEncoder().fit_transform(X[c].fillna("NA").astype(str))

    # Fill missing, scale
    X = X.fillna(0)
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    return X_scaled, y, scaler, X.columns.tolist()

def train_ensemble(X_train, n_rff=RFF_COMPONENTS, gamma=RFF_GAMMA):
    t0 = time.time()
    # Map features with RFF
    rff = RBFSampler(n_components=n_rff, gamma=gamma, random_state=RANDOM_STATE)
    X_rff = rff.fit_transform(X_train)
    print(f"RFF mapping: {X_train.shape} -> {X_rff.shape} (t={time.time()-t0:.2f}s)")

    # Fit detectors (train only on 'normal' data; X_train should be normal-only)
    t0 = time.time()
    iso = IsolationForest(n_estimators=IF_N_ESTIMATORS, contamination='auto', random_state=RANDOM_STATE, n_jobs=-1)
    iso.fit(X_rff)
    print("Trained IsolationForest (t={:.2f}s)".format(time.time()-t0))

    t0 = time.time()
    lof = LocalOutlierFactor(n_neighbors=LOF_N_NEIGHBORS, novelty=True, contamination='auto')
    lof.fit(X_rff)
    print("Trained LOF (novelty=True) (t={:.2f}s)".format(time.time()-t0))

    t0 = time.time()
    ell = EllipticEnvelope(support_fraction=ELLIPTIC_SUPPORT_FRACTION, random_state=RANDOM_STATE)
    ell.fit(X_rff)
    print("Trained EllipticEnvelope (t={:.2f}s)".format(time.time()-t0))

    # Return fitted objects
    return {
        "rff": rff,
        "iso": iso,
        "lof": lof,
        "ell": ell
    }

def detector_scores(ensemble, X):
    """Return dictionary of raw anomaly scores for each detector.
    Higher score -> more anomalous. We'll normalize later."""
    # Map features
    Xr = ensemble['rff'].transform(X)

    # IsolationForest: decision_function -> higher is more normal, so we invert
    iso_score = -ensemble['iso'].decision_function(Xr)  # higher -> more anomalous

    # LOF (novelty=True): negative_outlier_factor_ not available for predict; use score_samples -> higher = more normal, so invert
    lof_score = -ensemble['lof'].score_samples(Xr)

    # EllipticEnvelope: negative Mahalanobis distance? use -score_samples (higher = anomaly)
    ell_score = -ensemble['ell'].score_samples(Xr)

    return {
        "iso": iso_score,
        "lof": lof_score,
        "ell": ell_score
    }

def normalize_and_aggregate(scores_dict):
    """Normalize each score array to 0-1 (min-max) then take mean across detectors."""
    arrs = []
    for k, v in scores_dict.items():
        v = np.array(v).astype(float)
        # robust min-max: clip extreme percentiles to reduce outlier impact
        lo = np.percentile(v, 2)
        hi = np.percentile(v, 98)
        v = np.clip(v, lo, hi)
        # min-max
        v_norm = (v - v.min()) / (v.max() - v.min() + 1e-9)
        arrs.append(v_norm)
    # Stack and average
    stacked = np.vstack(arrs)  # shape (n_detectors, n_samples)
    agg = np.mean(stacked, axis=0)
    return agg

def fit_and_eval(X, y=None):
    # If labels present, split normally but train detectors on normal-only portion
    if y is not None:
        # find normal rows
        normal_idx = np.where(y == 0)[0]
        if len(normal_idx) < 100:
            print("Warning: too few normal samples; using small sample for detector training.")
        # sample normal rows for detector training
        rng = np.random.RandomState(RANDOM_STATE)
        sample_idx = rng.choice(normal_idx, size=max(100, int(0.2 * len(normal_idx))), replace=False)
        X_train_det = X[sample_idx]
        # For evaluation we will use a held-out test set: split the entire data
        from sklearn.model_selection import train_test_split
        X_train_all, X_test_all, y_train_all, y_test_all = train_test_split(X, y, test_size=0.25, random_state=RANDOM_STATE, stratify=y)
        # But detectors are trained on normal-only subset (from X_train_det)
        ensemble = train_ensemble(X_train_det)
        # Compute scores on test set
        scores = detector_scores(ensemble, X_test_all)
        agg_scores = normalize_and_aggregate(scores)
        # choose threshold from training normal detector scores: compute scores on the same training normal set
        train_scores = detector_scores(ensemble, X_train_det)
        train_agg = normalize_and_aggregate(train_scores)
        thresh = np.percentile(train_agg, THRESHOLD_PERCENTILE)
        print(f"Threshold (train {THRESHOLD_PERCENTILE}th percentile): {thresh:.4f}")

        y_pred = (agg_scores >= thresh).astype(int)  # 1 = anomaly/attack
        # Evaluate
        print("\n=== Evaluation on test set ===")
        print(f"Samples: {len(y_test_all)} | Attacks in test: {int(y_test_all.sum())}")
        acc = accuracy_score(y_test_all, y_pred)
        prec = precision_score(y_test_all, y_pred, zero_division=0)
        rec = recall_score(y_test_all, y_pred, zero_division=0)
        f1 = f1_score(y_test_all, y_pred, zero_division=0)
        print(f"Accuracy: {acc:.4f} | Precision: {prec:.4f} | Recall: {rec:.4f} | F1: {f1:.4f}")
        print("\nClassification Report:")
        print(classification_report(y_test_all, y_pred, zero_division=0))

        # confusion matrix
        cm = confusion_matrix(y_test_all, y_pred)
        plt.figure(figsize=(6,5))
        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues')
        plt.xlabel("Predicted (0=normal,1=attack)")
        plt.ylabel("True")
        plt.title("Confusion Matrix - RFF Ensemble")
        plt.show()

        # Save ensemble and scaler etc
        with open(os.path.join(OUTPUT_DIR, "rff_ensemble.pkl"), "wb") as f:
            pickle.dump({
                "ensemble": ensemble,
                "threshold": thresh
            }, f)
        print("Saved ensemble to", os.path.join(OUTPUT_DIR, "rff_ensemble.pkl"))

        # Return values for further use
        return {
            "ensemble": ensemble,
            "threshold": thresh,
            "scores_test": agg_scores,
            "y_test": y_test_all,
            "y_pred": y_pred
        }

    else:
        # Unsupervised case: train on all data as 'normal' and output anomaly scores
        ensemble = train_ensemble(X)
        scores = detector_scores(ensemble, X)
        agg = normalize_and_aggregate(scores)
        # choose threshold empirically
        thresh = np.percentile(agg, THRESHOLD_PERCENTILE)
        print("Selected threshold:", thresh)
        return {"ensemble": ensemble, "threshold": thresh, "scores": agg}

# ----------------------- Main -----------------------
if __name__ == "__main__":
    import pickle, seaborn as sns
    sns.set()
    t0 = time.time()

    X, y, scaler, feature_names = load_and_prepare(DATA_PATH)

    print("Feature matrix shape:", X.shape)
    if y is not None:
        print("Running semi-supervised evaluation (labels found).")
        result = fit_and_eval(X, y.values)
    else:
        print("No labels found — training unsupervised detectors on entire data.")
        result = fit_and_eval(X, None)

    print("Total time:", time.time() - t0, "seconds")
