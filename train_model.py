# train_model_xgb.py
import os
import pandas as pd
import numpy as np
from sklearn.preprocessing import OrdinalEncoder, LabelEncoder
from sklearn.metrics import classification_report, accuracy_score
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from xgboost import XGBClassifier
from joblib import dump
from datetime import datetime
from pymongo import MongoClient

# Paths
TRAIN_PATH = "UNSW_NB15_training-set.csv"
TEST_PATH = "UNSW_NB15_testing-set.csv"
OUTPUT_DIR = "ids_output"
os.makedirs(OUTPUT_DIR, exist_ok=True)

# MongoDB setup (optional logging)
mongo_client = MongoClient("mongodb://localhost:27017/")
db = mongo_client["cybersecurity"]
model_logs = db["model_logs"]

# -------------------------------------------------------------------
#  Load data
# -------------------------------------------------------------------
def load_csv(path):
    print(f"Loading: {path}")
    df = pd.read_csv(path)
    print("Shape:", df.shape)
    return df

train = load_csv(TRAIN_PATH)
test = load_csv(TEST_PATH)

# -------------------------------------------------------------------
#  Identify label column
# -------------------------------------------------------------------
label_candidates = [c for c in train.columns if c.lower().strip() in ("label", "attack_cat")]
label_col = label_candidates[0] if label_candidates else train.columns[-1]
print("Using label column:", label_col)

# -------------------------------------------------------------------
#  Split categorical & numeric columns
# -------------------------------------------------------------------
num_cols = train.select_dtypes(include=[np.number]).columns.tolist()
cat_cols = [c for c in train.columns if c not in num_cols and c != label_col]

# -------------------------------------------------------------------
#  Encode target labels
# -------------------------------------------------------------------
label_encoder = LabelEncoder()
label_encoder.fit(pd.concat([train[label_col], test[label_col]], axis=0).astype(str))
y_train = label_encoder.transform(train[label_col].astype(str))
y_test = label_encoder.transform(test[label_col].astype(str))
print("Classes:", list(label_encoder.classes_))

# -------------------------------------------------------------------
#  Handle categorical encoding (OrdinalEncoder)
# -------------------------------------------------------------------
enc = OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1)

# Drop identifiers
drop = [c for c in train.columns if c.lower() in ("id", "flow_id", "srcip", "dstip", "sport", "dport")]
drop += [c for c in train.columns if train[c].nunique() == 1]
drop = list(set(drop))
features = [c for c in train.columns if c != label_col and c not in drop]

# Limit features if too many
max_features = 60
if len(features) > max_features:
    features = features[:max_features]

X_train = train[features].copy()
X_test = test[features].copy()

# Fill numeric columns with mean
for col in X_train.columns:
    if col in num_cols:
        mean_val = X_train[col].mean()
        X_train[col] = X_train[col].fillna(mean_val)
        X_test[col] = X_test[col].fillna(mean_val)

# Fill categoricals with "NA"
for col in cat_cols:
    X_train[col] = X_train[col].fillna("NA").astype(str)
    X_test[col] = X_test[col].fillna("NA").astype(str)

# -------------------------------------------------------------------
#  Define preprocessing & model pipeline
# -------------------------------------------------------------------
preprocessor = ColumnTransformer(
    transformers=[
        ("categorical", enc, cat_cols),
        ("numerical", "passthrough", [c for c in features if c in num_cols])
    ],
    remainder="drop"
)

model_pipeline = Pipeline(steps=[
    ("preprocessor", preprocessor),
    ("model", XGBClassifier(
        n_estimators=150,
        max_depth=8,
        learning_rate=0.1,
        subsample=0.8,
        colsample_bytree=0.8,
        random_state=42,
        eval_metric="mlogloss",
        use_label_encoder=False
    ))
])

# -------------------------------------------------------------------
# Train model
# -------------------------------------------------------------------
print("\nTraining XGBoost model...")
model_pipeline.fit(X_train, y_train)

# -------------------------------------------------------------------
#  Evaluate
# -------------------------------------------------------------------
y_pred = model_pipeline.predict(X_test)
acc = accuracy_score(y_test, y_pred)
print(f"\n✅ Model accuracy: {acc:.4f}")
print("\nClassification Report:")
print(classification_report(y_test, y_pred, target_names=label_encoder.classes_, zero_division=0))

# -------------------------------------------------------------------
# Save model artifacts
# -------------------------------------------------------------------
dump(model_pipeline, os.path.join(OUTPUT_DIR, "xgb_model.joblib"))
dump(label_encoder, os.path.join(OUTPUT_DIR, "label_encoder.joblib"))

print(f"\nModel and encoders saved in: {OUTPUT_DIR}")

# -------------------------------------------------------------------
# Log training info to MongoDB
# -------------------------------------------------------------------
model_logs.insert_one({
    "model_name": "XGBoost IDS",
    "timestamp": datetime.now().isoformat(),
    "accuracy": float(acc),
    "features_used": features,
    "classes": list(label_encoder.classes_)
})

print("Training details logged to MongoDB collection: 'model_logs'")
