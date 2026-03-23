# attack_detection_stacking.py
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier, StackingClassifier
from sklearn.linear_model import LogisticRegression
from xgboost import XGBClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
import seaborn as sns
import matplotlib.pyplot as plt

# === STEP 1: LOAD DATA ===
data = pd.read_csv("UNSW_NB15_testing-set.csv")
print("✅ Dataset loaded successfully")
print("Shape:", data.shape)

# === STEP 2: ENCODE CATEGORICAL COLUMNS ===
categorical_cols = data.select_dtypes(include=['object']).columns
encoder = LabelEncoder()
for col in categorical_cols:
    data[col] = encoder.fit_transform(data[col].astype(str))

# === STEP 3: SPLIT FEATURES AND LABEL ===
if "attack_cat" in data.columns:
    y = data["attack_cat"]
    X = data.drop(columns=["attack_cat", "label"], errors='ignore')
else:
    y = data["label"]
    X = data.drop(columns=["label"], errors='ignore')

# === STEP 4: TRAIN-TEST SPLIT ===
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.25, random_state=42, stratify=y
)

# === STEP 5: STANDARDIZE ===
scaler = StandardScaler()
X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)

# === STEP 6: DEFINE BASE LEARNERS ===
rf = RandomForestClassifier(n_estimators=200, max_depth=15, random_state=42)
xgb = XGBClassifier(
    n_estimators=200,
    learning_rate=0.1,
    max_depth=10,
    subsample=0.8,
    colsample_bytree=0.8,
    eval_metric='mlogloss',
    use_label_encoder=False,
)
gb = GradientBoostingClassifier(n_estimators=150, learning_rate=0.1, max_depth=5)

# === STEP 7: STACKING MODEL ===
estimators = [
    ('rf', rf),
    ('xgb', xgb),
    ('gb', gb)
]

stack_model = StackingClassifier(
    estimators=estimators,
    final_estimator=LogisticRegression(max_iter=500),
    n_jobs=-1
)

# === STEP 8: TRAIN STACKED MODEL ===
print("\n🚀 Training Stacking Ensemble Model...")
stack_model.fit(X_train, y_train)

# === STEP 9: PREDICTION & EVALUATION ===
y_pred = stack_model.predict(X_test)

accuracy = accuracy_score(y_test, y_pred)
print("\n🎯 Model Performance:")
print(f"Accuracy: {accuracy:.4f}")
print("\nClassification Report:")
print(classification_report(y_test, y_pred))

# === STEP 10: CONFUSION MATRIX ===
cm = confusion_matrix(y_test, y_pred)
plt.figure(figsize=(10, 6))
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues')
plt.title("Confusion Matrix - Stacking Ensemble Model")
plt.xlabel("Predicted")
plt.ylabel("True")
plt.show()
