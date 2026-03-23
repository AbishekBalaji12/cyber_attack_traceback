# attack_detection_rf.py
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.preprocessing import LabelEncoder
import seaborn as sns
import matplotlib.pyplot as plt

# === STEP 1: LOAD DATA ===
# Replace with your dataset path or MongoDB export
data = pd.read_csv("UNSW_NB15_testing-set.csv")   # or "attacks.csv"
print("✅ Dataset loaded successfully")
print("Shape:", data.shape)

# === STEP 2: PREPROCESS DATA ===
# Identify categorical columns and encode them
categorical_cols = data.select_dtypes(include=['object']).columns
encoder = LabelEncoder()
for col in categorical_cols:
    data[col] = encoder.fit_transform(data[col].astype(str))

# Define features and labels
X = data.drop(columns=["attack_cat", "label"])   # Features
y = data["attack_cat"]                           # Target (attack category)

# === STEP 3: TRAIN-TEST SPLIT ===
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

# === STEP 4: TRAIN MODEL (Random Forest) ===
model = RandomForestClassifier(
    n_estimators=200,
    max_depth=15,
    random_state=42,
    n_jobs=-1
)
model.fit(X_train, y_train)

# === STEP 5: PREDICT & EVALUATE ===
y_pred = model.predict(X_test)
accuracy = accuracy_score(y_test, y_pred)

print("\n🎯 Model Performance Metrics:")
print("Accuracy:", round(accuracy * 100, 2), "%")
print("\nClassification Report:\n", classification_report(y_test, y_pred))

# Confusion Matrix
cm = confusion_matrix(y_test, y_pred)
plt.figure(figsize=(10, 6))
sns.heatmap(cm, annot=True, fmt='d', cmap="coolwarm")
plt.title("Confusion Matrix - Random Forest Attack Detection")
plt.xlabel("Predicted")
plt.ylabel("True")
plt.show()

# === (Optional) STORE RESULTS TO MONGODB ===
from pymongo import MongoClient
client = MongoClient("mongodb://localhost:27017/", serverSelectionTimeoutMS=5000)
db = client["cyber_ai"]
collection = db["model_results"]

result_doc = {
    "model": "RandomForestClassifier",
    "accuracy": float(accuracy),
    "n_estimators": 200,
    "max_depth": 15,
}
collection.insert_one(result_doc)
print("📦 Results stored in MongoDB successfully!")
