# consumer.py
import pickle
import pandas as pd
import json
import os
import time
from kafka import KafkaConsumer
from pymongo import MongoClient
import numpy as np

KAFKA_TOPIC = "network_traffic"
KAFKA_BOOTSTRAP = "localhost:9092"
IDS_DIR = "ids_output"

# load artifacts
model = pickle.load(open(os.path.join(IDS_DIR, "rf_model.pkl"), "rb"))
feature_cols = pickle.load(open(os.path.join(IDS_DIR, "feature_cols.pkl"), "rb"))
label_enc = pickle.load(open(os.path.join(IDS_DIR, "label_encoder.pkl"), "rb"))
cat_encoders = pickle.load(open(os.path.join(IDS_DIR, "categorical_encoders.pkl"), "rb"))

# build mapping dicts for safe transform (handles unseen categories)
cat_maps = {}
for c, le in cat_encoders.items():
    cat_maps[c] = {cls: idx for idx, cls in enumerate(le.classes_)}

# MongoDB connection (adjust if using remote)
client = MongoClient("mongodb://localhost:27017/")
db = client["cybersecurity"]
detections = db["detections"]

consumer = KafkaConsumer(
    KAFKA_TOPIC,
    bootstrap_servers=[KAFKA_BOOTSTRAP],
    value_deserializer=lambda x: json.loads(x.decode('utf-8')),
    auto_offset_reset='earliest',
    enable_auto_commit=True,
    consumer_timeout_ms=1000
)

print("Consumer started. Listening for messages...")

try:
    for msg in consumer:
        rec = msg.value
        df = pd.DataFrame([rec])

        # apply categorical mapping safely
        for c, mapping in cat_maps.items():
            if c in df.columns:
                df[c] = df[c].fillna("NA").astype(str).map(mapping).fillna(-1).astype(int)
        # ensure numeric columns exist, missing ones filled with 0
        df = df.reindex(columns=feature_cols, fill_value=0)

        # convert types to numeric where applicable
        df = df.apply(pd.to_numeric, errors='ignore').fillna(0)

        pred = model.predict(df[feature_cols])
        label = label_enc.inverse_transform(pred)[0]

        ts = pd.Timestamp.now().isoformat()
        print(f"[{ts}] Detected: {label}")

        # store detection + original record
        detections.insert_one({
            "timestamp": ts,
            "prediction": str(label),
            "record": rec
        })
except KeyboardInterrupt:
    print("Consumer stopping by user.")
finally:
    consumer.close()
    client.close()
    print("Consumer shut down.")
