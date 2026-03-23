# producer.py
import pandas as pd
import json
import time
from kafka import KafkaProducer
import math
import os

KAFKA_TOPIC = "network_traffic"
KAFKA_BOOTSTRAP = "localhost:9092"
CSV_PATH = "UNSW_NB15_testing-set.csv"

def safe_python_value(x):
    # convert numpy types to python native
    if pd.isna(x):
        return None
    if isinstance(x, (np.integer, )):
        return int(x)
    if isinstance(x, (np.floating, )):
        return float(x)
    if isinstance(x, (np.ndarray, list)):
        return list(x)
    # standard fallback
    return x

import numpy as np

producer = KafkaProducer(
    bootstrap_servers=[KAFKA_BOOTSTRAP],
    value_serializer=lambda v: json.dumps(v).encode('utf-8'),
    linger_ms=5
)

df = pd.read_csv(CSV_PATH)
# sample or send sequentially — change sample() count as needed
to_send = df.sample(200, random_state=42)  # adjust sample size
print("Producer will send", len(to_send), "messages.")

for i, row in to_send.iterrows():
    rec = row.to_dict()
    # convert numpy types to python natives
    rec_safe = {}
    for k, v in rec.items():
        if pd.isna(v):
            rec_safe[k] = None
        elif isinstance(v, (np.integer,)):
            rec_safe[k] = int(v)
        elif isinstance(v, (np.floating,)):
            # avoid NaN
            rec_safe[k] = float(v) if not math.isnan(v) else None
        else:
            rec_safe[k] = v
    producer.send(KAFKA_TOPIC, value=rec_safe)
    print(f"[PRODUCER] sent record {i}")
    time.sleep(0.5)  # spacing messages — adjust depending on desired rate

producer.flush()
producer.close()
print("Producer finished.")
