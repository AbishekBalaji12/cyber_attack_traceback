import subprocess
from pymongo import MongoClient
from datetime import datetime
import time

# 1. Connect to MongoDB
client = MongoClient("mongodb://localhost:27017/")
db = client["cybersecurity"]
collection = db["system_logs"]

# 2. Suspicious keywords to monitor in system logs
keywords = ["sudo", "authentication", "failed", "invalid", "login"]

# 3. Function to parse system logs using 'log stream'
def monitor_logs():
    # Run macOS live log stream
    process = subprocess.Popen(
        ["log", "stream", "--predicate", 'eventMessage contains "login"', "--style", "syslog"],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True
    )

    print("Monitoring logs in real-time...")

    while True:
        line = process.stdout.readline()
        if not line:
            break
        for key in keywords:
            if key.lower() in line.lower():
                # Create alert document
                alert_doc = {
                    "timestamp": datetime.now().isoformat(),
                    "alert": f"Suspicious log detected: {key}",
                    "log_line": line.strip()
                }
                # Store in MongoDB
                collection.insert_one(alert_doc)
                print(f"[ALERT] {key.upper()} activity logged and stored in MongoDB.")
        time.sleep(0.2)

try:
    monitor_logs()
except KeyboardInterrupt:
    print("\nStopped monitoring.")
