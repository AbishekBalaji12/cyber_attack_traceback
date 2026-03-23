# log_monitor.py
import subprocess
from pymongo import MongoClient
from datetime import datetime
import time
import shlex
import signal
import sys

keywords = ["sudo", "authentication", "failed", "invalid", "login"]

client = MongoClient("mongodb://localhost:27017/")
db = client["cybersecurity"]
collection = db["system_logs"]

def run_log_stream():
    # predicate to filter some loglines early - this is macOS `log stream`
    predicate = 'eventMessage CONTAINS "login" OR eventMessage CONTAINS "sudo"'
    cmd = ["log", "stream", "--predicate", predicate, "--style", "syslog"]
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    print("Started macOS log stream (PID {})".format(proc.pid))

    try:
        while True:
            line = proc.stdout.readline()
            if not line:
                # read stderr occasionally
                err = proc.stderr.readline()
                if err:
                    print("log stream stderr:", err.strip())
                time.sleep(0.1)
                continue
            lowered = line.lower()
            for key in keywords:
                if key in lowered:
                    doc = {
                        "timestamp": datetime.utcnow().isoformat(),
                        "alert": f"Suspicious log: {key}",
                        "log_line": line.strip()
                    }
                    collection.insert_one(doc)
                    print(f"[ALERT] {key.upper()} => saved to MongoDB.")
            # micro-sleep to avoid busy loop
            time.sleep(0.05)
    except KeyboardInterrupt:
        print("Stopping log monitor by user...")
        proc.terminate()
        proc.wait(timeout=5)
    except Exception as e:
        print("Exception in log monitor:", e)
        proc.terminate()
        proc.wait(timeout=5)

if __name__ == "__main__":
    run_log_stream()
