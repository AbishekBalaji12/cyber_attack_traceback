import time
from pymongo import MongoClient
from pprint import pprint
import os

def clear_console():
    # Works for macOS / Linux
    os.system("clear")

def live_mongo_monitor(refresh_interval=5):
    try:
        client = MongoClient("mongodb://localhost:27017/")
        db = client["cybersecurity"]

        possible_collections = ["system_logs", "detections"]
        last_count = {col: 0 for col in possible_collections}

        print("🚀 Starting live MongoDB monitor...")
        print("Press Ctrl+C to stop.\n")

        while True:
            clear_console()
            print("📡 Real-Time Cyber Attack Detection Monitor")
            print("=============================================")
            for col in possible_collections:
                if col in db.list_collection_names():
                    collection = db[col]
                    count = collection.count_documents({})
                    print(f"\n📁 Collection: {col} | Total Records: {count}")

                    if count > last_count[col]:
                        new_docs = count - last_count[col]
                        print(f"🆕 {new_docs} new detection(s) since last check!")
                        last_count[col] = count

                    latest_entries = list(collection.find().sort("_id", -1).limit(5))
                    for doc in latest_entries:
                        pprint({
                            "timestamp": doc.get("timestamp"),
                            "alert": doc.get("alert") or doc.get("attack_type"),
                            "log_line": doc.get("log_line", "N/A")
                        })
                else:
                    print(f"⚠️ Collection '{col}' not found.")
            print("\n🔄 Refreshing in", refresh_interval, "seconds...")
            time.sleep(refresh_interval)

    except KeyboardInterrupt:
        print("\n🛑 Monitoring stopped by user.")
    except Exception as e:
        print("❌ Error connecting to MongoDB:", e)

if __name__ == "__main__":
    live_mongo_monitor(refresh_interval=5)
