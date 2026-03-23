from pymongo import MongoClient
from pprint import pprint

def show_mongo_data():
    try:
        # Connect to your local MongoDB instance
        client = MongoClient("mongodb://localhost:27017/")
        db = client["cybersecurity"]

        # Try both possible collections
        possible_collections = ["system_logs", "detections"]

        for col in possible_collections:
            if col in db.list_collection_names():
                print(f"\n📁 Found collection: {col}")
                collection = db[col]
                count = collection.count_documents({})
                print(f"📊 Total records: {count}")

                if count > 0:
                    print("\n🧠 Showing last 5 entries:\n")
                    for doc in collection.find().sort("_id", -1).limit(5):
                        pprint(doc)
                else:
                    print("No data found yet in this collection.")
            else:
                print(f"⚠️ Collection '{col}' not found.")
    except Exception as e:
        print("❌ Error connecting to MongoDB:", e)

if __name__ == "__main__":
    show_mongo_data()
