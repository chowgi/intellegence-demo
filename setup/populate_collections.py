#!/usr/bin/env python3
"""
Populate MongoDB collections from exported JSON data files.

This script loads the three critical collections (incidents, personas, locations)
from the data directory and populates the MongoDB database.
"""

import os
import sys
import json
from pathlib import Path
from dotenv import load_dotenv
from pymongo import MongoClient
from bson import ObjectId
from typing import Dict, List, Any

def load_environment():
    """Load environment variables from .env file."""
    load_dotenv()
    
    mongodb_uri = os.getenv("MONGODB_URI")
    if not mongodb_uri:
        print("❌ Error: MONGODB_URI environment variable not found")
        print("   Please ensure you have a .env file with MONGODB_URI set")
        sys.exit(1)
    
    return mongodb_uri

def connect_to_mongodb(uri: str) -> MongoClient:
    """Connect to MongoDB and return client."""
    try:
        client = MongoClient(uri)
        # Test connection
        client.admin.command('ping')
        print("✅ Connected to MongoDB successfully")
        return client
    except Exception as e:
        print(f"❌ Error connecting to MongoDB: {e}")
        sys.exit(1)

def load_json_data(file_path: str) -> List[Dict[str, Any]]:
    """Load JSON data from file."""
    try:
        with open(file_path, 'r', encoding='utf-8') as f:
            data = json.load(f)
        print(f"✅ Loaded {len(data)} documents from {Path(file_path).name}")
        return data
    except Exception as e:
        print(f"❌ Error loading {file_path}: {e}")
        return []

def convert_object_ids(documents: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Convert string ObjectIds back to ObjectId objects."""
    converted = []
    for doc in documents:
        if '_id' in doc and isinstance(doc['_id'], dict) and '$oid' in doc['_id']:
            doc['_id'] = ObjectId(doc['_id']['$oid'])
        converted.append(doc)
    return converted

def populate_collection(db, collection_name: str, data: List[Dict[str, Any]], clear_existing: bool = True):
    """Populate a MongoDB collection with data."""
    collection = db[collection_name]
    
    try:
        # Clear existing data if requested
        if clear_existing:
            existing_count = collection.count_documents({})
            if existing_count > 0:
                print(f"🗑️  Clearing existing {collection_name} collection ({existing_count} documents)")
                collection.delete_many({})
        
        # Convert ObjectIds
        converted_data = convert_object_ids(data)
        
        # Insert documents
        if converted_data:
            result = collection.insert_many(converted_data)
            print(f"✅ Inserted {len(result.inserted_ids)} documents into {collection_name}")
        else:
            print(f"⚠️  No data to insert into {collection_name}")
            
    except Exception as e:
        print(f"❌ Error populating {collection_name}: {e}")
        raise

def main():
    """Main population function."""
    print("📊 MongoDB Collection Population Script")
    print("=" * 50)
    
    # Load environment and connect
    mongodb_uri = load_environment()
    client = connect_to_mongodb(mongodb_uri)
    
    try:
        # Get database
        db = client["intelligence_demo"]
        print(f"📊 Using database: intelligence_demo")
        
        # Define data files and collections
        data_files = {
            "personas": "data/intelligence_demo.personas.json",
            "incidents": "data/intelligence_demo.incidents.json", 
            "locations": "data/intelligence_demo.locations.json"
        }
        
        # Check if data files exist
        missing_files = []
        for collection, file_path in data_files.items():
            if not os.path.exists(file_path):
                missing_files.append(file_path)
        
        if missing_files:
            print("❌ Missing data files:")
            for file_path in missing_files:
                print(f"   - {file_path}")
            print("\nPlease ensure the data files are in the correct location.")
            sys.exit(1)
        
        # Ask for confirmation
        print("\n📋 Collections to be populated:")
        print("=" * 40)
        for collection, file_path in data_files.items():
            file_size = os.path.getsize(file_path) / (1024 * 1024)  # MB
            print(f"  📄 {collection:<12} {file_path} ({file_size:.1f} MB)")
        
        print("\n⚠️  WARNING: This will replace existing data in the collections!")
        print("   This includes:")
        print("   • All persona data")
        print("   • All incident data") 
        print("   • All location data")
        
        while True:
            response = input("\n🤔 Are you sure you want to proceed? (yes/no): ").lower().strip()
            if response in ['yes', 'y']:
                break
            elif response in ['no', 'n']:
                print("\n❌ Population cancelled by user")
                return
            else:
                print("   Please enter 'yes' or 'no'")
        
        # Populate collections
        print("\n🚀 Starting population...")
        
        for collection_name, file_path in data_files.items():
            print(f"\n📥 Processing {collection_name}...")
            
            # Load data
            data = load_json_data(file_path)
            if not data:
                print(f"⚠️  Skipping {collection_name} - no data loaded")
                continue
            
            # Populate collection
            populate_collection(db, collection_name, data, clear_existing=True)
        
        print("\n🎉 Population completed successfully!")
        
        # Verify population
        print("\n🔍 Verifying population...")
        for collection_name in data_files.keys():
            count = db[collection_name].count_documents({})
            print(f"  ✅ {collection_name:<12} {count:>8} documents")
        
    except Exception as e:
        print(f"\n❌ Error during population: {e}")
        sys.exit(1)
    
    finally:
        client.close()
        print("\n✅ MongoDB connection closed")

if __name__ == "__main__":
    main()
