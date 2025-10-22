#!/usr/bin/env python3
"""
MongoDB Cleanup Script for Intelligence Demo

This script cleans up MongoDB collections used by:
- LangGraph MongoDB Saver (checkpoints and checkpoint rights)
- Session management (agent sessions)
- Agent long-term memory (if exists)

Usage:
    python setup/cleanup_mongodb.py
"""

import os
import sys
from dotenv import load_dotenv
from pymongo import MongoClient
from typing import List, Dict, Any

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

def get_collections_info(db) -> List[Dict[str, Any]]:
    """Get information about collections that will be cleaned up."""
    collections_info = []
    
    # Collections to clean up
    collections_to_clean = [
        "checkpoints",           # LangGraph MongoDB Saver checkpoints
        "checkpoint_writes",     # LangGraph MongoDB Saver checkpoint writes
        "agent_sessions",        # Session management
        "agent_longterm_memory", # Agent long-term memory (if exists)
    ]
    
    for collection_name in collections_to_clean:
        collection = db[collection_name]
        count = collection.count_documents({})
        
        # Get collection size info if it exists
        size_info = ""
        if count > 0:
            try:
                stats = db.command("collStats", collection_name)
                size_bytes = stats.get("size", 0)
                size_mb = size_bytes / (1024 * 1024)
                size_info = f" (~{size_mb:.2f} MB)"
            except:
                size_info = ""
        
        collections_info.append({
            "name": collection_name,
            "count": count,
            "size_info": size_info,
            "collection": collection
        })
    
    return collections_info

def display_collections_info(collections_info: List[Dict[str, Any]]):
    """Display information about collections to be cleaned."""
    print("\n📋 Collections to be cleaned up:")
    print("=" * 60)
    
    total_documents = 0
    collections_with_data = []
    
    for info in collections_info:
        count = info["count"]
        total_documents += count
        
        if count > 0:
            collections_with_data.append(info)
            print(f"  📄 {info['name']:<25} {count:>8} documents{info['size_info']}")
        else:
            print(f"  📄 {info['name']:<25} {count:>8} documents (empty)")
    
    print("=" * 60)
    print(f"  📊 Total documents to delete: {total_documents:,}")
    
    if total_documents == 0:
        print("\n✅ No data to clean up - all collections are already empty!")
        return False
    
    return True

def confirm_cleanup():
    """Ask user to confirm the cleanup operation."""
    print("\n⚠️  WARNING: This will permanently delete all data in the above collections!")
    print("   This includes:")
    print("   • All LangGraph conversation checkpoints")
    print("   • All session management data")
    print("   • All agent long-term memory data")
    print("   • All conversation history")
    
    while True:
        response = input("\n🤔 Are you sure you want to proceed? (yes/no): ").lower().strip()
        if response in ['yes', 'y']:
            return True
        elif response in ['no', 'n']:
            return False
        else:
            print("   Please enter 'yes' or 'no'")

def cleanup_collections(collections_info: List[Dict[str, Any]]):
    """Perform the cleanup operation."""
    print("\n🧹 Starting cleanup...")
    
    total_deleted = 0
    
    for info in collections_info:
        collection = info["collection"]
        count = info["count"]
        
        if count > 0:
            try:
                result = collection.delete_many({})
                deleted_count = result.deleted_count
                total_deleted += deleted_count
                print(f"  ✅ {info['name']:<25} deleted {deleted_count:,} documents")
            except Exception as e:
                print(f"  ❌ {info['name']:<25} error: {e}")
        else:
            print(f"  ✅ {info['name']:<25} already empty")
    
    print(f"\n🎉 Cleanup completed! Total documents deleted: {total_deleted:,}")

def verify_cleanup(db):
    """Verify that all collections are now empty."""
    print("\n🔍 Verifying cleanup...")
    
    collections_to_check = ["checkpoints", "checkpoint_writes", "agent_sessions", "agent_longterm_memory"]
    all_empty = True
    
    for collection_name in collections_to_check:
        count = db[collection_name].count_documents({})
        if count > 0:
            print(f"  ❌ {collection_name} still has {count} documents")
            all_empty = False
        else:
            print(f"  ✅ {collection_name} is empty")
    
    if all_empty:
        print("\n🎉 All collections successfully cleaned!")
    else:
        print("\n⚠️  Some collections still contain data")

def main():
    """Main cleanup function."""
    print("🧹 MongoDB Cleanup Script for Intelligence Demo")
    print("=" * 50)
    
    # Load environment and connect
    mongodb_uri = load_environment()
    client = connect_to_mongodb(mongodb_uri)
    
    try:
        # Get database
        db = client["intelligence_demo"]
        print(f"📊 Using database: intelligence_demo")
        
        # Get collection information
        collections_info = get_collections_info(db)
        
        # Display information and ask for confirmation
        if not display_collections_info(collections_info):
            return
        
        if not confirm_cleanup():
            print("\n❌ Cleanup cancelled by user")
            return
        
        # Perform cleanup
        cleanup_collections(collections_info)
        
        # Verify cleanup
        verify_cleanup(db)
        
    except Exception as e:
        print(f"\n❌ Error during cleanup: {e}")
        sys.exit(1)
    
    finally:
        client.close()
        print("\n✅ MongoDB connection closed")

if __name__ == "__main__":
    main()
