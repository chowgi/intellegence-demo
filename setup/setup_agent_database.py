#!/usr/bin/env python3
"""
Database setup script for the Multi-Modal Intelligence Demo Platform.
This script initializes MongoDB collections and sets up vector search indexes.
"""

import os
import sys
from dotenv import load_dotenv
from pymongo import MongoClient
from pymongo.errors import ConnectionFailure, OperationFailure
from pymongo.operations import SearchIndexModel
import logging

# Configure logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

def load_environment():
    """Load environment variables from .env file."""
    load_dotenv()
    
    mongodb_uri = os.getenv('MONGODB_URI')
    database_name = os.getenv('MONGODB_DATABASE', 'intelligence_demo')
    
    if not mongodb_uri:
        logger.error("MONGODB_URI not found in environment variables")
        sys.exit(1)
    
    return mongodb_uri, database_name

def connect_to_mongodb(uri):
    """Connect to MongoDB and return client and database."""
    try:
        client = MongoClient(uri)
        # Test connection
        client.admin.command('ping')
        logger.info("Successfully connected to MongoDB")
        return client
    except ConnectionFailure as e:
        logger.error(f"Failed to connect to MongoDB: {e}")
        sys.exit(1)

def create_collections(db):
    """Create all required collections."""
    collections = [
        'incidents',
        'personas', 
        'locations',
        'agent_session_memory'
    ]
    
    created_collections = []
    
    for collection_name in collections:
        try:
            # Check if collection exists
            if collection_name not in db.list_collection_names():
                db.create_collection(collection_name)
                logger.info(f"Created collection: {collection_name}")
                created_collections.append(collection_name)
            else:
                logger.info(f"Collection already exists: {collection_name}")
            
            # Create 2dsphere index for locations collection
            if collection_name == 'locations':
                try:
                    collection = db[collection_name]
                    collection.create_index([("location", "2dsphere")])
                    logger.info(f"Created 2dsphere index for {collection_name}")
                except Exception as e:
                    logger.warning(f"Could not create 2dsphere index for {collection_name}: {str(e)}")
        except OperationFailure as e:
            logger.error(f"Failed to create collection {collection_name}: {e}")
    
    return created_collections

def create_atlas_indexes(db):
    """Create Atlas Search indexes that match the service expectations."""
    
    # Index configurations that match the service expectations
    index_configs = {
        'incidents': {
            'text_index': {
                'name': 'incidents_text_index',
                'definition': {
                    "mappings": {
                        "dynamic": False,
                        "fields": {
                            "title": {"type": "string"},
                            "description": {"type": "string"},
                            "investigation_notes": {"type": "string"},
                            "tags": {"type": "string"}
                        }
                    }
                }
            },
            'vector_index': {
                'name': 'incidents_vector_index',
                'definition': {
                    "fields": [
                        {
                            "numDimensions": 1024,
                            "path": "embedding_vector",
                            "similarity": "cosine",
                            "type": "vector"
                        }
                    ]
                }
            }
        },
        'personas': {
            'text_index': {
                'name': 'personas_text_index',
                'definition': {
                    "mappings": {
                        "dynamic": False,
                        "fields": {
                            "name": {"type": "string"},
                            "biography": {"type": "string"},
                            "role": {"type": "string"},
                            "organization": {"type": "string"}
                        }
                    }
                }
            },
            'vector_index': {
                'name': 'personas_vector_index',
                'definition': {
                    "fields": [
                        {
                            "numDimensions": 1024,
                            "path": "embedding_vector",
                            "similarity": "cosine",
                            "type": "vector"
                        },
                        {
                            "numDimensions": 1024,
                            "path": "facial_embedding_vector",
                            "similarity": "cosine",
                            "type": "vector"
                        }
                    ]
                }
            }
        },
        'locations': {
            'text_index': {
                'name': 'locations_text_index',
                'definition': {
                    "mappings": {
                        "dynamic": False,
                        "fields": {
                            "name": {"type": "string"},
                            "description": {"type": "string"},
                            "address": {"type": "string"}
                        }
                    }
                }
            },
            'vector_index': {
                'name': 'locations_vector_index',
                'definition': {
                    "fields": [
                        {
                            "numDimensions": 1024,
                            "path": "embedding_vector",
                            "similarity": "cosine",
                            "type": "vector"
                        }
                    ]
                }
            }
        }
    }
    
    for collection_name, configs in index_configs.items():
        collection = db[collection_name]
        
        # Create text search index
        try:
            existing_indexes = collection.list_search_indexes()
            text_index_exists = any(index['name'] == configs['text_index']['name'] for index in existing_indexes)

            if not text_index_exists:
                text_search_model = SearchIndexModel(
                    definition=configs['text_index']['definition'],
                    name=configs['text_index']['name']
                )
                collection.create_search_index(text_search_model)
                logger.info(f"Created text search index: {configs['text_index']['name']}")
            else:
                logger.info(f"Text search index already exists: {configs['text_index']['name']}")
        except Exception as e:
            logger.error(f"Error creating text search index for {collection_name}: {str(e)}")

        # Create vector search index
        try:
            existing_indexes = collection.list_search_indexes()
            vector_index_exists = any(index['name'] == configs['vector_index']['name'] for index in existing_indexes)

            if not vector_index_exists:
                vector_search_model = SearchIndexModel(
                    definition=configs['vector_index']['definition'],
                    name=configs['vector_index']['name'],
                    type="vectorSearch"
                )
                collection.create_search_index(vector_search_model)
                logger.info(f"Created vector search index: {configs['vector_index']['name']}")
            else:
                logger.info(f"Vector search index already exists: {configs['vector_index']['name']}")
        except Exception as e:
            logger.error(f"Error creating vector search index for {collection_name}: {str(e)}")

def create_text_indexes(db):
    """Create MongoDB text indexes for full-text search."""
    text_index_configs = {
        'incidents': [
            {'title': 'text', 'description': 'text', 'investigation_notes': 'text', 'tags': 'text'},
            {'severity': 1, 'status': 1, 'classification': 1, 'threat_level': 1}
        ],
        'personas': [
            {'name': 'text', 'biography': 'text', 'role': 'text', 'organization': 'text'},
            {'name': 1, 'role': 1}
        ],
        'locations': [
            {'name': 'text', 'description': 'text', 'address': 'text'},
            {'coordinates': '2dsphere'}
        ]
    }
    
    for collection_name, indexes in text_index_configs.items():
        try:
            collection = db[collection_name]
            for index in indexes:
                collection.create_index(list(index.items()) if isinstance(index, dict) else index)
                logger.info(f"Created index on {collection_name}: {index}")
        except OperationFailure as e:
            logger.warning(f"Failed to create index on {collection_name}: {e}")

def main():
    """Main setup function."""
    logger.info("Starting database setup for Multi-Modal Intelligence Demo Platform")
    
    # Load environment
    mongodb_uri, database_name = load_environment()
    
    # Connect to MongoDB
    client = connect_to_mongodb(mongodb_uri)
    db = client[database_name]
    
    # Create collections
    created_collections = create_collections(db)
    
    # Set up indexes
    create_atlas_indexes(db)
    create_text_indexes(db)
    
    # Summary
    logger.info(f"Database setup completed for database: {database_name}")
    logger.info(f"Created {len(created_collections)} new collections")
    
    # Close connection
    client.close()
    logger.info("Database connection closed")

if __name__ == "__main__":
    main()



