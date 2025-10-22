"""
Database service for MongoDB connection and management.
"""

import os
from typing import Optional
from motor.motor_asyncio import AsyncIOMotorClient, AsyncIOMotorDatabase
from dotenv import load_dotenv

# Load environment variables
load_dotenv()

class DatabaseService:
    """Database service for MongoDB operations."""
    
    def __init__(self):
        self.mongodb_uri = os.getenv("MONGODB_URI")
        if not self.mongodb_uri:
            raise ValueError("MONGODB_URI environment variable is required")
        
        self.database_name = "intelligence_demo"
        self._client: Optional[AsyncIOMotorClient] = None
        self._database: Optional[AsyncIOMotorDatabase] = None
    
    async def connect(self):
        """Connect to MongoDB."""
        try:
            self._client = AsyncIOMotorClient(self.mongodb_uri)
            self._database = self._client[self.database_name]
            
            # Test the connection
            await self._client.admin.command('ping')
            print(f"✅ Connected to MongoDB database: {self.database_name}")
            
        except Exception as e:
            print(f"❌ Failed to connect to MongoDB: {e}")
            raise
    
    async def disconnect(self):
        """Disconnect from MongoDB."""
        if self._client:
            self._client.close()
            print("✅ Disconnected from MongoDB")
    
    @property
    def database(self) -> AsyncIOMotorDatabase:
        """Get the database instance."""
        if self._database is None:
            raise RuntimeError("Database not connected. Call connect() first.")
        return self._database
    
    @property
    def client(self) -> AsyncIOMotorClient:
        """Get the client instance."""
        if self._client is None:
            raise RuntimeError("Database not connected. Call connect() first.")
        return self._client
    

# Global database service instance
_db_service: Optional[DatabaseService] = None

async def get_database() -> AsyncIOMotorDatabase:
    """Dependency to get the database instance."""
    global _db_service
    
    if _db_service is None:
        _db_service = DatabaseService()
        await _db_service.connect()
    
    return _db_service.database

async def get_db_service() -> DatabaseService:
    """Dependency to get the database service instance."""
    global _db_service
    
    if _db_service is None:
        _db_service = DatabaseService()
        await _db_service.connect()
    
    return _db_service

def get_sync_database():
    """Get synchronous database instance for LangGraph MongoDB Saver."""
    global _db_service
    
    if _db_service is None:
        _db_service = DatabaseService()
        # Note: We don't await connect() here since this is sync
    
    return _db_service.get_sync_database()
