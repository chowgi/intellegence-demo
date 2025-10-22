"""
Session management service for the intelligence demo platform.
"""

from typing import List, Optional
from datetime import datetime
from bson import ObjectId
from motor.motor_asyncio import AsyncIOMotorDatabase

from app.schemas.sessions import SessionCreate, SessionUpdate, SessionResponse


class SessionService:
    """Service for managing chat sessions."""
    
    def __init__(self, database: AsyncIOMotorDatabase):
        self.database = database
        self.collection = database.agent_sessions
    
    def _create_session_response(self, session_doc: dict) -> SessionResponse:
        """Helper method to create SessionResponse from document."""
        return SessionResponse(
            id=str(session_doc["_id"]),
            title=session_doc["title"],
            user_id=session_doc["user_id"],
            thread_id=session_doc["thread_id"],
            created_at=session_doc["created_at"],
            last_activity=session_doc["last_activity"],
            message_count=session_doc["message_count"],
            is_active=session_doc["is_active"]
        )
    
    async def create_session(self, session_data: SessionCreate) -> SessionResponse:
        """Create a new chat session."""
        session_id = ObjectId()
        thread_id = f"session_{session_id}"
        now = datetime.utcnow()
        
        session_doc = {
            "_id": session_id,
            "title": session_data.title,
            "user_id": session_data.user_id,
            "thread_id": thread_id,
            "created_at": now,
            "last_activity": now,
            "message_count": 0,
            "is_active": False
        }
        
        await self.collection.insert_one(session_doc)
        
        return self._create_session_response(session_doc)
    
    async def get_session(self, session_id: str) -> Optional[SessionResponse]:
        """Get a session by ID."""
        try:
            session_doc = await self.collection.find_one({"_id": ObjectId(session_id)})
            if not session_doc:
                return None
            
            return self._create_session_response(session_doc)
        except Exception:
            return None
    
    
    async def list_sessions(self, user_id: str = "demo_user", limit: int = 50) -> List[SessionResponse]:
        """List all sessions for a user, ordered by last activity."""
        cursor = self.collection.find(
            {"user_id": user_id}
        ).sort("last_activity", -1).limit(limit)
        
        sessions = []
        async for session_doc in cursor:
            sessions.append(self._create_session_response(session_doc))
        
        return sessions
    
    async def update_session(self, session_id: str, update_data: SessionUpdate) -> Optional[SessionResponse]:
        """Update an existing session."""
        update_fields = {}
        
        if update_data.title is not None:
            update_fields["title"] = update_data.title
        if update_data.last_activity is not None:
            update_fields["last_activity"] = update_data.last_activity
        if update_data.message_count is not None:
            update_fields["message_count"] = update_data.message_count
        
        if not update_fields:
            # Return existing session if no updates
            return await self.get_session(session_id)
        
        result = await self.collection.update_one(
            {"_id": ObjectId(session_id)},
            {"$set": update_fields}
        )
        
        if result.modified_count == 0:
            return None
        
        return await self.get_session(session_id)
    
    async def set_active_session(self, session_id: str) -> bool:
        """Set a session as active and deactivate all others."""
        try:
            # Deactivate all sessions for this user
            user_id = "demo_user"  # For demo purposes
            await self.collection.update_many(
                {"user_id": user_id},
                {"$set": {"is_active": False}}
            )
            
            # Activate the specified session
            result = await self.collection.update_one(
                {"_id": ObjectId(session_id)},
                {"$set": {"is_active": True, "last_activity": datetime.utcnow()}}
            )
            
            return result.modified_count > 0
        except Exception:
            return False
    
    async def delete_session(self, session_id: str) -> bool:
        """Delete a session and all associated MongoDB Saver checkpoint data."""
        try:
            # Get the session to find the thread_id
            session = await self.collection.find_one({"_id": ObjectId(session_id)})
            if not session:
                return False
            
            thread_id = session.get("thread_id")
            
            # Delete the session
            result = await self.collection.delete_one({"_id": ObjectId(session_id)})
            if result.deleted_count == 0:
                return False
            
            # Clean up MongoDB Saver checkpoint data if thread_id exists
            if thread_id:
                try:
                    # Get database connection
                    from app.services.database import DatabaseService
                    db_service = DatabaseService()
                    db = db_service.get_database()
                    
                    # Delete checkpoints for this thread
                    checkpoints_collection = db["checkpoints"]
                    checkpoint_writes_collection = db["checkpoint_writes"]
                    
                    # Delete from checkpoints collection (thread_id is stored in the document)
                    checkpoints_result = checkpoints_collection.delete_many({"thread_id": thread_id})
                    
                    # Delete from checkpoint_writes collection (thread_id is stored in the document)
                    checkpoint_writes_result = checkpoint_writes_collection.delete_many({"thread_id": thread_id})
                    
                    print(f"✅ Cleaned up MongoDB Saver data for session {session_id}:")
                    print(f"   - Deleted {checkpoints_result.deleted_count} checkpoints")
                    print(f"   - Deleted {checkpoint_writes_result.deleted_count} checkpoint writes")
                    
                except Exception as e:
                    print(f"⚠️ Warning: Could not clean up MongoDB Saver data for session {session_id}: {e}")
                    # Don't fail the session deletion if checkpoint cleanup fails
            
            return True
        except Exception as e:
            print(f"❌ Error deleting session {session_id}: {e}")
            return False
    
