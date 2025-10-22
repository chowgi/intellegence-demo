"""
Session management schemas for the intelligence demo platform.
"""

from typing import Optional, List
from datetime import datetime
from pydantic import BaseModel, Field
from bson import ObjectId


class PyObjectId(ObjectId):
    """Custom ObjectId type for Pydantic V2 compatibility."""
    
    @classmethod
    def __get_pydantic_json_schema__(cls, field_schema):
        field_schema.update(type="string")
        return field_schema
    
    @classmethod
    def validate(cls, v):
        if isinstance(v, ObjectId):
            return str(v)
        if isinstance(v, str):
            return v
        raise ValueError("Invalid ObjectId")


class SessionCreate(BaseModel):
    """Schema for creating a new session."""
    title: str = Field(..., description="Session title")
    user_id: str = Field(default="demo_user", description="User identifier")


class SessionUpdate(BaseModel):
    """Schema for updating an existing session."""
    title: Optional[str] = Field(None, description="Updated session title")
    last_activity: Optional[datetime] = Field(None, description="Last activity timestamp")
    message_count: Optional[int] = Field(None, description="Number of messages in session")


class SessionResponse(BaseModel):
    """Schema for session response data."""
    id: str = Field(..., description="Session ID")
    title: str = Field(..., description="Session title")
    user_id: str = Field(..., description="User identifier")
    thread_id: str = Field(..., description="LangGraph thread ID")
    created_at: datetime = Field(..., description="Creation timestamp")
    last_activity: datetime = Field(..., description="Last activity timestamp")
    message_count: int = Field(default=0, description="Number of messages in session")
    is_active: bool = Field(default=False, description="Whether session is currently active")

    class Config:
        populate_by_name = True
        json_schema_extra = {
            "example": {
                "id": "64f8a1b2c3d4e5f678901234",
                "title": "Investigation Session - 2024-01-15",
                "user_id": "demo_user",
                "thread_id": "session_64f8a1b2c3d4e5f678901234",
                "created_at": "2024-01-15T10:30:00Z",
                "last_activity": "2024-01-15T11:45:00Z",
                "message_count": 5,
                "is_active": True
            }
        }


class SessionListResponse(BaseModel):
    """Schema for session list response."""
    sessions: List[SessionResponse] = Field(..., description="List of sessions")
    total: int = Field(..., description="Total number of sessions")


class SessionHistoryResponse(BaseModel):
    """Schema for session history response."""
    session_id: str = Field(..., description="Session ID")
    messages: List[dict] = Field(..., description="List of conversation messages")
    total_messages: int = Field(..., description="Total number of messages")
