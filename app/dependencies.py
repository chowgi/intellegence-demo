"""
FastAPI dependencies for the intelligence demo application.
"""

from typing import Optional
from fastapi import HTTPException
from app.services.langgraph_service import LangGraphService

# Global LangGraph service instance
_langgraph_service: Optional[LangGraphService] = None

def set_langgraph_service(service: LangGraphService):
    """Set the global LangGraph service instance."""
    global _langgraph_service
    _langgraph_service = service

def get_langgraph_service() -> LangGraphService:
    """Dependency to get the LangGraph service instance."""
    if _langgraph_service is None:
        raise HTTPException(status_code=503, detail="LangGraph service not initialized")
    return _langgraph_service

