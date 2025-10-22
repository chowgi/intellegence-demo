"""
Session management API endpoints.
"""

from typing import List
from fastapi import APIRouter, HTTPException, Depends
from fastapi.responses import HTMLResponse

from app.services.database import DatabaseService, get_db_service
from app.services.session_service import SessionService
from app.schemas.sessions import (
    SessionCreate, 
    SessionUpdate, 
    SessionResponse,
    SessionHistoryResponse
)

router = APIRouter(prefix="/sessions", tags=["sessions"])


async def get_session_service(db_service: DatabaseService = Depends(get_db_service)) -> SessionService:
    """Dependency to get session service."""
    return SessionService(db_service.database)


@router.post("/", response_model=SessionResponse)
async def create_session(
    session_data: SessionCreate,
    session_service: SessionService = Depends(get_session_service)
):
    """Create a new chat session."""
    try:
        session = await session_service.create_session(session_data)
        print(f"✅ Created new session: {session.id} - {session.title}")
        return session
    except Exception as e:
        print(f"❌ Error creating session: {e}")
        raise HTTPException(status_code=500, detail="Failed to create session")


@router.get("/", response_model=List[SessionResponse])
async def list_sessions(
    user_id: str = "demo_user",
    limit: int = 50,
    session_service: SessionService = Depends(get_session_service)
):
    """List all sessions for a user."""
    try:
        sessions = await session_service.list_sessions(user_id, limit)
        print(f"📋 Listed {len(sessions)} sessions for user: {user_id}")
        return sessions
    except Exception as e:
        print(f"❌ Error listing sessions: {e}")
        raise HTTPException(status_code=500, detail="Failed to list sessions")


@router.get("/{session_id}", response_model=SessionResponse)
async def get_session(
    session_id: str,
    session_service: SessionService = Depends(get_session_service)
):
    """Get a specific session by ID."""
    try:
        session = await session_service.get_session(session_id)
        if not session:
            raise HTTPException(status_code=404, detail="Session not found")
        return session
    except HTTPException:
        raise
    except Exception as e:
        print(f"❌ Error getting session: {e}")
        raise HTTPException(status_code=500, detail="Failed to get session")


@router.put("/{session_id}", response_model=SessionResponse)
async def update_session(
    session_id: str,
    update_data: SessionUpdate,
    session_service: SessionService = Depends(get_session_service)
):
    """Update an existing session."""
    try:
        session = await session_service.update_session(session_id, update_data)
        if not session:
            raise HTTPException(status_code=404, detail="Session not found")
        return session
    except HTTPException:
        raise
    except Exception as e:
        print(f"❌ Error updating session: {e}")
        raise HTTPException(status_code=500, detail="Failed to update session")


@router.post("/{session_id}/activate")
async def activate_session(
    session_id: str,
    session_service: SessionService = Depends(get_session_service)
):
    """Activate a session (set as current active session)."""
    try:
        success = await session_service.set_active_session(session_id)
        if not success:
            raise HTTPException(status_code=404, detail="Session not found")
        return {"message": "Session activated successfully"}
    except HTTPException:
        raise
    except Exception as e:
        print(f"❌ Error activating session: {e}")
        raise HTTPException(status_code=500, detail="Failed to activate session")


@router.get("/{session_id}/history", response_model=SessionHistoryResponse)
async def get_session_history(
    session_id: str,
    session_service: SessionService = Depends(get_session_service)
):
    """Get conversation history for a specific session."""
    try:
        # Get session to retrieve thread_id
        session = await session_service.get_session(session_id)
        if not session:
            raise HTTPException(status_code=404, detail="Session not found")
        
        # This will be implemented when we integrate with LangGraph service
        # For now, return empty history
        return SessionHistoryResponse(
            session_id=session_id,
            messages=[],
            total_messages=0
        )
    except HTTPException:
        raise
    except Exception as e:
        print(f"❌ Error getting session history: {e}")
        raise HTTPException(status_code=500, detail="Failed to get session history")


@router.delete("/{session_id}")
async def delete_session(
    session_id: str,
    session_service: SessionService = Depends(get_session_service)
):
    """Delete a session."""
    try:
        success = await session_service.delete_session(session_id)
        if not success:
            raise HTTPException(status_code=404, detail="Session not found")
        return {"message": "Session deleted successfully"}
    except HTTPException:
        raise
    except Exception as e:
        print(f"❌ Error deleting session: {e}")
        raise HTTPException(status_code=500, detail="Failed to delete session")


@router.get("/ui/management", response_class=HTMLResponse)
async def session_management_ui():
    """Session management UI page."""
    return """
    <!DOCTYPE html>
    <html>
    <head>
        <title>Session Management - Intelligence Demo</title>
        <meta charset="utf-8">
        <meta name="viewport" content="width=device-width, initial-scale=1">
        <style>
            body { font-family: Arial, sans-serif; margin: 0; padding: 20px; background-color: #f5f5f5; }
            .container { max-width: 800px; margin: 0 auto; background: white; padding: 20px; border-radius: 8px; box-shadow: 0 2px 10px rgba(0,0,0,0.1); }
            .header { display: flex; justify-content: space-between; align-items: center; margin-bottom: 20px; }
            .btn { padding: 10px 20px; background: #3498db; color: white; text-decoration: none; border-radius: 4px; border: none; cursor: pointer; }
            .btn:hover { background: #2980b9; }
            .btn-secondary { background: #95a5a6; }
            .btn-secondary:hover { background: #7f8c8d; }
            .session-list { list-style: none; padding: 0; }
            .session-item { padding: 15px; border: 1px solid #ddd; margin-bottom: 10px; border-radius: 4px; display: flex; justify-content: space-between; align-items: center; }
            .session-info h3 { margin: 0 0 5px 0; color: #2c3e50; }
            .session-meta { color: #7f8c8d; font-size: 0.9em; }
            .session-actions { display: flex; gap: 10px; }
            .active { border-color: #3498db; background-color: #ecf0f1; }
        </style>
    </head>
    <body>
        <div class="container">
            <div class="header">
                <h1>📋 Session Management</h1>
                <div>
                    <button class="btn" onclick="createNewSession()">New Session</button>
                    <a href="/chat/" class="btn btn-secondary">Back to Chat</a>
                </div>
            </div>
            
            <div id="loading">Loading sessions...</div>
            <ul id="sessionList" class="session-list" style="display: none;">
                <!-- Sessions will be loaded here -->
            </ul>
        </div>

        <script>
            async function loadSessions() {
                try {
                    const response = await fetch('/sessions/');
                    const sessions = await response.json();
                    displaySessions(sessions);
                } catch (error) {
                    console.error('Error loading sessions:', error);
                    document.getElementById('loading').textContent = 'Error loading sessions';
                }
            }

            function displaySessions(sessions) {
                const sessionList = document.getElementById('sessionList');
                const loading = document.getElementById('loading');
                
                loading.style.display = 'none';
                sessionList.style.display = 'block';
                
                sessionList.innerHTML = '';
                
                sessions.forEach(session => {
                    const li = document.createElement('li');
                    li.className = `session-item ${session.is_active ? 'active' : ''}`;
                    
                    const lastActivity = new Date(session.last_activity).toLocaleString();
                    
                    li.innerHTML = `
                        <div class="session-info">
                            <h3>${session.title}</h3>
                            <div class="session-meta">
                                Created: ${new Date(session.created_at).toLocaleDateString()} | 
                                Last Activity: ${lastActivity} | 
                                Messages: ${session.message_count}
                                ${session.is_active ? ' | <strong>ACTIVE</strong>' : ''}
                            </div>
                        </div>
                        <div class="session-actions">
                            <button class="btn btn-secondary" onclick="switchToSession('${session.id}')">Switch To</button>
                            <button class="btn btn-secondary" onclick="deleteSession('${session.id}')">Delete</button>
                        </div>
                    `;
                    
                    sessionList.appendChild(li);
                });
            }

            async function createNewSession() {
                const title = prompt('Enter session title:', `Investigation Session - ${new Date().toLocaleDateString()}`);
                if (!title) return;
                
                try {
                    const response = await fetch('/sessions/', {
                        method: 'POST',
                        headers: { 'Content-Type': 'application/json' },
                        body: JSON.stringify({ title: title })
                    });
                    
                    if (response.ok) {
                        await loadSessions();
                        alert('Session created successfully!');
                    } else {
                        alert('Error creating session');
                    }
                } catch (error) {
                    console.error('Error creating session:', error);
                    alert('Error creating session');
                }
            }

            async function switchToSession(sessionId) {
                try {
                    const response = await fetch(`/sessions/${sessionId}/activate`, {
                        method: 'POST'
                    });
                    
                    if (response.ok) {
                        window.location.href = '/chat/';
                    } else {
                        alert('Error switching to session');
                    }
                } catch (error) {
                    console.error('Error switching session:', error);
                    alert('Error switching to session');
                }
            }

            async function deleteSession(sessionId) {
                if (!confirm('Are you sure you want to delete this session?')) return;
                
                try {
                    const response = await fetch(`/sessions/${sessionId}`, {
                        method: 'DELETE'
                    });
                    
                    if (response.ok) {
                        await loadSessions();
                        alert('Session deleted successfully!');
                    } else {
                        alert('Error deleting session');
                    }
                } catch (error) {
                    console.error('Error deleting session:', error);
                    alert('Error deleting session');
                }
            }

            // Load sessions on page load
            window.onload = loadSessions;
        </script>
    </body>
    </html>
    """
