"""
Chat router for agent interactions.
"""

from typing import Optional
from fastapi import APIRouter, HTTPException, Depends, Request, UploadFile, File
from fastapi.responses import HTMLResponse
from pydantic import BaseModel
from datetime import datetime
import os
import uuid

from app.services.langgraph_service import LangGraphService
from app.services.session_service import SessionService
from app.services.database import DatabaseService, get_db_service
from app.dependencies import get_langgraph_service
from app.schemas.sessions import SessionUpdate

router = APIRouter(prefix="/chat", tags=["chat"])


async def get_session_service(db_service: DatabaseService = Depends(get_db_service)) -> SessionService:
    """Dependency to get session service."""
    return SessionService(db_service.database)

class ChatMessage(BaseModel):
    """Chat message model."""
    message: str
    session_id: str
    user_id: str = "default_user"
    thread_id: str = None
    image_path: Optional[str] = None

class ChatResponse(BaseModel):
    """Chat response model."""
    response: str
    session_id: str
    thread_id: str
    timestamp: str
    message_count: int

@router.get("/", response_class=HTMLResponse)
async def chat_interface(request: Request):
    """Chat interface page with session management."""
    return """
    <!DOCTYPE html>
    <html>
    <head>
        <title>Intelligence Agent Chat</title>
        <meta charset="utf-8">
        <meta name="viewport" content="width=device-width, initial-scale=1">
        <style>
            body { font-family: Arial, sans-serif; margin: 0; padding: 0; background-color: #f5f5f5; }
            .main-container { display: flex; height: 100vh; }
            .sidebar { width: 300px; background: #2c3e50; color: white; padding: 20px; overflow-y: auto; }
            .chat-area { flex: 1; display: flex; flex-direction: column; }
            .status-pane { width: 350px; background: #34495e; color: white; padding: 20px; overflow-y: auto; border-left: 1px solid #2c3e50; }
            .header { background: #34495e; color: white; padding: 15px 20px; display: flex; justify-content: space-between; align-items: center; }
            .chat-container { flex: 1; overflow-y: auto; padding: 20px; background: white; }
            .input-container { padding: 20px; background: white; border-top: 1px solid #eee; }
            .message { margin: 10px 0; padding: 10px; border-radius: 5px; }
            .user-message { background: #3498db; color: white; margin-left: 20%; }
            .agent-message { background: #ecf0f1; color: #2c3e50; margin-right: 20%; }
            .input-row { display: flex; gap: 10px; align-items: center; margin-bottom: 10px; }
            .input-row input { flex: 1; padding: 10px; border: 1px solid #ddd; border-radius: 4px; }
            .input-row button { padding: 10px 20px; background: #3498db; color: white; border: none; border-radius: 4px; cursor: pointer; }
            .input-row button:hover { background: #2980b9; }
            .file-input-container { display: flex; gap: 10px; align-items: center; flex-wrap: wrap; justify-content: space-between; }
            .file-input-container input[type="file"] { display: none; }
            .file-input-container label { padding: 8px 16px; background: #95a5a6; color: white; border-radius: 4px; cursor: pointer; font-size: 14px; }
            .file-input-container label:hover { background: #7f8c8d; }
            .image-preview { max-width: 200px; max-height: 150px; border-radius: 4px; margin: 10px 0; display: none; }
            .uploaded-image { max-width: 150px; max-height: 100px; border-radius: 4px; margin: 5px; }
            .uploaded-filename { display: inline-block; padding: 8px 12px; background: #e8f5e8; border-radius: 4px; margin: 0 5px; font-size: 14px; color: #2c3e50; cursor: pointer; border: 1px solid #27ae60; }
            .uploaded-filename:hover { background: #d5f4e6; }
            .attachment-paperclip { display: inline-block; padding: 8px 12px; background: #f8f9fa; border-radius: 4px; margin: 0 5px; font-size: 16px; color: #6c757d; cursor: pointer; border: 1px solid #dee2e6; }
            .attachment-paperclip:hover { background: #e9ecef; color: #495057; }
            .chat-attachment { display: inline-block; padding: 4px 8px; background: #e3f2fd; border-radius: 4px; margin: 0 5px; font-size: 14px; color: #1976d2; cursor: pointer; border: 1px solid #bbdefb; }
            .chat-attachment:hover { background: #bbdefb; color: #0d47a1; }
            .image-modal { display: none; position: fixed; z-index: 1000; left: 0; top: 0; width: 100%; height: 100%; background-color: rgba(0,0,0,0.8); }
            .image-modal-content { position: absolute; top: 50%; left: 50%; transform: translate(-50%, -50%); max-height: 500px; max-width: 90%; }
            .image-modal img { max-height: 500px; width: auto; border-radius: 8px; box-shadow: 0 4px 20px rgba(0,0,0,0.5); }
            .image-modal-close { position: absolute; top: 10px; right: 20px; color: white; font-size: 28px; font-weight: bold; cursor: pointer; }
            .image-modal-close:hover { color: #ccc; }
            .status { padding: 10px; background: #e8f5e8; border-radius: 4px; margin-bottom: 10px; }
            .session-item { padding: 12px; margin: 5px 0; background: rgba(255,255,255,0.1); border-radius: 6px; cursor: pointer; transition: all 0.2s ease; border: 2px solid transparent; }
            .session-item:hover { background: rgba(255,255,255,0.2); border-color: rgba(255,255,255,0.3); }
            .session-item.active { background: rgba(52, 152, 219, 0.4); border-color: rgba(52, 152, 219, 0.6); }
            .session-title { font-weight: bold; margin-bottom: 5px; }
            .session-meta { font-size: 0.8em; opacity: 0.8; }
            .btn { padding: 8px 16px; background: #3498db; color: white; text-decoration: none; border-radius: 4px; border: none; cursor: pointer; font-size: 14px; }
            .btn:hover { background: #2980b9; }
            .btn-secondary { background: #95a5a6; }
            .btn-secondary:hover { background: #7f8c8d; }
            .btn-small { padding: 6px 12px; font-size: 12px; }
            .current-session { background: rgba(52, 152, 219, 0.2); padding: 10px; border-radius: 4px; margin-bottom: 15px; }
            .session-actions { margin-top: 15px; }
            .session-actions button { margin-right: 10px; margin-bottom: 10px; }
            .session-actions { margin-top: 10px; }
            .btn-danger { background: #e74c3c; color: white; border: none; padding: 5px 10px; border-radius: 3px; cursor: pointer; font-size: 12px; }
            .btn-danger:hover { background: #c0392b; }
            .modal { display: none; position: fixed; z-index: 1000; left: 0; top: 0; width: 100%; height: 100%; background-color: rgba(0,0,0,0.5); }
            .modal-content { background-color: white; margin: 15% auto; padding: 20px; border-radius: 8px; width: 80%; max-width: 500px; }
            .close { color: #aaa; float: right; font-size: 28px; font-weight: bold; cursor: pointer; }
            .close:hover { color: black; }
            .status-section { margin-bottom: 20px; }
            .status-section h4 { margin: 0 0 10px 0; color: #ecf0f1; font-size: 14px; text-transform: uppercase; letter-spacing: 1px; }
            .status-item { background: rgba(255,255,255,0.1); padding: 8px 12px; margin: 5px 0; border-radius: 4px; font-size: 12px; }
            .status-item.success { background: rgba(46, 204, 113, 0.2); border-left: 3px solid #2ecc71; }
            .status-item.info { background: rgba(52, 152, 219, 0.2); border-left: 3px solid #3498db; }
            .status-item.warning { background: rgba(241, 196, 15, 0.2); border-left: 3px solid #f1c40f; }
            .status-item.error { background: rgba(231, 76, 60, 0.2); border-left: 3px solid #e74c3c; }
            .status-timestamp { color: #bdc3c7; font-size: 10px; }
            .tool-call { background: rgba(155, 89, 182, 0.2); border-left: 3px solid #9b59b6; }
            .mongodb-operation { background: rgba(230, 126, 34, 0.2); border-left: 3px solid #e67e22; }
            .agent-thinking { background: rgba(41, 128, 185, 0.2); border-left: 3px solid #2980b9; }
            .status-log { max-height: 300px; overflow-y: auto; }
            .status-log::-webkit-scrollbar { width: 4px; }
            .status-log::-webkit-scrollbar-track { background: rgba(255,255,255,0.1); }
            .status-log::-webkit-scrollbar-thumb { background: rgba(255,255,255,0.3); border-radius: 2px; }
        </style>
    </head>
    <body>
        <div class="main-container">
            <div class="sidebar">
                <h3>📋 Sessions</h3>
                <div id="sessionList">
                    <div style="color: #bdc3c7; font-style: italic;">Loading sessions...</div>
                </div>
                
                <div class="session-actions">
                    <button class="btn btn-small" onclick="createNewSession()" title="Start a new investigation session">New Session</button>
                </div>
            </div>
            
            <div class="chat-area">
                <div class="header">
                    <div>
                        <h2>🤖 Intelligence Agent</h2>
                        <div id="currentSessionInfo" class="current-session" style="display: none;">
                            <strong>Current Session:</strong> <span id="currentSessionTitle"></span>
                        </div>
                    </div>
                    <div>
                        <a href="/" class="btn btn-secondary">Home</a>
                    </div>
                </div>
                
                <div class="chat-container" id="chatContainer">
                    <div class="status" id="status">System ready. Loading sessions...</div>
                </div>
                
                <div class="input-container">
                    <div class="input-row">
                        <input type="text" id="messageInput" placeholder="Ask about incidents, personas, or investigations..." onkeypress="handleKeyPress(event)">
                        <button onclick="sendMessage()">Send</button>
                    </div>
                    
                    <div class="file-input-container">
                        <div style="display: flex; gap: 10px; align-items: center;">
                            <label for="imageInput">📷 Upload Image</label>
                            <input type="file" id="imageInput" accept="image/*" onchange="handleImageUpload(event)">
                            <div id="attachmentPaperclip" class="attachment-paperclip" onclick="showImageModal()" style="display: none;" title="Click to view attached image">📎</div>
                        </div>
                        <button onclick="clearImage()" id="clearImageBtn" style="display: none; padding: 8px 16px; background: #e74c3c; color: white; border: none; border-radius: 4px; cursor: pointer;">Clear</button>
                    </div>
                </div>
            </div>
            
            <div class="status-pane">
                <h3>🔍 Agent Status</h3>
                
                <div class="status-section">
                    <h4>Current Activity</h4>
                    <div id="currentActivity" class="status-item info">
                        <div>System ready</div>
                        <div class="status-timestamp" id="currentActivityTime"></div>
                    </div>
                </div>
                
                <div class="status-section">
                    <h4>Tool Calls</h4>
                    <div id="toolCalls" class="status-log">
                        <div class="status-item tool-call">
                            <div>No tool calls yet</div>
                            <div class="status-timestamp">Waiting...</div>
                        </div>
                    </div>
                </div>
                
                <div class="status-section">
                    <h4>MongoDB Operations</h4>
                    <div id="mongodbOps" class="status-log">
                        <div class="status-item mongodb-operation">
                            <div>No operations yet</div>
                            <div class="status-timestamp">Waiting...</div>
                        </div>
                    </div>
                </div>
                
                <div class="status-section">
                    <h4>Agent Thinking</h4>
                    <div id="agentThinking" class="status-log">
                        <div class="status-item agent-thinking">
                            <div>Agent idle</div>
                            <div class="status-timestamp">Ready for input</div>
                        </div>
                    </div>
                </div>
                
                <div class="status-section">
                    <h4>Session Info</h4>
                    <div id="sessionInfo" class="status-item info">
                        <div>Session: <span id="currentSessionId">None</span></div>
                        <div>Thread: <span id="currentThreadId">None</span></div>
                        <div>Messages: <span id="messageCount">0</span></div>
                    </div>
                </div>
            </div>
        </div>
        
        
        
        <!-- Modal for displaying uploaded image -->
        <div id="imageModal" class="image-modal" onclick="closeImageModal()">
            <span class="image-modal-close" onclick="closeImageModal()">&times;</span>
            <div class="image-modal-content" onclick="event.stopPropagation()">
                <img id="modalImage" src="" alt="Uploaded Image">
            </div>
        </div>

        <script>
            let currentSessionId = null;
            let currentThreadId = null;
            let uploadedImageFile = null;
            let uploadedImagePath = null;
            let currentImageData = null; // Store image data for modal display
            let sessions = [];
            let websocket = null;
            
            // Initialize on page load
            window.onload = function() {
                updateCurrentActivity('Initializing system...', 'info');
                addMongoDBOperation('System Init', 'sessions', 'Loading session data');
                connectWebSocket();
                loadSessionsAndUseMostRecent();
            };
            
            // WebSocket connection management
            function connectWebSocket() {
                const protocol = window.location.protocol === 'https:' ? 'wss:' : 'ws:';
                const wsUrl = `${protocol}//${window.location.host}/ws/status`;
                
                try {
                    websocket = new WebSocket(wsUrl);
                    
                    websocket.onopen = function(event) {
                        console.log('WebSocket connected');
                        updateCurrentActivity('WebSocket connected', 'success');
                        addMongoDBOperation('WebSocket Connect', 'system', 'Real-time status updates enabled');
                    };
                    
                    websocket.onmessage = function(event) {
                        try {
                            const data = JSON.parse(event.data);
                            handleWebSocketMessage(data);
                        } catch (e) {
                            console.log('WebSocket message:', event.data);
                        }
                    };
                    
                    websocket.onclose = function(event) {
                        console.log('WebSocket disconnected');
                        updateCurrentActivity('WebSocket disconnected', 'warning');
                        // Attempt to reconnect after 3 seconds
                        setTimeout(connectWebSocket, 3000);
                    };
                    
                    websocket.onerror = function(error) {
                        console.error('WebSocket error:', error);
                        updateCurrentActivity('WebSocket error', 'error');
                    };
                    
                } catch (error) {
                    console.error('Failed to connect WebSocket:', error);
                    updateCurrentActivity('WebSocket connection failed', 'error');
                }
            }
            
            function handleWebSocketMessage(data) {
                switch (data.type) {
                    case 'agent_activity':
                        updateCurrentActivity(data.message, data.status || 'info');
                        break;
                    case 'tool_call':
                        addToolCall(data.tool_name, data.parameters, data.result);
                        break;
                    case 'mongodb_operation':
                        addMongoDBOperation(data.operation, data.collection, data.details);
                        break;
                    case 'agent_thinking':
                        addAgentThinking(data.thought, data.status || 'info');
                        break;
                    case 'session_update':
                        updateSessionInfo(data.session_id, data.thread_id, data.message_count);
                        break;
                    default:
                        console.log('Unknown WebSocket message type:', data.type);
                }
            }
            
            function sendWebSocketMessage(message) {
                if (websocket && websocket.readyState === WebSocket.OPEN) {
                    websocket.send(JSON.stringify(message));
                }
            }
            
            async function loadSessionsAndUseMostRecent() {
                await loadSessions();
                
                // Try to use the most recent session or prompt for new one
                if (sessions.length > 0) {
                    const mostRecent = sessions[0];
                    await switchToSession(mostRecent.id);
                } else {
                    // No sessions exist, show welcome message
                    const status = document.getElementById('status');
                    status.textContent = 'Welcome! Click "New Session" to start your first investigation.';
                }
            }
            
            async function loadSessions() {
                try {
                    const response = await fetch('/sessions/');
                    sessions = await response.json();
                    displaySessions();
                } catch (error) {
                    console.error('Error loading sessions:', error);
                    document.getElementById('sessionList').innerHTML = '<div style="color: #e74c3c;">Error loading sessions</div>';
                }
            }
            
            function displaySessions() {
                const sessionList = document.getElementById('sessionList');
                sessionList.innerHTML = '';
                
                if (sessions.length === 0) {
                    sessionList.innerHTML = '<div style="color: #bdc3c7; font-style: italic; padding: 10px;">No sessions yet. Create your first session!</div>';
                    return;
                }
                
                sessions.forEach(session => {
                    const div = document.createElement('div');
                    div.className = `session-item ${session.id === currentSessionId ? 'active' : ''}`;
                    div.onclick = () => switchToSession(session.id);
                    div.style.cursor = 'pointer';
                    div.title = `Click to switch to: ${session.title}`;
                    
                    const lastActivity = new Date(session.last_activity).toLocaleString();
                    
                    div.innerHTML = `
                        <div class="session-title">${session.title}</div>
                        <div class="session-meta">
                            ${lastActivity} | ${session.message_count} messages
                            ${session.is_active ? ' | <strong>ACTIVE</strong>' : ''}
                        </div>
                        <div class="session-actions">
                            <button class="btn btn-danger btn-small" onclick="event.stopPropagation(); deleteSession('${session.id}')" title="Delete this session and all associated data">Delete</button>
                        </div>
                    `;
                    
                    sessionList.appendChild(div);
                });
            }
            
            async function createNewSession() {
                const title = prompt('Enter session name:', '');
                
                if (!title || title.trim() === '') {
                    return; // User cancelled or entered empty name
                }
                
                // Clear any existing image data when creating new session
                clearAllImageData();
                
                try {
                    updateCurrentActivity('Creating new session...', 'info');
                    addMongoDBOperation('Session Create', 'sessions', `Creating session: ${title.trim()}`);
                    
                    const response = await fetch('/sessions/', {
                        method: 'POST',
                        headers: { 'Content-Type': 'application/json' },
                        body: JSON.stringify({ title: title.trim() })
                    });
                    
                    if (response.ok) {
                        const newSession = await response.json();
                        currentSessionId = newSession.id;
                        currentThreadId = newSession.thread_id;
                        updateCurrentSessionDisplay(newSession);
                        updateSessionInfo(newSession.id, newSession.thread_id, 0);
                        await loadSessions();
                        clearChat();
                        
                        // Show success message
                        const status = document.getElementById('status');
                        status.textContent = `New session created: ${newSession.title}`;
                        updateCurrentActivity(`Session created: ${newSession.title}`, 'success');
                        addMongoDBOperation('Session Created', 'sessions', `Session ${newSession.id} created successfully`);
                        addAgentThinking('New investigation session initialized');
                    } else {
                        alert('Error creating new session');
                        updateCurrentActivity('Error creating session', 'error');
                    }
                } catch (error) {
                    console.error('Error creating session:', error);
                    alert('Error creating session');
                    updateCurrentActivity('Error creating session', 'error');
                }
            }
            
            async function switchToSession(sessionId) {
                // Don't switch if it's already the current session
                if (sessionId === currentSessionId) {
                    return;
                }
                
                // Clear any existing image data when switching sessions
                clearAllImageData();
                
                try {
                    // Show loading feedback
                    const status = document.getElementById('status');
                    const originalStatus = status.textContent;
                    status.textContent = 'Switching session...';
                    updateCurrentActivity('Switching session...', 'info');
                    addMongoDBOperation('Session Switch', 'sessions', `Activating session ${sessionId}`);
                    
                    // Activate the session
                    const activateResponse = await fetch(`/sessions/${sessionId}/activate`, {
                        method: 'POST'
                    });
                    
                    if (!activateResponse.ok) {
                        throw new Error('Failed to activate session');
                    }
                    
                    // Get session details
                    const sessionResponse = await fetch(`/sessions/${sessionId}`);
                    const session = await sessionResponse.json();
                    
                    currentSessionId = session.id;
                    currentThreadId = session.thread_id;
                    updateCurrentSessionDisplay(session);
                    updateSessionInfo(session.id, session.thread_id, session.message_count);
                    
                    // Load chat history
                    await loadChatHistory(sessionId);
                    await loadSessions(); // Refresh to show active state
                    
                    status.textContent = `Switched to: ${session.title}`;
                    updateCurrentActivity(`Active: ${session.title}`, 'success');
                    addMongoDBOperation('Session Loaded', 'sessions', `Loaded ${session.message_count} messages`);
                    
                } catch (error) {
                    console.error('Error switching session:', error);
                    alert('Error switching to session');
                    status.textContent = 'Error switching session';
                    updateCurrentActivity('Error switching session', 'error');
                }
            }
            
            async function loadChatHistory(sessionId) {
                try {
                    const response = await fetch(`/chat/history/${sessionId}?thread_id=${currentThreadId}`);
                    const history = await response.json();
                    
                    clearChat();
                    
                    if (history.messages && history.messages.length > 0) {
                        history.messages.forEach(msg => {
                            
                            // Handle different message types from LangGraph
                            if (msg.type === 'HumanMessage' || msg.type === 'MessagesHuman') {
                                addMessage(msg.content, 'user');
                            } else if (msg.type === 'AIMessage' || msg.type === 'MessagesAI') {
                                addMessage(msg.content, 'agent');
                            } else if (msg.type === 'SystemMessage' || msg.type === 'MessagesSystem') {
                                // Skip system messages in display
                            } else if (msg.type === 'ToolMessage' || msg.type === 'MessagesTool') {
                                // Skip tool messages in display as they're usually just data
                            } else {
                                // Handle any other message types - default to agent message
                                if (msg.content && typeof msg.content === 'string') {
                                    addMessage(msg.content, 'agent');
                                }
                            }
                        });
                    }
                    
                } catch (error) {
                    console.error('Error loading chat history:', error);
                    clearChat();
                }
            }
            
            function updateCurrentSessionDisplay(session) {
                const sessionInfo = document.getElementById('currentSessionInfo');
                const sessionTitle = document.getElementById('currentSessionTitle');
                
                if (session) {
                    sessionTitle.textContent = session.title;
                    sessionInfo.style.display = 'block';
                } else {
                    sessionInfo.style.display = 'none';
                }
            }
            
            function clearChat() {
                const container = document.getElementById('chatContainer');
                container.innerHTML = '<div class="status" id="status">Session ready. Start a conversation!</div>';
            }
            
            
            
            function handleKeyPress(event) {
                if (event.key === 'Enter') {
                    sendMessage();
                }
            }
            
            function handleImageUpload(event) {
                const file = event.target.files[0];
                console.log('File selected:', file);
                
                if (!file) {
                    console.log('No file selected');
                    return;
                }
                
                if (!file.type.startsWith('image/')) {
                    alert('Please select a valid image file.');
                    return;
                }
                
                console.log('Valid image file:', file.name, 'Type:', file.type, 'Size:', file.size);
                uploadedImageFile = file;
                
                // Show paperclip attachment icon
                const paperclipDiv = document.getElementById('attachmentPaperclip');
                paperclipDiv.style.display = 'inline-block';
                document.getElementById('clearImageBtn').style.display = 'inline-block';
                
                // Store the file for modal display
                const reader = new FileReader();
                reader.onload = function(e) {
                    currentImageData = e.target.result; // Store image data globally
                    document.getElementById('modalImage').src = e.target.result;
                };
                reader.readAsDataURL(file);
                
                // Upload file to server
                console.log('Starting upload process...');
                uploadImage(file);
            }
            
            function clearImage() {
                uploadedImageFile = null;
                uploadedImagePath = null;
                // Don't clear currentImageData - keep it for chat message paperclips
                document.getElementById('imageInput').value = '';
                document.getElementById('clearImageBtn').style.display = 'none';
                document.getElementById('attachmentPaperclip').style.display = 'none';
            }
            
            function clearAllImageData() {
                uploadedImageFile = null;
                uploadedImagePath = null;
                currentImageData = null; // Clear stored image data
                document.getElementById('imageInput').value = '';
                document.getElementById('clearImageBtn').style.display = 'none';
                document.getElementById('attachmentPaperclip').style.display = 'none';
            }
            
            function showImageModal() {
                console.log('showImageModal called, currentImageData:', currentImageData ? 'exists' : 'null');
                if (currentImageData) {
                    document.getElementById('modalImage').src = currentImageData;
                    document.getElementById('imageModal').style.display = 'block';
                    console.log('Modal opened with image data');
                } else {
                    console.log('No image data available for modal');
                    alert('No image data available. Please upload an image first.');
                }
            }
            
            function closeImageModal() {
                document.getElementById('imageModal').style.display = 'none';
            }
            
            // Add keyboard support for closing modal
            document.addEventListener('keydown', function(event) {
                if (event.key === 'Escape') {
                    closeImageModal();
                }
            });
            
            async function uploadImage(file) {
                const formData = new FormData();
                formData.append('file', file);
                
                try {
                    console.log('Uploading image:', file.name, 'Size:', file.size, 'Type:', file.type);
                    console.log('Current URL:', window.location.href);
                    console.log('Upload URL:', '/chat/upload-image');
                    
                    // Try full URL first, fallback to relative
                    const uploadUrl = window.location.origin + '/chat/upload-image';
                    console.log('Full upload URL:', uploadUrl);
                    
                    const response = await fetch(uploadUrl, {
                        method: 'POST',
                        body: formData,
                        headers: {
                            'Accept': 'application/json'
                        }
                    });
                    
                    console.log('Upload response status:', response.status);
                    
                    if (!response.ok) {
                        const errorText = await response.text();
                        console.error('Upload failed:', errorText);
                        throw new Error(`Failed to upload image: ${response.status} ${errorText}`);
                    }
                    
                    const data = await response.json();
                    uploadedImagePath = data.file_path;
                    console.log('Image uploaded successfully to:', uploadedImagePath);
                    
                } catch (error) {
                    console.error('Error uploading image:', error);
                    
                    if (error.name === 'TypeError' && error.message.includes('Failed to fetch')) {
                        alert('Network error: Unable to connect to server. Please check if the server is running on port 8000.');
                    } else {
                        alert(`Failed to upload image: ${error.message}`);
                    }
                    clearImage();
                }
            }
            
            async function sendMessage() {
                if (!currentSessionId) {
                    alert('Please select or create a session first');
                    return;
                }
                
                const input = document.getElementById('messageInput');
                let message = input.value.trim();
                
                if (!message && !uploadedImagePath) return;
                
                // Handle image upload case - let user specify what they want
                if (uploadedImagePath && !message) {
                    message = 'Please analyze this image.';
                }
                
                // Add user message to chat with paperclip icon if image present
                let displayMessage = message;
                if (uploadedImagePath) {
                    displayMessage += ' <span class="chat-attachment" onclick="showImageModal()" title="Click to view attached image">📎</span>';
                }
                addMessage(displayMessage, 'user');
                
                input.value = '';
                
                // Show loading
                const status = document.getElementById('status');
                status.textContent = 'Agent is thinking...';
                updateCurrentActivity('Agent is thinking...', 'info');
                addAgentThinking('Processing user message and determining response strategy');
                
                // Send WebSocket updates
                sendWebSocketMessage({
                    type: 'agent_activity',
                    message: 'Agent is thinking...',
                    status: 'info'
                });
                
                // Let the LangGraph agent decide what tools to use
                // Don't pre-emptively show tool calls - wait for actual agent decisions
                if (uploadedImagePath) {
                    addMongoDBOperation('Image Analysis', 'system', 'Processing uploaded image for analysis');
                }
                
                try {
                    const requestBody = {
                        message: message,
                        session_id: currentSessionId,
                        user_id: 'demo_user',
                        thread_id: currentThreadId
                    };
                    
                    // Include image path if available
                    if (uploadedImagePath) {
                        requestBody.image_path = uploadedImagePath;
                    }
                    
                    addMongoDBOperation('Message Save', 'agent_sessions', 'Saving message to session thread');
                    
                    const response = await fetch('/chat/message', {
                        method: 'POST',
                        headers: { 'Content-Type': 'application/json' },
                        body: JSON.stringify(requestBody)
                    });
                    
                    if (!response.ok) {
                        throw new Error('Failed to get response');
                    }
                    
                    const data = await response.json();
                    addMessage(data.response, 'agent');
                    status.textContent = `Response received (${data.message_count} messages in session)`;
                    updateCurrentActivity('Response generated successfully', 'success');
                    addAgentThinking('Generated response based on analysis and available tools');
                    addMongoDBOperation('Response Save', 'agent_sessions', 'Saved agent response to session');
                    
                    // Send WebSocket updates for successful response
                    sendWebSocketMessage({
                        type: 'agent_activity',
                        message: 'Response generated successfully',
                        status: 'success'
                    });
                    
                    sendWebSocketMessage({
                        type: 'agent_thinking',
                        thought: 'Generated response based on analysis and available tools',
                        status: 'info'
                    });
                    
                    sendWebSocketMessage({
                        type: 'mongodb_operation',
                        operation: 'Response Save',
                        collection: 'agent_sessions',
                        details: 'Saved agent response to session'
                    });
                    
                    sendWebSocketMessage({
                        type: 'session_update',
                        session_id: currentSessionId,
                        thread_id: currentThreadId,
                        message_count: data.message_count
                    });
                    
                    // Update session metadata
                    await updateSessionMetadata(currentSessionId, data.message_count);
                    updateSessionInfo(currentSessionId, currentThreadId, data.message_count);
                    
                    // Clear image after sending
                    if (uploadedImagePath) {
                        clearImage();
                    }
                    
                } catch (error) {
                    addMessage('Sorry, I encountered an error. Please try again.', 'agent');
                    status.textContent = 'Error occurred';
                    updateCurrentActivity('Error processing message', 'error');
                    addAgentThinking('Error occurred during processing', 'error');
                }
            }
            
            async function updateSessionMetadata(sessionId, messageCount) {
                try {
                    await fetch(`/sessions/${sessionId}`, {
                        method: 'PUT',
                        headers: { 'Content-Type': 'application/json' },
                        body: JSON.stringify({ 
                            message_count: messageCount,
                            last_activity: new Date().toISOString()
                        })
                    });
                } catch (error) {
                    console.error('Error updating session metadata:', error);
                }
            }
            
            function addImageMessage(imagePath) {
                const container = document.getElementById('chatContainer');
                const messageDiv = document.createElement('div');
                messageDiv.className = 'message user-message';
                
                const img = document.createElement('img');
                img.src = `/uploads/${imagePath.split('/').pop()}`;
                img.className = 'uploaded-image';
                img.alt = 'Uploaded image';
                
                messageDiv.appendChild(img);
                container.appendChild(messageDiv);
                container.scrollTop = container.scrollHeight;
            }
            
            function addMessage(content, type) {
                const container = document.getElementById('chatContainer');
                const messageDiv = document.createElement('div');
                messageDiv.className = `message ${type}-message`;
                messageDiv.innerHTML = content;
                container.appendChild(messageDiv);
                container.scrollTop = container.scrollHeight;
            }
            
            // Status pane management functions
            function updateCurrentActivity(message, type = 'info') {
                const activityDiv = document.getElementById('currentActivity');
                const timeDiv = document.getElementById('currentActivityTime');
                
                activityDiv.className = `status-item ${type}`;
                activityDiv.querySelector('div').textContent = message;
                timeDiv.textContent = new Date().toLocaleTimeString();
            }
            
            function addToolCall(toolName, parameters = '', result = '') {
                const toolCallsDiv = document.getElementById('toolCalls');
                
                // Clear "no tool calls yet" message if it exists
                if (toolCallsDiv.children.length === 1 && toolCallsDiv.children[0].textContent.includes('No tool calls yet')) {
                    toolCallsDiv.innerHTML = '';
                }
                
                const toolDiv = document.createElement('div');
                toolDiv.className = 'status-item tool-call';
                toolDiv.innerHTML = `
                    <div><strong>${toolName}</strong></div>
                    ${parameters ? `<div style="font-size: 11px; color: #bdc3c7;">Params: ${parameters}</div>` : ''}
                    ${result ? `<div style="font-size: 11px; color: #bdc3c7;">Result: ${result.substring(0, 100)}${result.length > 100 ? '...' : ''}</div>` : ''}
                    <div class="status-timestamp">${new Date().toLocaleTimeString()}</div>
                `;
                
                toolCallsDiv.insertBefore(toolDiv, toolCallsDiv.firstChild);
                
                // Keep only last 10 tool calls
                while (toolCallsDiv.children.length > 10) {
                    toolCallsDiv.removeChild(toolCallsDiv.lastChild);
                }
            }
            
            function addMongoDBOperation(operation, collection = '', details = '') {
                const mongoDiv = document.getElementById('mongodbOps');
                
                // Clear "no operations yet" message if it exists
                if (mongoDiv.children.length === 1 && mongoDiv.children[0].textContent.includes('No operations yet')) {
                    mongoDiv.innerHTML = '';
                }
                
                const opDiv = document.createElement('div');
                opDiv.className = 'status-item mongodb-operation';
                opDiv.innerHTML = `
                    <div><strong>${operation}</strong> ${collection ? `on ${collection}` : ''}</div>
                    ${details ? `<div style="font-size: 11px; color: #bdc3c7;">${details}</div>` : ''}
                    <div class="status-timestamp">${new Date().toLocaleTimeString()}</div>
                `;
                
                mongoDiv.insertBefore(opDiv, mongoDiv.firstChild);
                
                // Keep only last 10 operations
                while (mongoDiv.children.length > 10) {
                    mongoDiv.removeChild(mongoDiv.lastChild);
                }
            }
            
            function addAgentThinking(thought, type = 'info') {
                const thinkingDiv = document.getElementById('agentThinking');
                
                // Clear "agent idle" message if it exists
                if (thinkingDiv.children.length === 1 && thinkingDiv.children[0].textContent.includes('Agent idle')) {
                    thinkingDiv.innerHTML = '';
                }
                
                const thoughtDiv = document.createElement('div');
                thoughtDiv.className = `status-item agent-thinking ${type}`;
                thoughtDiv.innerHTML = `
                    <div>${thought}</div>
                    <div class="status-timestamp">${new Date().toLocaleTimeString()}</div>
                `;
                
                thinkingDiv.insertBefore(thoughtDiv, thinkingDiv.firstChild);
                
                // Keep only last 10 thoughts
                while (thinkingDiv.children.length > 10) {
                    thinkingDiv.removeChild(thinkingDiv.lastChild);
                }
            }
            
            function updateSessionInfo(sessionId, threadId, messageCount) {
                document.getElementById('currentSessionId').textContent = sessionId || 'None';
                document.getElementById('currentThreadId').textContent = threadId || 'None';
                document.getElementById('messageCount').textContent = messageCount || '0';
            }
            
            async function deleteSession(sessionId) {
                if (!confirm('Are you sure you want to delete this session? This will permanently remove the session and all associated conversation data.')) {
                    return;
                }
                
                try {
                    updateCurrentActivity('Deleting session...', 'info');
                    addMongoDBOperation('Session Deletion', 'sessions', `Deleting session ${sessionId} and associated data`);
                    
                    const response = await fetch(`/sessions/${sessionId}`, {
                        method: 'DELETE'
                    });
                    
                    if (response.ok) {
                        // If we're deleting the current session, clear the chat and reset
                        if (sessionId === currentSessionId) {
                            currentSessionId = null;
                            currentThreadId = null;
                            clearChat();
                            updateCurrentSessionDisplay(null);
                            updateSessionInfo(null, null, 0);
                        }
                        
                        // Reload sessions to update the list
                        await loadSessions();
                        
                        updateCurrentActivity('Session deleted successfully', 'success');
                        addMongoDBOperation('Session Deleted', 'sessions', `Session ${sessionId} and all associated data deleted`);
                        
                        // Show success message
                        const status = document.getElementById('status');
                        status.textContent = 'Session deleted successfully';
                    } else {
                        const errorData = await response.json();
                        throw new Error(errorData.detail || 'Failed to delete session');
                    }
                } catch (error) {
                    console.error('Error deleting session:', error);
                    alert(`Error deleting session: ${error.message}`);
                    updateCurrentActivity('Error deleting session', 'error');
                }
            }
        </script>
    </body>
    </html>
    """

@router.post("/upload-image")
async def upload_image(file: UploadFile = File(...)):
    """Upload an image file for facial recognition."""
    try:
        # Validate file type
        if not file.content_type.startswith('image/'):
            raise HTTPException(status_code=400, detail="File must be an image")
        
        # Create uploads directory if it doesn't exist
        upload_dir = "uploads"
        os.makedirs(upload_dir, exist_ok=True)
        
        # Generate unique filename
        file_extension = os.path.splitext(file.filename)[1]
        unique_filename = f"{uuid.uuid4()}{file_extension}"
        file_path = os.path.join(upload_dir, unique_filename)
        
        # Save file
        with open(file_path, "wb") as buffer:
            content = await file.read()
            buffer.write(content)
        
        return {"file_path": file_path, "filename": unique_filename}
        
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Error uploading image: {str(e)}")

@router.post("/message", response_model=ChatResponse)
async def send_message(
    chat_message: ChatMessage,
    langgraph: LangGraphService = Depends(get_langgraph_service),
    session_service: SessionService = Depends(get_session_service)
):
    """Send a message to the agent and get response."""
    try:
        # Let the agent decide whether to use facial recognition tools
        # Don't force facial recognition - let LangGraph tools handle it
        message = chat_message.message
        
        # If an image is provided, include it in the context for the agent to decide
        if chat_message.image_path:
            message = f"User has uploaded an image at {chat_message.image_path}. {message}"
        
        response_data = await langgraph.process_message(
            message=message,
            session_id=chat_message.session_id,
            user_id=chat_message.user_id,
            thread_id=chat_message.thread_id
        )
        
        # Update session metadata after successful message
        try:
            await session_service.update_session(
                chat_message.session_id,
                SessionUpdate(
                    message_count=response_data.get("message_count", 0),
                    last_activity=datetime.utcnow()
                )
            )
        except Exception as e:
            print(f"Warning: Failed to update session metadata: {e}")
        
        return ChatResponse(**response_data)
        
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Error processing message: {str(e)}")

@router.get("/history/{session_id}")
async def get_history(
    session_id: str,
    thread_id: str = None,
    langgraph: LangGraphService = Depends(get_langgraph_service)
):
    """Get conversation history for a session."""
    try:
        history = await langgraph.get_conversation_history(
            session_id=session_id,
            thread_id=thread_id
        )
        
        return {
            "session_id": session_id,
            "thread_id": thread_id,
            "messages": history,
            "count": len(history)
        }
        
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Error getting history: {str(e)}")

@router.get("/sessions")
async def list_sessions(
    langgraph: LangGraphService = Depends(get_langgraph_service)
):
    """List active sessions."""
    try:
        # This would need to be implemented in the LangGraph service
        # For now, return a placeholder
        return {
            "sessions": [],
            "message": "Session listing not yet implemented"
        }
        
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Error listing sessions: {str(e)}")

