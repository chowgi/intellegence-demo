"""
FastAPI Intelligence Demo Application

Main application entry point with MongoDB Saver for LangGraph checkpointing.
Demonstrates agentic AI capabilities in a national security context.
"""

from typing import Optional
from contextlib import asynccontextmanager

from fastapi import FastAPI, Depends, Request, WebSocket, WebSocketDisconnect
from fastapi.staticfiles import StaticFiles
from fastapi.responses import HTMLResponse, JSONResponse
from fastapi.middleware.cors import CORSMiddleware
from dotenv import load_dotenv
from datetime import datetime
import uvicorn

from app.services.database import get_database
from app.services.langgraph_service import LangGraphService
from app.dependencies import set_langgraph_service
from app.routers import chat, sessions

# Load environment variables
load_dotenv()

# Global services
langgraph_service: Optional[LangGraphService] = None

# WebSocket connection manager
class ConnectionManager:
    def __init__(self):
        self.active_connections: list[WebSocket] = []

    async def connect(self, websocket: WebSocket):
        await websocket.accept()
        self.active_connections.append(websocket)

    def disconnect(self, websocket: WebSocket):
        self.active_connections.remove(websocket)

    async def broadcast(self, message: str):
        for connection in self.active_connections:
            try:
                await connection.send_text(message)
            except:
                # Remove disconnected connections
                self.active_connections.remove(connection)

manager = ConnectionManager()

@asynccontextmanager
async def lifespan(app: FastAPI):
    """Application lifespan management for startup and shutdown."""
    global langgraph_service
    
    print("🚀 Starting Intelligence Demo Application...")
    
    # Initialize MongoDB connection
    try:
        db = await get_database()
        print("✅ MongoDB connection established")
    except Exception as e:
        print(f"❌ Failed to connect to MongoDB: {e}")
        raise
    
    # Initialize LangGraph service with MongoDB Saver
    try:
        langgraph_service = LangGraphService(db)
        await langgraph_service.initialize()
        set_langgraph_service(langgraph_service)  # Set global service
        print("✅ LangGraph service initialized with MongoDB Saver")
    except Exception as e:
        print(f"❌ Failed to initialize LangGraph service: {e}")
        raise
    
    print("🎉 Application startup complete!")
    
    yield
    
    # Cleanup on shutdown
    print("🛑 Shutting down Intelligence Demo Application...")
    if langgraph_service:
        await langgraph_service.cleanup()
    print("✅ Application shutdown complete")

# Create FastAPI application
app = FastAPI(
    title="Intelligence Demo Platform",
    description="Agentic AI demonstration platform for intelligence analysis",
    version="1.0.0",
    lifespan=lifespan
)

# Add CORS middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # Configure appropriately for production
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Mount uploads directory for images
app.mount("/uploads", StaticFiles(directory="uploads"), name="uploads")

# Include routers
app.include_router(chat.router, tags=["chat"])
app.include_router(sessions.router, tags=["sessions"])

# Import the dependency function
from app.dependencies import get_langgraph_service

# Root endpoint
@app.get("/", response_class=HTMLResponse)
async def root():
    """Root endpoint - redirect to chat interface."""
    return """
    <!DOCTYPE html>
    <html>
    <head>
        <title>Intelligence Demo Platform</title>
        <meta charset="utf-8">
        <meta name="viewport" content="width=device-width, initial-scale=1">
        <style>
            body { font-family: Arial, sans-serif; margin: 0; padding: 40px; background-color: #f5f5f5; text-align: center; }
            .container { max-width: 600px; margin: 0 auto; background: white; padding: 40px; border-radius: 8px; box-shadow: 0 2px 10px rgba(0,0,0,0.1); }
            h1 { color: #2c3e50; margin-bottom: 20px; }
            p { color: #7f8c8d; margin-bottom: 30px; }
            .btn { display: inline-block; padding: 12px 24px; background: #3498db; color: white; text-decoration: none; border-radius: 4px; font-weight: bold; }
            .btn:hover { background: #2980b9; }
        </style>
    </head>
    <body>
        <div class="container">
            <h1>🤖 Intelligence Demo Platform</h1>
            <p>Multi-modal intelligence analysis with agentic AI and facial recognition capabilities</p>
            <a href="/chat/" class="btn">Start Chat</a>
            <a href="/sessions/ui/management" class="btn" style="margin-left: 10px;">Manage Sessions</a>
        </div>
    </body>
    </html>
    """

# Health check endpoint
@app.get("/health")
async def health_check():
    """Health check endpoint."""
    return {
        "status": "healthy",
        "service": "intelligence-demo",
        "version": "1.0.0"
    }

# System status endpoint
@app.get("/api/v1/status")
async def system_status(langgraph: LangGraphService = Depends(get_langgraph_service)):
    """Get system status including LangGraph service status."""
    try:
        status = await langgraph.get_system_status()
        return {
            "status": "operational",
            "langgraph": status,
            "mongodb": "connected",
            "timestamp": status.get("timestamp")
        }
    except Exception as e:
        return JSONResponse(
            status_code=503,
            content={
                "status": "error",
                "error": str(e),
                "timestamp": datetime.now().isoformat()
            }
        )

# WebSocket endpoint for real-time status updates
@app.websocket("/ws/status")
async def websocket_endpoint(websocket: WebSocket):
    """WebSocket endpoint for real-time agent status updates."""
    await manager.connect(websocket)
    try:
        while True:
            # Keep connection alive and receive incoming messages
            await websocket.receive_text()
            # Messages are handled via broadcast in the LangGraph service
    except WebSocketDisconnect:
        manager.disconnect(websocket)

# Error handlers
@app.exception_handler(404)
async def not_found_handler(request: Request, exc):
    """Custom 404 handler."""
    return JSONResponse(
        status_code=404,
        content={
            "error": "Page not found",
            "code": 404,
            "message": "The requested resource was not found"
        }
    )

@app.exception_handler(500)
async def internal_error_handler(request: Request, exc):
    """Custom 500 handler."""
    return JSONResponse(
        status_code=500,
        content={
            "error": "Internal server error",
            "code": 500,
            "message": "An unexpected error occurred"
        }
    )

if __name__ == "__main__":
    # Run the application
    uvicorn.run(
        "app.main:app",
        host="0.0.0.0",
        port=8000,
        reload=True,
        log_level="info"
    )
