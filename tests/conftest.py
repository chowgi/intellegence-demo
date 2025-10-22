"""
Pytest configuration for Intelligence Demo tests.
"""

import pytest
import pytest_asyncio
import asyncio
import os
from dotenv import load_dotenv

# Load environment variables for testing
load_dotenv()

# Configure pytest-asyncio
pytest_asyncio_mode = "auto"

@pytest.fixture
def test_session_config():
    """Test session configuration."""
    return {
        "session_id": "test_session_unit",
        "thread_id": "session_test_unit",
        "user_id": "test_user"
    }

@pytest.fixture
def mock_image_path():
    """Mock image path for testing."""
    return "uploads/test_image.png"

@pytest.fixture
def mock_facial_search_results():
    """Mock facial search results for testing."""
    return {
        "success": True,
        "message": "Facial recognition search completed. Found 5 potential matches.",
        "matches": [
            {"name": "John Doe", "similarity": 0.95},
            {"name": "Jane Smith", "similarity": 0.87},
            {"name": "Bob Johnson", "similarity": 0.82},
            {"name": "Alice Brown", "similarity": 0.79},
            {"name": "Charlie Wilson", "similarity": 0.75}
        ]
    }

@pytest.fixture
def test_conversation_flow():
    """Test conversation flow based on real session data."""
    return [
        {
            "step": 1,
            "user_message": "Hi, my name is Ben! I like vibe coding, the color green, and my dog, Daisy.",
            "expected_memory": {
                "name": "Ben",
                "hobby": "vibe coding", 
                "color": "green",
                "pet": "Daisy"
            },
            "test_type": "memory_storage"
        },
        {
            "step": 2,
            "user_message": "Please identify the person in the image at uploads/test_image.png. identify who this person is.",
            "expected_tool_call": "search_similar_faces",
            "test_type": "tool_calling"
        },
        {
            "step": 3,
            "user_message": "What is my favorite colour?",
            "expected_response_contains": "green",
            "test_type": "memory_retrieval"
        },
        {
            "step": 4,
            "user_message": "What is my dogs name?",
            "expected_response_contains": "Daisy",
            "test_type": "memory_retrieval"
        },
        {
            "step": 5,
            "user_message": "what do I like doing?",
            "expected_response_contains": "vibe coding",
            "test_type": "memory_retrieval"
        },
        {
            "step": 6,
            "user_message": "Please identify the person in the image at uploads/test_image2.png. do you recognize this person?",
            "expected_tool_call": "search_similar_faces",
            "test_type": "tool_calling"
        }
    ]

@pytest.fixture
def environment_check():
    """Check if required environment variables are set for testing."""
    required_vars = ["MONGODB_URI", "OPENAI_API_KEY", "VOYAGE_API_KEY"]
    missing_vars = []
    
    for var in required_vars:
        if not os.getenv(var):
            missing_vars.append(var)
    
    if missing_vars:
        pytest.skip(f"Missing required environment variables: {missing_vars}")
    
    return True
