#!/usr/bin/env python3
"""
Integration Tests for Intelligence Demo

Focused tests for core demo functionality and the 4 demo prompts.
"""

import pytest
import requests
import json
import time
from typing import Dict, List, Any

# Test configuration
BASE_URL = "http://localhost:8000"

class TestCoreDemoPrompts:
    """Integration tests for the 4 core demo prompts from DEMO_PROMPTS.md."""
    
    def test_demo_prompt_1_facial_recognition(self):
        """Test Demo Prompt 1: Who is the person in this image?"""
        print("\n=== Testing Demo Prompt 1: Facial Recognition ===")
        
        # Create test session
        session_response = requests.post(
            f"{BASE_URL}/sessions/",
            json={"title": "Demo Prompt 1 Test", "user_id": "demo_user"}
        )
        assert session_response.status_code == 200
        session_id = session_response.json()["id"]
        thread_id = session_response.json()["thread_id"]
        
        try:
            # Test facial recognition with reference image
            message = "Who is the person in this image? (images/reference_image.jpeg)"
            
            response = requests.post(
                f"{BASE_URL}/chat/message",
                json={
                    "message": message,
                    "session_id": session_id,
                    "thread_id": thread_id
                },
                timeout=60
            )
            
            assert response.status_code == 200
            result = response.json()
            
            # Verify response contains facial recognition results
            response_text = result["response"].lower()
            assert any([
                "identified:" in response_text,
                "confidence:" in response_text,
                "facial recognition" in response_text,
                "person" in response_text,
                "image" in response_text
            ]), f"Response should contain facial recognition results. Got: {result['response'][:200]}"
            
            print(f"✅ Demo Prompt 1 - Facial Recognition: {result['response'][:100]}...")
            
        finally:
            # Clean up session
            requests.delete(f"{BASE_URL}/sessions/{session_id}")
    
    def test_demo_prompt_2_persona_details(self):
        """Test Demo Prompt 2: What details do we have on him?"""
        print("\n=== Testing Demo Prompt 2: Persona Details ===")
        
        # Create test session
        session_response = requests.post(
            f"{BASE_URL}/sessions/",
            json={"title": "Demo Prompt 2 Test", "user_id": "demo_user"}
        )
        assert session_response.status_code == 200
        session_id = session_response.json()["id"]
        thread_id = session_response.json()["thread_id"]
        
        try:
            # Test persona details lookup
            message = "What details do we have on him?"
            
            response = requests.post(
                f"{BASE_URL}/chat/message",
                json={
                    "message": message,
                    "session_id": session_id,
                    "thread_id": thread_id
                },
                timeout=60
            )
            
            assert response.status_code == 200
            result = response.json()
            
            # Verify response contains persona details or asks for clarification
            response_text = result["response"].lower()
            assert any([
                "name:" in response_text,
                "role:" in response_text,
                "organization:" in response_text,
                "biography" in response_text,
                "details" in response_text,
                "persona" in response_text,
                "please provide" in response_text,
                "name or username" in response_text,
                "would like to look up" in response_text
            ]), f"Response should contain persona details or ask for clarification. Got: {result['response'][:200]}"
            
            print(f"✅ Demo Prompt 2 - Persona Details: {result['response'][:100]}...")
            
        finally:
            # Clean up session
            requests.delete(f"{BASE_URL}/sessions/{session_id}")
    
    def test_demo_prompt_3_incident_relationships(self):
        """Test Demo Prompt 3: Has he been involved with any suspicious incidents?"""
        print("\n=== Testing Demo Prompt 3: Incident Relationships ===")
        
        # Create test session
        session_response = requests.post(
            f"{BASE_URL}/sessions/",
            json={"title": "Demo Prompt 3 Test", "user_id": "demo_user"}
        )
        assert session_response.status_code == 200
        session_id = session_response.json()["id"]
        thread_id = session_response.json()["thread_id"]
        
        try:
            # Test incident relationship lookup
            message = "Has he been involved with any suspicious incidents?"
            
            response = requests.post(
                f"{BASE_URL}/chat/message",
                json={
                    "message": message,
                    "session_id": session_id,
                    "thread_id": thread_id
                },
                timeout=60
            )
            
            assert response.status_code == 200
            result = response.json()
            
            # Verify response contains incident information
            response_text = result["response"].lower()
            assert any([
                "incident" in response_text,
                "involved" in response_text,
                "suspicious" in response_text,
                "related" in response_text,
                "connection" in response_text,
                "no incidents" in response_text,
                "not involved" in response_text
            ]), f"Response should contain incident relationship information. Got: {result['response'][:200]}"
            
            print(f"✅ Demo Prompt 3 - Incident Relationships: {result['response'][:100]}...")
            
        finally:
            # Clean up session
            requests.delete(f"{BASE_URL}/sessions/{session_id}")
    
    def test_demo_prompt_4_geospatial_distance(self):
        """Test Demo Prompt 4: How far was the meeting from his home address?"""
        print("\n=== Testing Demo Prompt 4: Geospatial Distance ===")
        
        # Create test session
        session_response = requests.post(
            f"{BASE_URL}/sessions/",
            json={"title": "Demo Prompt 4 Test", "user_id": "demo_user"}
        )
        assert session_response.status_code == 200
        session_id = session_response.json()["id"]
        thread_id = session_response.json()["thread_id"]
        
        try:
            # Test geospatial distance calculation
            message = "How far was the meeting from his home address?"
            
            response = requests.post(
                f"{BASE_URL}/chat/message",
                json={
                    "message": message,
                    "session_id": session_id,
                    "thread_id": thread_id
                },
                timeout=60
            )
            
            assert response.status_code == 200
            result = response.json()
            
            # Verify response contains geospatial information
            response_text = result["response"].lower()
            assert any([
                "distance" in response_text,
                "km" in response_text,
                "kilometers" in response_text,
                "miles" in response_text,
                "location" in response_text,
                "address" in response_text,
                "coordinates" in response_text,
                "geospatial" in response_text
            ]), f"Response should contain geospatial distance information. Got: {result['response'][:200]}"
            
            print(f"✅ Demo Prompt 4 - Geospatial Distance: {result['response'][:100]}...")
            
        finally:
            # Clean up session
            requests.delete(f"{BASE_URL}/sessions/{session_id}")


class TestCoreFunctionality:
    """Essential functionality tests."""
    
    def test_server_health(self):
        """Test that the server is running and responding."""
        response = requests.get(f"{BASE_URL}/")
        assert response.status_code == 200
        assert "Intelligence Demo Platform" in response.text
    
    def test_chat_interface_accessible(self):
        """Test that the chat interface is accessible."""
        response = requests.get(f"{BASE_URL}/chat/")
        assert response.status_code == 200
        assert "Intelligence Agent Chat" in response.text
    
    def test_session_creation_and_deletion(self):
        """Test basic session management."""
        # Create session
        session_data = {"title": "Test Session"}
        response = requests.post(f"{BASE_URL}/sessions/", json=session_data)
        assert response.status_code == 200
        
        session = response.json()
        session_id = session["id"]
        
        try:
            # Verify session exists
            response = requests.get(f"{BASE_URL}/sessions/{session_id}")
            assert response.status_code == 200
            
            # Delete session
            response = requests.delete(f"{BASE_URL}/sessions/{session_id}")
            assert response.status_code == 200
            
            # Verify session is deleted
            response = requests.get(f"{BASE_URL}/sessions/{session_id}")
            assert response.status_code == 404
            
        except Exception as e:
            # Clean up on failure
            try:
                requests.delete(f"{BASE_URL}/sessions/{session_id}")
            except:
                pass
            raise e
    
    def test_message_processing(self):
        """Test basic message processing."""
        # Create session
        session_response = requests.post(
            f"{BASE_URL}/sessions/",
            json={"title": "Message Test", "user_id": "demo_user"}
        )
        assert session_response.status_code == 200
        session_id = session_response.json()["id"]
        thread_id = session_response.json()["thread_id"]
        
        try:
            # Send a simple message
            message_data = {
                "message": "Hello, this is a test message.",
                "session_id": session_id,
                "thread_id": thread_id
            }
            
            response = requests.post(f"{BASE_URL}/chat/message", json=message_data)
            assert response.status_code == 200
            
            result = response.json()
            assert "response" in result
            assert len(result["response"]) > 0
            
        finally:
            # Clean up
            requests.delete(f"{BASE_URL}/sessions/{session_id}")


if __name__ == "__main__":
    # Run tests with pytest
    pytest.main([__file__, "-v"])