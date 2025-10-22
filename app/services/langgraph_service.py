"""
LangGraph service with MongoDB Saver for checkpointing and session management.
"""

import os
import json
from typing import Dict, Any, Optional, List
from datetime import datetime
from motor.motor_asyncio import AsyncIOMotorDatabase

# LangGraph imports
from langgraph.checkpoint.mongodb import MongoDBSaver
from langgraph.graph import StateGraph
from langgraph.prebuilt import ToolNode, tools_condition
from langchain_core.messages import AIMessage, SystemMessage, ToolMessage
from langchain_core.tools import tool
from langchain_openai import ChatOpenAI
from langchain_ollama import ChatOllama

# Additional imports for facial recognition
import numpy as np
from deepface import DeepFace
from PIL import Image
import voyageai
from pymongo import MongoClient

class LangGraphService:
    """LangGraph service with MongoDB Saver for checkpointing."""
    
    def __init__(self, database: AsyncIOMotorDatabase, mongo_uri: str = None, mongo_db_name: str = None):
        self.database = database
        self.mongo_uri = mongo_uri or os.getenv("MONGODB_URI")
        self.mongo_db_name = mongo_db_name or os.getenv("MONGO_DB_NAME", "intelligence_demo")
        self.llm: Optional[ChatOpenAI] = None
        self.graph: Optional[StateGraph] = None
        self.checkpointer: Optional[MongoDBSaver] = None
        self.compiled_graph = None
        
        # Configuration
        self.use_ollama = os.getenv("USE_OLLAMA", "false").lower() == "true"
        self.ollama_model = os.getenv("OLLAMA_MODEL", "granite3.3:8b")
        self.ollama_base_url = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")
        
        if not self.use_ollama:
            self.openai_api_key = os.getenv("OPENAI_API_KEY")
            if not self.openai_api_key:
                raise ValueError("OPENAI_API_KEY environment variable is required")
        
        self.voyage_api_key = os.getenv("VOYAGE_API_KEY")
        if not self.voyage_api_key:
            print("⚠️ VOYAGE_API_KEY not set; hybrid_search vector leg will be unavailable.")
        self.voyage_client: Optional[voyageai.Client] = voyageai.Client(api_key=self.voyage_api_key) if self.voyage_api_key else None

        # Per-collection search configuration
        self.collection_search_config: Dict[str, Dict[str, Any]] = {
            "incidents": {
                "text_index": "incidents_text_index",
                "vector_index": "incidents_vector_index",
                "text_paths": ["title", "description", "investigation_notes", "tags"],
                "vector_path": "embedding_vector",
                "projection": {
                    "_id": 1, 
                    "title": 1, 
                    "description": 1, 
                    "severity": 1, 
                    "status": 1, 
                    "classification": 1, 
                    "threat_level": 1,
                    "investigation_notes": 1, 
                    "tags": 1,
                    "related_personas": 1,
                    "location_id": 1
                }
            },
            "personas": {
                "text_index": "personas_text_index",
                "vector_index": "personas_vector_index",
                "text_paths": ["name", "biography", "role", "organization"],
                "vector_path": "embedding_vector",
                "projection": {"_id": 1, "name": 1, "role": 1, "organization": 1}
            },
            "locations": {
                "text_index": "locations_text_index",
                "vector_index": "locations_vector_index",
                "text_paths": ["name", "description"],
                "vector_path": "embedding_vector",
                "projection": {"_id": 1, "name": 1}
            },
        }

    def run_hybrid_rankfusion_search(
        self,
        collection: str,
        query_text: str,
        alpha: float = 0.5,
        limit: int = 10
    ) -> List[Dict[str, Any]]:
        """
        Execute server-side hybrid search using $rankFusion over $search and $vectorSearch.
        Returns raw result documents with projected fields and fused score.
        """
        if not collection or collection not in self.collection_search_config:
            raise ValueError(
                f"Unsupported collection '{collection}'. Supported: {', '.join(self.collection_search_config.keys())}"
            )

        cfg = self.collection_search_config[collection]
        # Clamp alpha
        try:
            alpha_val = max(0.0, min(1.0, float(alpha)))
        except Exception:
            alpha_val = 0.5
        text_weight = round(1.0 - alpha_val, 6)
        vector_weight = round(alpha_val, 6)

        k = max(int(limit), 20)

        pipelines: Dict[str, List[Dict[str, Any]]] = {}

        # Text leg
        text_paths = cfg.get("text_paths", [])
        if text_paths and query_text:
            pipelines["search"] = [
                {
                    "$search": {
                        "index": cfg["text_index"],
                        "text": {"query": query_text, "path": text_paths}
                    }
                },
                {"$limit": k},
            ]

        # Vector leg
        vector_path = cfg.get("vector_path", "embedding_vector")
        query_vector: Optional[List[float]] = None
        if self.voyage_client is not None and vector_path and query_text:
            try:
                emb_resp = self.voyage_client.embed([query_text], model="voyage-3.5")
                if emb_resp and getattr(emb_resp, "embeddings", None):
                    query_vector = emb_resp.embeddings[0]
            except Exception as e:
                print(f"❌ Text embedding error: {e}")

        if query_vector is not None:
            pipelines["vector"] = [
                {
                    "$vectorSearch": {
                        "index": cfg["vector_index"],
                        "path": vector_path,
                        "queryVector": query_vector,
                        "numCandidates": 500,
                        "limit": k
                    }
                }
            ]

        mongodb_uri = os.getenv("MONGODB_URI")
        if not mongodb_uri:
            raise RuntimeError("MONGODB_URI not configured")

        client = MongoClient(mongodb_uri)
        db = client["intelligence_demo"]
        try:
            # If no legs are available
            if not pipelines:
                return []

            # Single leg only
            if len(pipelines) == 1:
                leg = next(iter(pipelines.keys()))
                pipeline = pipelines[leg] + [
                    {"$limit": int(limit)},
                    {"$project": {**cfg.get("projection", {}), "score": {"$meta": "searchScore"}}}
                ]
                return list(db[collection].aggregate(pipeline))

            # Rank fusion
            fusion_pipeline = [
                {
                    "$rankFusion": {
                        "input": {"pipelines": pipelines},
                        "combination": {"weights": {"vector": vector_weight, "search": text_weight}},
                        "scoreDetails": False
                    }
                },
                {"$limit": int(limit)},
                {"$project": {**cfg.get("projection", {}), "score": {"$meta": "searchScore"}}}
            ]
            return list(db[collection].aggregate(fusion_pipeline))
        finally:
            client.close()
    
    async def initialize(self):
        """Initialize the LangGraph service with MongoDB Saver."""
        try:
            print("🤖 Initializing LangGraph service...")
            
            # Initialize OpenAI LLM with system message and tools
            system_message = SystemMessage(content="""
You are an advanced intelligence analysis AI assistant specializing in national security investigations. 
Your role is to help analysts investigate incidents, trace entity connections, and analyze communication patterns.

Key capabilities:
- Facial recognition search for person identification
- Direct personal information lookup for specific individuals
- Hybrid search across all intelligence databases (text + semantic)
- Geospatial proximity search for location-based intelligence
- Intelligence analysis and threat assessment
- Information synthesis and reporting

Guidelines:
- Provide thorough, evidence-based analysis
- Ask clarifying questions when needed
- Maintain professional, analytical tone
- Focus on actionable intelligence insights
- Remember information shared in the conversation, including names, details, and context

TOOL USAGE GUIDELINES†:

1. FACIAL RECOGNITION: When someone asks you to identify a person from an image, photo, or mentions facial recognition, 
   ALWAYS use the facial_recognition_search tool. This tool can search the intelligence database for 
   similar faces and return potential matches with confidence scores.

2. PERSONAL INFORMATION LOOKUP: For specific personal details about known individuals, use the lookup_personal_information tool.
   This tool is ideal for queries like:
   - "What do we know about [Person Name]?"
   - "Look up information for [Person Name]"
   - "Find personal details for [Person Name]"
   - "Get me the details for [Person Name]"
   
   This tool performs direct database lookups and returns comprehensive personal information including:
   - Name, username, email, phone
   - Role, organization, department
   - Age, nationality, address
   - Biography and description
   - Additional metadata

3. INCIDENT ANALYSIS: For all incident-related queries, use search_incidents_hybrid. This includes:
   - General security incidents, breaches, or suspicious activities
   - Person-specific incident queries like:
     * "What incidents involve [Person Name]?"
     * "Show me all security incidents related to [Person Name]"
     * "Has [Person Name] been involved in any breaches?"
     * "Find all incidents for [Person Name]"
   
   The hybrid search will find incidents based on:
   - Incident titles and descriptions matching the search terms
   - Person names mentioned in incident data
   - Keywords related to security breaches and activities
   
   All incident results include location coordinates when available.

4. LOCATION INTELLIGENCE: For geographic queries, proximity searches, or location-based analysis, use search_locations_geospatial.

All search tools support hybrid search (combining text and semantic search) with adjustable bias parameters.
Use this knowledge and available tools to provide expert intelligence analysis support.
""")
            
            # Initialize LLM based on configuration
            if self.use_ollama:
                print(f"🤖 Using Ollama model: {self.ollama_model}")
                self.llm = ChatOllama(
                    model=self.ollama_model,
                    base_url=self.ollama_base_url,
                    temperature=0.1,
                    streaming=True
                )
            else:
                print("🤖 Using OpenAI model: gpt-4o-mini")
                self.llm = ChatOpenAI(
                    api_key=self.openai_api_key,
                    model="gpt-4o-mini",
                    temperature=0.1,
                    streaming=True
                )
            
            # Create LLM with system message
            self.llm_with_system = self.llm.bind(messages=[system_message])
            
            # Initialize tools
            self.tools = self._initialize_tools()
            self.llm_with_tools = self.llm_with_system.bind_tools(self.tools)
            
            # Initialize MongoDB Saver for checkpointing
            mongodb_uri = os.getenv("MONGODB_URI")
            if not mongodb_uri:
                raise ValueError("MONGODB_URI environment variable is required")
            
            # Use the correct MongoDB Saver initialization
            # Use the synchronous approach with proper client
            client = MongoClient(mongodb_uri)
            
            self.checkpointer = MongoDBSaver(
                client,
                "intelligence_demo"
            )
            
            # Create the agent graph
            await self._create_agent_graph()
            
            print("✅ LangGraph service initialized successfully")
            
        except Exception as e:
            print(f"❌ Failed to initialize LangGraph service: {e}")
            raise
    
    def get_model_info(self) -> str:
        """Get current model information for display."""
        if self.use_ollama:
            return f"Ollama {self.ollama_model}"
        else:
            return "OpenAI gpt-4o-mini"
    
    def _initialize_tools(self):
        """Initialize tools for the agent."""
        # Create a reference to self for use in the tool function
        service_instance = self
        
        @tool
        def facial_recognition_search(image_input: str, limit: int = 5) -> str:
            """
            Search for a person using facial recognition on an image.
            
            Use this tool when someone provides an image or photo and asks you to:
            - Identify a person in the image
            - Find someone based on their photograph  
            - Search for a person-of-interest using facial recognition
            - Match a face to known individuals in the database
            
            Args:
                image_input: Image file path or URL
                limit: Maximum number of results to return (default: 5)
                
            Returns:
                Clean, structured text response with identification results
            """
            try:
                result = service_instance._search_person_by_image(image_input, limit)
                
                # Return clean, structured response instead of raw JSON
                if not result.get("success", False):
                    return f"Facial recognition failed: {result.get('error', 'Unknown error')}"
                
                if result.get("total_matches", 0) == 0:
                    return "No matching faces found in the database."
                
                # Get the top match
                top_match = result.get("top_match", {})
                name = top_match.get("name", "Unknown")
                confidence = top_match.get("similarity_score", 0)
                confidence_percentage = round(confidence * 100, 1)
                
                # Format clean response
                response = f"IDENTIFIED: {name}\n"
                response += f"CONFIDENCE: {confidence_percentage}%\n"
                response += f"ASSESSMENT: {result.get('confidence_assessment', 'Unknown confidence level')}"
                
                return response
                
            except Exception as e:
                return f"Facial recognition tool error: {str(e)}"
        
        def _format_results(collection: str, results: List[Dict[str, Any]], vector_weight: float, text_weight: float) -> str:
            if not results:
                return "No results found."
            
            # Collection-specific formatting
            if collection == "incidents":
                return service_instance._format_incidents_results(results, vector_weight, text_weight)
            elif collection == "personas":
                return service_instance._format_personas_results(results, vector_weight, text_weight)
            elif collection == "locations":
                return service_instance._format_locations_results(results, vector_weight, text_weight)
            else:
                return service_instance._format_generic_results(results, vector_weight, text_weight)
        

        @tool
        def search_incidents_hybrid(query_text: str, alpha: float = 0.5, limit: int = 10) -> str:
            """Hybrid search incidents (title, description) using $rankFusion of text and vector search."""
            try:
                # Weights for header
                alpha_val = max(0.0, min(1.0, float(alpha)))
                text_weight = 1.0 - alpha_val
                results = service_instance.run_hybrid_rankfusion_search("incidents", query_text, alpha_val, limit)
                return _format_results("incidents", results, alpha_val, text_weight)
            except Exception as e:
                return f"Hybrid search error: {str(e)}"

        
        @tool
        def search_locations_geospatial(
            center_lat: float,
            center_lon: float,
            radius_km: float = 5.0,
            location_type: str = None,
            limit: int = 10
        ) -> str:
            """
            Search for locations within a specified radius using geospatial queries.
            
            Use this tool to find locations near a specific point, within a radius, or in a geographic area.
            Perfect for questions like:
            - "Find all government facilities within 10km of Parliament House"
            - "What locations are near this address?"
            - "Show me embassies within 5km of Sydney CBD"
            
            Args:
                center_lat: Center point latitude (e.g., -35.3081 for Canberra)
                center_lon: Center point longitude (e.g., 149.1245 for Canberra)
                radius_km: Search radius in kilometers (default: 5.0)
                location_type: Optional filter by location type (e.g., "government_facility", "embassy")
                limit: Maximum number of results (default: 10)
                
            Returns:
                Formatted list of locations within the specified radius with distances
            """
            try:
                results = service_instance._geospatial_search(center_lat, center_lon, radius_km, location_type, limit)
                return service_instance._format_geospatial_results(results, center_lat, center_lon, radius_km)
            except Exception as e:
                return f"Geospatial search error: {str(e)}"

        @tool
        def lookup_personal_information(username: str) -> str:
            """
            Look up personal information for a specific user by their username.
            
            Use this tool when someone asks for personal details about a specific person,
            such as:
            - "What do we know about John Smith?"
            - "Get me the details for Sarah Johnson"
            - "Look up information for Mike Wilson"
            - "Find personal details for [username]"
            
            Args:
                username: The username or name of the person to look up
                
            Returns:
                Personal information including name, biography, role, organization, and other details
            """
            try:
                # Use the service instance's MongoDB connection info
                from pymongo import MongoClient
                
                # Get MongoDB connection details from the service instance
                mongo_uri = service_instance.mongo_uri
                db_name = service_instance.mongo_db_name
                
                client = MongoClient(mongo_uri)
                db = client[db_name]
                
                # Search for exact name match first
                person = db.personas.find_one(
                    {"name": {"$regex": username, "$options": "i"}}
                )
                
                if not person:
                    # Try partial name match
                    person = db.personas.find_one(
                        {"$or": [
                            {"name": {"$regex": f".*{username}.*", "$options": "i"}},
                            {"username": {"$regex": f".*{username}.*", "$options": "i"}},
                            {"email": {"$regex": f".*{username}.*", "$options": "i"}}
                        ]}
                    )
                
                client.close()
                
                if not person:
                    return f"No personal information found for '{username}'. The person may not exist in the database."
                
                # Format the personal information
                lines = [f"👤 **PERSONAL INFORMATION FOR: {person.get('name', 'Unknown')}**"]
                lines.append("")
                
                # Basic information
                if person.get('name'):
                    lines.append(f"**Name:** {person['name']}")
                if person.get('username'):
                    lines.append(f"**Username:** {person['username']}")
                if person.get('email'):
                    lines.append(f"**Email:** {person['email']}")
                if person.get('phone'):
                    lines.append(f"**Phone:** {person['phone']}")
                
                lines.append("")
                
                # Professional information
                if person.get('role'):
                    lines.append(f"**Role:** {person['role']}")
                if person.get('organization'):
                    lines.append(f"**Organization:** {person['organization']}")
                if person.get('department'):
                    lines.append(f"**Department:** {person['department']}")
                
                lines.append("")
                
                # Personal details
                if person.get('age'):
                    lines.append(f"**Age:** {person['age']}")
                if person.get('nationality'):
                    lines.append(f"**Nationality:** {person['nationality']}")
                if person.get('address'):
                    lines.append(f"**Address:** {person['address']}")
                
                lines.append("")
                
                # Biography and description
                if person.get('biography'):
                    lines.append(f"**Biography:** {person['biography']}")
                if person.get('description'):
                    lines.append(f"**Description:** {person['description']}")
                
                lines.append("")
                
                # Additional metadata
                if person.get('persona_id'):
                    lines.append(f"**Persona ID:** {person['persona_id']}")
                if person.get('created_at'):
                    lines.append(f"**Record Created:** {person['created_at']}")
                
                return "\n".join(lines)
                
            except Exception as e:
                import traceback
                return f"Error looking up personal information for '{username}': {str(e)}\nTraceback: {traceback.format_exc()}"

        return [
            facial_recognition_search,
            search_incidents_hybrid,
            search_locations_geospatial,
            lookup_personal_information,
        ]
    
    def _format_incidents_results(self, results: List[Dict[str, Any]], vector_weight: float, text_weight: float) -> str:
        """Format incident search results with detailed information."""
        if not results:
            return "No security incidents found."
        
        # Collect all unique location_ids for efficient lookup
        location_ids = [doc.get("location_id") for doc in results if doc.get("location_id")]
        location_ids = [lid for lid in location_ids if lid is not None]
        
        # Single lookup for all locations to avoid multiple database queries
        locations_cache = {}
        if location_ids:
            try:
                from pymongo import MongoClient
                mongodb_uri = os.getenv("MONGODB_URI")
                if mongodb_uri:
                    client = MongoClient(mongodb_uri)
                    db = client["intelligence_demo"]
                    location_docs = db.locations.find(
                        {"_id": {"$in": location_ids}},
                        {"_id": 1, "latitude": 1, "longitude": 1, "name": 1}
                    )
                    locations_cache = {loc["_id"]: loc for loc in location_docs}
                    client.close()
            except Exception as e:
                print(f"Warning: Could not lookup location coordinates: {e}")
                # Continue without coordinates if lookup fails
        
        lines = [f"🔍 **SECURITY INCIDENTS** (hybrid search: vector={round(vector_weight, 3)}, text={round(text_weight, 3)})"]
        lines.append("")
        
        for i, doc in enumerate(results, 1):
            title = doc.get("title", "Untitled Incident")
            description = doc.get("description", "No description available")
            severity = doc.get("severity", doc.get("threat_level", "Unknown"))
            status = doc.get("status", "Unknown")
            classification = doc.get("classification", "Unclassified")
            score = round(float(doc.get("score", 0.0)), 3)
            investigation_notes = doc.get("investigation_notes", "")
            tags = doc.get("tags", [])
            location_id = doc.get("location_id")
            
            lines.append(f"**{i}. {title}**")
            lines.append(f"   • **Severity:** {severity}")
            lines.append(f"   • **Status:** {status}")
            lines.append(f"   • **Classification:** {classification}")
            lines.append(f"   • **Description:** {description[:200]}{'...' if len(description) > 200 else ''}")
            
            # Add location coordinates if available
            if location_id and location_id in locations_cache:
                location_data = locations_cache[location_id]
                location_name = location_data.get("name", "Unknown Location")
                latitude = location_data.get("latitude")
                longitude = location_data.get("longitude")
                if latitude is not None and longitude is not None:
                    lines.append(f"   • **Location:** {location_name} ({latitude:.4f}, {longitude:.4f})")
                else:
                    lines.append(f"   • **Location:** {location_name}")
            
            if investigation_notes:
                lines.append(f"   • **Operational Response:** {investigation_notes[:300]}{'...' if len(investigation_notes) > 300 else ''}")
            
            if tags:
                lines.append(f"   • **Tags:** {', '.join(tags[:5])}{'...' if len(tags) > 5 else ''}")
            
            lines.append(f"   • **Relevance Score:** {score}")
            lines.append("")
        
        return "\n".join(lines)
    
    def _format_personas_results(self, results: List[Dict[str, Any]], vector_weight: float, text_weight: float) -> str:
        """Format persona search results with detailed information."""
        if not results:
            return "No persons of interest found."
        
        lines = [f"👤 **PERSONS OF INTEREST** (hybrid search: vector={round(vector_weight, 3)}, text={round(text_weight, 3)})"]
        lines.append("")
        
        for i, doc in enumerate(results, 1):
            name = doc.get("name", "Unknown Person")
            role = doc.get("role", "Unknown Role")
            organization = doc.get("organization", "Unknown Organization")
            nationality = doc.get("nationality", "Unknown")
            score = round(float(doc.get("score", 0.0)), 3)
            
            lines.append(f"**{i}. {name}**")
            lines.append(f"   • **Role:** {role}")
            lines.append(f"   • **Organization:** {organization}")
            lines.append(f"   • **Nationality:** {nationality}")
            lines.append(f"   • **Relevance Score:** {score}")
            lines.append("")
        
        return "\n".join(lines)
    
    
    
    def _format_locations_results(self, results: List[Dict[str, Any]], vector_weight: float, text_weight: float) -> str:
        """Format location search results with detailed information."""
        if not results:
            return "No locations found."
        
        lines = [f"📍 **LOCATIONS** (hybrid search: vector={round(vector_weight, 3)}, text={round(text_weight, 3)})"]
        lines.append("")
        
        for i, doc in enumerate(results, 1):
            name = doc.get("name", "Unknown Location")
            description = doc.get("description", "No description available")
            location_type = doc.get("location_type", "Unknown Type")
            score = round(float(doc.get("score", 0.0)), 3)
            
            lines.append(f"**{i}. {name}**")
            lines.append(f"   • **Type:** {location_type}")
            lines.append(f"   • **Description:** {description[:150]}{'...' if len(description) > 150 else ''}")
            lines.append(f"   • **Relevance Score:** {score}")
            lines.append("")
        
        return "\n".join(lines)
    
    
    def _geospatial_search(self, center_lat: float, center_lon: float, radius_km: float, location_type: str = None, limit: int = 10) -> List[Dict[str, Any]]:
        """
        Perform geospatial search using MongoDB $geoNear aggregation.
        
        Args:
            center_lat: Center point latitude
            center_lon: Center point longitude
            radius_km: Search radius in kilometers
            location_type: Optional filter by location type
            limit: Maximum number of results
            
        Returns:
            List of locations with distance information
        """
        try:
            # Convert radius from km to meters for MongoDB
            radius_meters = radius_km * 1000
            
            # Build aggregation pipeline
            pipeline = [
                {
                    "$geoNear": {
                        "near": {
                            "type": "Point",
                            "coordinates": [center_lon, center_lat]  # GeoJSON uses [lon, lat]
                        },
                        "distanceField": "distance_meters",
                        "maxDistance": radius_meters,
                        "spherical": True,
                        "key": "location"
                    }
                }
            ]
            
            # Add location type filter if specified
            if location_type:
                pipeline.append({
                    "$match": {"location_type": location_type}
                })
            
            # Limit results
            pipeline.append({"$limit": limit})
            
            # Project relevant fields
            pipeline.append({
                "$project": {
                    "_id": 1,
                    "name": 1,
                    "location_type": 1,
                    "description": 1,
                    "address": 1,
                    "city": 1,
                    "latitude": 1,
                    "longitude": 1,
                    "security_level": 1,
                    "distance_meters": 1,
                    "distance_km": {"$divide": ["$distance_meters", 1000]}
                }
            })
            
            # Execute the aggregation using synchronous client
            mongodb_uri = os.getenv("MONGODB_URI")
            client = MongoClient(mongodb_uri)
            db = client["intelligence_demo"]
            results = list(db.locations.aggregate(pipeline))
            client.close()
            
            return results
            
        except Exception as e:
            print(f"❌ Error in geospatial search: {str(e)}")
            return []
    
    def _format_geospatial_results(self, results: List[Dict[str, Any]], center_lat: float, center_lon: float, radius_km: float) -> str:
        """Format geospatial search results with distance information."""
        if not results:
            return f"No locations found within {radius_km}km of coordinates ({center_lat}, {center_lon})."
        
        lines = [f"📍 **GEOSPATIAL SEARCH** (within {radius_km}km of {center_lat:.4f}, {center_lon:.4f})"]
        lines.append("")
        lines.append(f"Found {len(results)} location(s):")
        lines.append("")
        
        for i, doc in enumerate(results, 1):
            name = doc.get("name", "Unknown Location")
            location_type = doc.get("location_type", "unknown")
            description = doc.get("description", "No description")
            address = doc.get("address", "No address")
            city = doc.get("city", "Unknown City")
            security_level = doc.get("security_level", "public")
            distance_km = round(float(doc.get("distance_km", 0.0)), 2)
            
            lines.append(f"**{i}. {name}** ({distance_km}km away)")
            lines.append(f"   • **Type:** {location_type}")
            lines.append(f"   • **City:** {city}")
            lines.append(f"   • **Security Level:** {security_level}")
            lines.append(f"   • **Address:** {address}")
            lines.append(f"   • **Description:** {description[:150]}{'...' if len(description) > 150 else ''}")
            lines.append("")
        
        return "\n".join(lines)
    
    def _format_generic_results(self, results: List[Dict[str, Any]], vector_weight: float, text_weight: float) -> str:
        """Format generic search results."""
        if not results:
            return "No results found."
        
        lines = [f"**SEARCH RESULTS** (hybrid: vector={round(vector_weight, 3)}, text={round(text_weight, 3)})"]
        lines.append("")
        
        for i, doc in enumerate(results, 1):
            title = (
                doc.get("title")
                or doc.get("name")
                or doc.get("subject")
                or doc.get("summary")
                or doc.get("description")
                or "(no title)"
            )
            score = round(float(doc.get("score", 0.0)), 3)
            lines.append(f"**{i}. {title}** (Score: {score})")
        
        return "\n".join(lines)
    
    def _extract_facial_embedding(self, image_input: str) -> Optional[List[float]]:
        """Extract facial embedding from an image file path."""
        try:
            print(f"📸 Processing image for facial recognition: {image_input}")
            
            # Load image from file path
            if not os.path.exists(image_input):
                raise FileNotFoundError(f"Image file not found: {image_input}")
            
            image = Image.open(image_input)
            
            # Convert to RGB if necessary
            if image.mode != 'RGB':
                image = image.convert('RGB')
            
            # Convert to numpy array
            img_array = np.array(image)
            
            # Extract facial embedding using DeepFace
            embedding = DeepFace.represent(
                img_path=img_array,
                model_name="Facenet512",
                enforce_detection=False  # Don't fail if no face detected
            )
            
            # Extract the embedding vector
            embedding_vector = embedding[0]['embedding']
            
            print(f"✅ Extracted facial embedding (dimensions: {len(embedding_vector)})")
            return embedding_vector
            
        except Exception as e:
            print(f"❌ Error extracting embedding from image: {str(e)}")
            return None
    
    def _search_similar_faces(self, query_embedding: List[float], limit: int = 5) -> List[Dict[str, Any]]:
        """Search for similar faces using MongoDB Atlas Vector Search."""
        try:
            print(f"🔍 Searching for similar faces using Atlas Vector Search...")
            
            # Create Atlas Vector Search aggregation pipeline
            pipeline = [
                {
                    "$vectorSearch": {
                        "index": "personas_facial_embeddings_index",
                        "path": "facial_embedding",
                        "queryVector": query_embedding,
                        "numCandidates": 50,
                        "limit": limit
                    }
                },
                {
                    "$project": {
                        "_id": 1,
                        "name": 1,
                        "role": 1,
                        "organization": 1,
                        "profile_photo_url": 1,
                        "aliases": 1,
                        "nationality": 1,
                        "age_range": 1,
                        "threat_level": 1,
                        "last_known_location": 1,
                        "vector_search_score": {"$meta": "vectorSearchScore"}
                    }
                }
            ]
            
            # Execute the aggregation pipeline using existing database connection
            # Use the same MongoDB client that was created for MongoDB Saver
            from pymongo import MongoClient
            import os
            mongodb_uri = os.getenv("MONGODB_URI")
            sync_client = MongoClient(mongodb_uri)
            sync_db = sync_client["intelligence_demo"]
            results = list(sync_db.personas.aggregate(pipeline))
            sync_client.close()
            
            print(f"📊 Found {len(results)} similar faces using Atlas Vector Search")
            
            # Format results with detailed information
            similarities = []
            for result in results:
                similarities.append({
                    "persona_id": str(result["_id"]),
                    "name": result["name"],
                    "role": result.get("role", "Unknown"),
                    "organization": result.get("organization", "Unknown"),
                    "aliases": result.get("aliases", []),
                    "nationality": result.get("nationality", "Unknown"),
                    "age_range": result.get("age_range", "Unknown"),
                    "threat_level": result.get("threat_level", "Unknown"),
                    "last_known_location": result.get("last_known_location", "Unknown"),
                    "profile_photo_url": result.get("profile_photo_url"),
                    "similarity_score": result["vector_search_score"],
                    "confidence_percentage": round(result["vector_search_score"] * 100, 1)
                })
            
            return similarities
            
        except Exception as e:
            print(f"❌ Error with Atlas Vector Search: {str(e)}")
            raise e
    
    def _assess_confidence(self, similarity_score: float) -> str:
        """Assess confidence level based on similarity score."""
        if similarity_score > 0.8:
            return "HIGH"
        elif similarity_score > 0.6:
            return "MEDIUM"
        elif similarity_score > 0.4:
            return "LOW"
        else:
            return "VERY_LOW"
    
    def _get_confidence_explanation(self, confidence_level: str) -> str:
        """Get explanation for confidence level."""
        explanations = {
            "HIGH": "Very likely match (>80% similarity) - High confidence identification",
            "MEDIUM": "Possible match (60-80% similarity) - Moderate confidence, requires verification",
            "LOW": "Weak match (40-60% similarity) - Low confidence, likely not the same person",
            "VERY_LOW": "Very unlikely match (<40% similarity) - Very low confidence, probably different person"
        }
        return explanations.get(confidence_level, "Unknown confidence level")
    
    def _search_person_by_image(self, image_input: str, limit: int = 5) -> Dict[str, Any]:
        """Search for a person using facial recognition on an image."""
        try:
            print(f"🔍 Starting facial recognition search...")
            
            # Extract facial embedding from image
            query_embedding = self._extract_facial_embedding(image_input)
            if query_embedding is None:
                return {
                    "success": False,
                    "error": "Failed to extract facial embedding from image",
                    "results": []
                }
            
            # Search for similar faces
            results = self._search_similar_faces(query_embedding, limit=limit)
            
            # Analyze results and provide confidence assessment
            if not results:
                return {
                    "success": True,
                    "message": "No similar faces found in the database",
                    "results": [],
                    "total_matches": 0
                }
            
            # Determine confidence level of top match
            top_match = results[0]
            confidence_level = self._assess_confidence(top_match["similarity_score"])
            
            # Format response
            response = {
                "success": True,
                "message": f"Facial recognition search completed. Found {len(results)} potential matches.",
                "results": results,
                "total_matches": len(results),
                "top_match": {
                    "name": top_match["name"],
                    "confidence": confidence_level,
                    "similarity_score": top_match["similarity_score"]
                },
                "confidence_assessment": self._get_confidence_explanation(confidence_level)
            }
            
            return response
            
        except Exception as e:
            print(f"❌ Error in facial recognition search: {str(e)}")
            return {
                "success": False,
                "error": f"Facial recognition search failed: {str(e)}",
                "results": []
            }
    
    async def _create_agent_graph(self):
        """Create the LangGraph agent with MongoDB Saver checkpointing."""
        
        # Import MessagesState at the beginning of the method
        from langgraph.graph import MessagesState
        
        def agent_node(state: MessagesState):
            """Main agent node that processes user input."""
            # Follow the official LangGraph pattern for MessagesState
            # Use LLM with tools and system message
            response = self.llm_with_tools.invoke(state["messages"])
            
            # Return the response - MessagesState will handle state management with MongoDB Saver
            return {"messages": response}
        
        # Create the state graph with MessagesState (proper LangGraph pattern)
        self.graph = StateGraph(MessagesState)
        
        # Add nodes
        self.graph.add_node("agent", agent_node)
        self.graph.add_node("tools", ToolNode(self.tools))
        
        # Add edges
        self.graph.set_entry_point("agent")
        self.graph.add_conditional_edges(
            "agent",
            tools_condition,
        )
        self.graph.add_edge("tools", "agent")
        
        # Compile the graph with MongoDB Saver checkpointing
        self.compiled_graph = self.graph.compile(
            checkpointer=self.checkpointer
        )
        
        print("✅ Agent graph created with MongoDB Saver checkpointing")
    
    async def process_message(
        self, 
        message: str, 
        session_id: str, 
        user_id: str = "default_user",
        thread_id: str = None
    ) -> Dict[str, Any]:
        """Process a user message and return agent response."""
        try:
            if not self.compiled_graph:
                raise RuntimeError("LangGraph service not initialized")
            
            # Create thread configuration - let MongoDB Saver handle state management
            config = {
                "configurable": {
                    "thread_id": thread_id or f"session_{session_id}"
                }
            }
            
            # Get the state before processing to track new messages
            initial_state = self.compiled_graph.get_state(config)
            initial_message_count = len(initial_state.values.get("messages", [])) if initial_state and initial_state.values else 0
            
            # Use the correct MongoDB Saver pattern from official documentation
            # Use stream with stream_mode="values" for proper state management
            result = None
            async for chunk in self.compiled_graph.astream(
                {"messages": [{"role": "user", "content": message}]},
                config,
                stream_mode="values"
            ):
                result = chunk
            
            # Extract the last AI message
            ai_messages = [msg for msg in result["messages"] if isinstance(msg, AIMessage)]
            last_ai_message = ai_messages[-1] if ai_messages else None
            
            # Send WebSocket updates only if tools are actually used in this specific response
            try:
                import app.main
                manager = app.main.manager
                
                # Only get tool messages that were added in this specific query
                # by comparing message count before and after
                current_message_count = len(result["messages"])
                new_messages = result["messages"][initial_message_count:] if current_message_count > initial_message_count else []
                
                # Check if tools were used in this specific response by looking for NEW ToolMessage objects only
                tool_messages = [msg for msg in new_messages if isinstance(msg, ToolMessage)]
                current_tool_calls = []
                
                if tool_messages:
                    # Create tool call entries for WebSocket updates
                    # Also need to find the corresponding AIMessage with tool calls to get accurate tool names
                    # Only look at NEW AIMessages that were added in this query
                    ai_messages_with_tools = [
                        msg for msg in new_messages 
                        if isinstance(msg, AIMessage) and hasattr(msg, 'tool_calls') and msg.tool_calls
                    ]
                    
                    # Create a mapping of tool call IDs to tool names
                    tool_call_id_to_name = {}
                    for ai_msg in ai_messages_with_tools:
                        for tool_call in ai_msg.tool_calls:
                            if 'id' in tool_call and 'name' in tool_call:
                                tool_call_id_to_name[tool_call['id']] = tool_call['name']
                    
                    for tool_msg in tool_messages:
                        # Extract tool name from the tool message
                        tool_name = "unknown_tool"  # Default fallback
                        
                        # First, try to get the tool name from the tool_call_id mapping
                        if hasattr(tool_msg, 'tool_call_id') and tool_msg.tool_call_id in tool_call_id_to_name:
                            tool_name = tool_call_id_to_name[tool_msg.tool_call_id]
                        # Try other attributes
                        elif hasattr(tool_msg, 'name') and tool_msg.name:
                            tool_name = tool_msg.name
                        
                        # Only add if we have a valid tool name (not the fallback)
                        if tool_name != "unknown_tool":
                            current_tool_calls.append({
                                "name": tool_name,
                                "args": {"result": "Tool executed successfully"},
                                "result": tool_msg.content[:100] if hasattr(tool_msg, 'content') else "Tool executed"
                            })
                
                # Only send WebSocket updates if tools were actually used in this specific response
                if current_tool_calls:
                    # Send agent activity update
                    await manager.broadcast(json.dumps({
                        "type": "agent_activity",
                        "message": "Agent is processing your message...",
                        "status": "info"
                    }))
                    
                    # Send tool call updates for current processing only
                    for tool_call in current_tool_calls:
                        tool_name = tool_call.get("name", "unknown_tool")
                        tool_args = tool_call.get("args", {})
                        
                        # Send tool call WebSocket update
                        await manager.broadcast(json.dumps({
                            "type": "tool_call",
                            "tool_name": tool_name,
                            "parameters": str(tool_args),
                            "result": f"Executed {tool_name} successfully"
                        }))
                        
                        # Send MongoDB operation update
                        await manager.broadcast(json.dumps({
                            "type": "mongodb_operation",
                            "operation": tool_name.replace("_", " ").title(),
                            "collection": "embeddings" if "embeddings" in tool_name else "faces",
                            "details": f"Executed {tool_name} with parameters: {str(tool_args)}"
                        }))
                    
                    # Send completion update
                    await manager.broadcast(json.dumps({
                        "type": "agent_activity",
                        "message": "Response generated successfully",
                        "status": "success"
                    }))
                
            except Exception as e:
                print(f"Warning: Could not send WebSocket updates: {e}")
            
            response_data = {
                "response": last_ai_message.content if last_ai_message else "No response generated",
                "session_id": session_id,
                "thread_id": config["configurable"]["thread_id"],
                "timestamp": datetime.now().isoformat(),
                "message_count": len(result["messages"])
            }
            
            print(f"✅ Message processed successfully for session: {session_id}")
            return response_data
            
        except Exception as e:
            print(f"❌ Error processing message: {e}")
            raise
    
    async def get_conversation_history(
        self, 
        session_id: str, 
        thread_id: str = None
    ) -> List[Dict[str, Any]]:
        """Get conversation history for a session."""
        try:
            if not self.compiled_graph:
                raise RuntimeError("LangGraph service not initialized")
            
            config = {
                "configurable": {
                    "thread_id": thread_id or f"session_{session_id}"
                }
            }
            
            # Get the current state from checkpoint using get_state
            state = self.compiled_graph.get_state(config)
            
            if not state or not state.values:
                return []
            
            # Extract messages from state
            messages = []
            all_messages = state.values.get("messages", [])
            
            for msg in all_messages:
                if hasattr(msg, 'content'):
                    messages.append({
                        "type": msg.__class__.__name__,
                        "content": msg.content,
                        "timestamp": getattr(msg, 'timestamp', None)
                    })
            
            return messages
            
        except Exception as e:
            print(f"❌ Error getting conversation history: {e}")
            return []
    
    async def get_conversation_traces(self, limit: int = 50) -> List[Dict[str, Any]]:
        """Get conversation traces with tool usage for evaluation."""
        try:
            if not self.checkpointer:
                return []
            
            # Access the MongoDB collection used by the checkpointer
            from pymongo import MongoClient
            mongodb_uri = os.getenv("MONGODB_URI", self.mongo_uri)
            if not mongodb_uri:
                return []
            
            client = MongoClient(mongodb_uri)
            db = client[self.mongo_db_name or "intelligence_demo"]
            
            # Find checkpoints/threads
            checkpoints_collection = db.get_collection("checkpoints")
            threads_collection = db.get_collection("threads")
            
            traces = []
            
            # Get recent threads
            recent_threads = threads_collection.find().sort("updated_at", -1).limit(limit)
            
            for thread in recent_threads:
                thread_id = thread.get("thread_id")
                session_id = thread.get("app_metadata", {}).get("session_id", "unknown")
                
                # Get the latest checkpoint for this thread
                latest_checkpoint = checkpoints_collection.find_one(
                    {"thread_id": thread_id},
                    sort=[("created_at", -1)]
                )
                
                if not latest_checkpoint:
                    continue
                
                # Extract messages and tool calls from checkpoint
                messages = []
                tool_calls = []
                
                state = latest_checkpoint.get("checkpoint", {}).get("channel_values", {})
                all_messages = state.get("messages", [])
                
                for msg in all_messages:
                    if hasattr(msg, 'content') or isinstance(msg, dict):
                        msg_content = msg.content if hasattr(msg, 'content') else msg.get('content', '')
                        msg_type = msg.__class__.__name__ if hasattr(msg, '__class__') else msg.get('type', 'Unknown')
                        
                        messages.append({
                            "type": msg_type,
                            "content": str(msg_content),
                            "timestamp": getattr(msg, 'timestamp', latest_checkpoint.get('created_at'))
                        })
                        
                        # Extract tool calls if it's an AI message with tool calls
                        if hasattr(msg, 'tool_calls') and msg.tool_calls:
                            for tool_call in msg.tool_calls:
                                tool_calls.append({
                                    "name": tool_call.get('name', 'unknown'),
                                    "args": tool_call.get('args', {}),
                                    "result": "Tool executed"
                                })
                        elif isinstance(msg, dict) and msg.get('type') == 'AIMessage':
                            tool_calls_raw = msg.get('tool_calls', [])
                            for tool_call in tool_calls_raw:
                                tool_calls.append({
                                    "name": tool_call.get('name', 'unknown'),
                                    "args": tool_call.get('args', {}),
                                    "result": "Tool executed"
                                })
                
                # Get model info
                model_info = {
                    "model": "Granite 3.3b" if self.use_ollama else "GPT-4o-mini",
                    "provider": "ollama" if self.use_ollama else "openai"
                }
                
                traces.append({
                    "session_id": session_id,
                    "thread_id": thread_id,
                    "timestamp": latest_checkpoint.get('created_at', datetime.now()).isoformat(),
                    "messages": messages,
                    "tool_calls": tool_calls,
                    "model_info": model_info
                })
            
            client.close()
            return traces
            
        except Exception as e:
            print(f"❌ Error getting conversation traces: {e}")
            return []
    
    async def get_tool_usage_stats(self) -> Dict[str, Any]:
        """Get tool usage statistics from conversation traces."""
        try:
            traces = await self.get_conversation_traces(limit=200)
            
            tool_usage_stats = {}
            total_tool_calls = 0
            
            for trace in traces:
                for tool_call in trace.get("tool_calls", []):
                    tool_name = tool_call.get("name", "unknown")
                    tool_usage_stats[tool_name] = tool_usage_stats.get(tool_name, 0) + 1
                    total_tool_calls += 1
            
            return {
                "tool_usage_stats": tool_usage_stats,
                "total_tool_calls": total_tool_calls,
                "total_sessions": len(set(trace["session_id"] for trace in traces))
            }
            
        except Exception as e:
            print(f"❌ Error getting tool usage stats: {e}")
            return {"tool_usage_stats": {}, "total_tool_calls": 0, "total_sessions": 0}

    async def get_system_status(self) -> Dict[str, Any]:
        """Get system status information."""
        return {
            "status": "operational",
            "llm_configured": self.llm is not None,
            "graph_compiled": self.compiled_graph is not None,
            "checkpointer_configured": self.checkpointer is not None,
            "timestamp": datetime.now().isoformat()
        }
    
    async def cleanup(self):
        """Cleanup resources."""
        print("🛑 Cleaning up LangGraph service...")
        # Add any cleanup logic here if needed
        print("✅ LangGraph service cleanup complete")
