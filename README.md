# Intelligence Demo Platform

A sophisticated intelligence analysis platform demonstrating agentic AI capabilities with multi-modal search, facial recognition, and relationship mapping. The system showcases how AI agents can analyze security scenarios using MongoDB Atlas Vector Search and LangGraph.

## What We're Demoing

This platform demonstrates four key capabilities through a realistic intelligence analysis workflow:

### 1. **Facial Recognition & Identity Resolution**
- Upload an image and identify the person using facial embeddings
- MongoDB Atlas Vector Search with `voyage-multimodal-3` embeddings
- Cross-reference with persona database for identity confirmation

### 2. **Intelligence Data Retrieval**
- Query comprehensive persona profiles and background information
- MongoDB document lookup with field projection and filtering
- Structured data presentation for intelligence analysis

### 3. **Incident Correlation & Pattern Analysis**
- Cross-collection analysis linking personas to suspicious incidents
- Relationship mapping between entities and security events
- MongoDB aggregation pipelines for complex queries

### 4. **Geospatial Intelligence**
- Calculate distances between locations and events
- Geographic analysis using MongoDB spatial queries
- Location-based threat assessment and proximity analysis

## Demo Prompts

Use these specific prompts to demonstrate the platform's capabilities:

### 1. **Who is the person in this image (/images/reference_image.jpg)**
*MongoDB: Facial embeddings stored in `personas` collection, vector search using Atlas Vector Search*

### 2. **What details do we have on him?**
*MongoDB: Persona data retrieval from `personas` collection, document lookup and projection*

### 3. **Has he been involved with any suspicious incidents?**
*MongoDB: Cross-collection joins between `personas` and `incidents` collections, relationship mapping*

### 4. **How far was the meeting from his home address?**
*MongoDB: Geographic queries on `locations` collection, spatial data analysis and distance calculations*

## Key Features

- **Multi-Modal Semantic Search**: Vector search across incidents, personas, and locations using MongoDB Atlas
- **Facial Recognition**: DeepFace integration with Voyage AI multimodal embeddings
- **Entity Resolution**: Automatic relationship mapping between personas, incidents, and locations
- **Persistent Memory**: Session-based conversation history with LangGraph checkpoints
- **Real-time Analysis**: Live agent reasoning with step-by-step transparency

## What Makes This Demo Special

This platform showcases cutting-edge AI capabilities in a realistic intelligence analysis context:

- **MongoDB Atlas Vector Search**: Demonstrates enterprise-grade vector search at scale
- **LangGraph Agent Framework**: Shows how to build sophisticated AI agents with memory and tool use
- **Multi-Modal AI**: Combines text and image understanding for comprehensive analysis
- **Real-World Data**: Uses realistic intelligence scenarios with proper data relationships
- **Production-Ready**: Built with FastAPI, proper error handling, and scalable architecture

## Tech Stack

- **Backend**: Python 3.9+, FastAPI
- **Database**: MongoDB Atlas with Vector Search
- **AI/ML**: OpenAI API, Voyage AI API, LangGraph
- **Embeddings**: `voyage-context-3` (text), `voyage-multimodal-3` (multimodal)
- **Environment**: `uv` for dependency management

## Quick Start

### 1. Environment Setup

```bash
# Clone the repository
cd intelligence-demo

# Install dependencies using UV (recommended)
uv sync

# Or install with development dependencies
uv sync --extra dev
```

### 2. Configuration

Copy the environment template and configure your API keys:

```bash
cp env.template .env
```

Edit `.env` file with your credentials:
- `MONGODB_URI`: Your MongoDB Atlas connection string
- `OPENAI_API_KEY`: Your OpenAI API key
- `VOYAGE_API_KEY`: Your Voyage AI API key

### 3. Database Setup

Initialize the MongoDB database and collections:

```bash
python setup/setup_agent_database.py
```

This will:
- Create collections: `incidents`, `personas`, `locations`, `agent_session_memory`
- Set up text search indexes for hybrid search
- Configure vector search indexes (requires MongoDB Atlas UI setup)

### 4. Populate Demo Data

Load the critical collections with demo data:

```bash
python setup/populate_collections.py
```

This will:
- Load persona data from `data/intelligence_demo.personas.json`
- Load incident data from `data/intelligence_demo.incidents.json`
- Load location data from `data/intelligence_demo.locations.json`
- Clear existing data and populate with demo data

### 5. Run the Application

Start the FastAPI development server:

```bash
uv run uvicorn app.main:app --reload --host 0.0.0.0 --port 8000
```

Visit `http://localhost:8000` to access the web interface.

### 6. Try the Demo

Once the application is running, try these demo scenarios:

1. **Upload an image** to `/images/reference_image.jpg` (or use the provided sample)
2. **Start a chat session** and ask: "Who is the person in this image?"
3. **Follow up** with: "What details do we have on him?"
4. **Investigate connections**: "Has he been involved with any suspicious incidents?"
5. **Analyze geography**: "How far was the meeting from his home address?"

Each query demonstrates different MongoDB and AI capabilities!

## Setup Scripts

The `setup/` directory contains essential scripts for database management:

### Database Setup (`setup_agent_database.py`)
Creates MongoDB collections and Atlas search indexes:

```bash
python setup/setup_agent_database.py
```

**Features:**
- Creates collections: `incidents`, `personas`, `locations`, `agent_session_memory`
- Sets up Atlas Vector Search indexes for hybrid search
- Configures MongoDB text indexes for full-text search
- Creates 2dsphere index for geospatial queries

### Data Population (`populate_collections.py`)
Loads demo data from exported JSON files:

```bash
python setup/populate_collections.py
```

**Features:**
- Loads data from `data/intelligence_demo.*.json` files
- Converts ObjectId strings back to ObjectId objects
- Clears existing data before population
- Interactive confirmation before proceeding
- Verifies population results

### Database Cleanup (`cleanup_mongodb.py`)
Cleans up session data and conversation history:

```bash
python setup/cleanup_mongodb.py
```

**Features:**
- Shows detailed information about collections and document counts
- Asks for user confirmation before deletion
- Cleans up LangGraph checkpoints and session data
- Useful for resetting demo environment

**Collections cleaned:**
- `checkpoints` - LangGraph conversation state
- `checkpoint_writes` - LangGraph checkpoint operations  
- `agent_sessions` - User chat sessions
- `agent_longterm_memory` - Agent memory (if exists)

## Project Structure

```
intelligence-demo/
├── .env                           # Environment variables
├── env.template                   # Environment template
├── requirements.txt               # Python dependencies
├── DEMO_PROMPTS.md               # Key demo scenarios
├── setup/                        # Database setup
│   └── setup_agent_database.py   # Database initialization
├── app/                          # FastAPI application
│   ├── main.py                   # Application entry point
│   ├── routers/                  # API routes (chat, sessions)
│   ├── services/                 # Business logic (LangGraph, session)
│   ├── schemas/                  # Pydantic models
│   └── dependencies.py          # Dependency injection
├── tests/                        # Test suite
│   ├── test_integration.py      # Integration tests
│   └── README.md                 # Test documentation
└── uploads/                      # File uploads directory
```

## Demo Scenarios

The platform demonstrates four key intelligence analysis workflows:

### 1. **Facial Recognition Analysis**
```
"Who is the person in this image (/images/reference_image.jpg)"
```
- Upload an image and use facial recognition to identify the person
- Demonstrates multimodal embeddings and vector search
- Shows MongoDB Atlas Vector Search capabilities

### 2. **Intelligence Profile Retrieval**
```
"what details do we have on him?"
```
- Query comprehensive persona profiles and background information
- Demonstrates MongoDB document lookup and field projection
- Shows structured data presentation for analysis

### 3. **Incident Correlation**
```
"Has he been involved with any suspicious incidents?"
```
- Cross-reference personas with incident database
- Demonstrates relationship mapping and pattern analysis
- Shows MongoDB aggregation and join capabilities

### 4. **Geospatial Intelligence**
```
"How far was the meeting from his home address?"
```
- Calculate distances between locations and events
- Demonstrates geographic analysis and spatial queries
- Shows MongoDB spatial data capabilities

## API Documentation

Once the application is running, visit:
- `http://localhost:8000/docs` - Interactive API documentation
- `http://localhost:8000/redoc` - Alternative API documentation

## Development

### Running Tests

```bash
pytest tests/
```

### Code Formatting

```bash
black .
flake8 .
```

### Environment Variables

All configuration is managed through the `.env` file. Key variables:

- `MONGODB_URI`: MongoDB connection string
- `MONGODB_DATABASE`: Database name (default: intelligence_demo)
- `OPENAI_API_KEY`: OpenAI API key
- `VOYAGE_API_KEY`: Voyage AI API key
- `TEXT_EMBEDDING_MODEL`: Text embedding model (voyage-context-3)
- `MULTIMODAL_EMBEDDING_MODEL`: Multimodal embedding model (voyage-multimodal-3)

## MongoDB Setup

### Collections

The platform uses the following MongoDB collections:

- **`incidents`**: Security incidents with metadata, threat assessments, and embeddings
- **`personas`**: Person profiles with facial embeddings, physical descriptions, and relationships
- **`locations`**: Geographic locations with coordinates, security levels, and embeddings
- **`agent_session_memory`**: LangGraph session state and conversation history
- **`checkpoints`**: LangGraph checkpoint data for conversation persistence
- **`checkpoint_writes`**: LangGraph checkpoint write operations

### Vector Search Configuration

Vector search indexes must be created through MongoDB Atlas UI. Each collection with embeddings requires:

```json
{
  "fields": [
    {
      "type": "vector",
      "path": "embedding_vector",
      "numDimensions": 1024,
      "similarity": "cosine"
    }
  ]
}
```

**Collections requiring vector search:**
- `incidents` - for semantic incident search
- `personas` - for facial recognition and profile matching
- `locations` - for geographic and location-based search

## Contributing

1. Follow the existing code structure
2. Use `uv` for dependency management
3. All secrets must be in `.env` file
4. Add tests for new functionality
5. Update documentation as needed

## License

This project is for demonstration purposes in a controlled environment.

## Support

For issues and questions, please refer to the project documentation or create an issue in the repository.



