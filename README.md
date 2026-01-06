# RAG Document Search Application

A powerful web-based RAG (Retrieval Augmented Generation) application that allows you to upload documents (PDF/TXT), search through them, and ask questions using AI. Built with Flask, PostgreSQL, and Ollama.

## Features

- 📤 **Document Upload**: Support for PDF and text files
- 🔍 **Semantic Search**: Find relevant content across all your documents
- 💬 **AI-Powered Q&A**: Ask questions and get answers based on your documents
- 📚 **Document Management**: View and manage all uploaded documents
- 🔗 **Source Tracking**: Always see which documents were used for answers
- 🐳 **Docker Ready**: Easy deployment with Docker Compose

## Architecture

- **Frontend**: Vanilla JavaScript with modern UI
- **Backend**: Flask REST API
- **Database**: PostgreSQL for document storage
- **Vector Search**: Cosine similarity for semantic search
- **LLM**: Ollama (qwen2.5:3b or qwen3:8b)
- **Embeddings**: Generated using Ollama

## Prerequisites

### Option 1: Docker Deployment (Recommended)
- Docker and Docker Compose installed
- Ollama running on `192.168.86.41:11434` (or update the configuration)

### Option 2: Local Deployment
- Python 3.11+
- PostgreSQL 12+
- Ollama running locally or remotely

## Quick Start with Docker

1. **Clone the repository**
   ```bash
   cd /home/coder/Workspace
   ```

2. **Update Ollama configuration** (if needed)

   Edit `docker-compose.yml` and update the `OLLAMA_HOST` and `OLLAMA_MODEL`:
   ```yaml
   environment:
     OLLAMA_HOST: 192.168.86.41:11434
     OLLAMA_MODEL: qwen2.5:3b  # or qwen3:8b
   ```

3. **Start the application**
   ```bash
   docker-compose up -d
   ```

4. **Access the application**

   Open your browser and go to: `http://localhost:5000`

5. **Stop the application**
   ```bash
   docker-compose down
   ```

## Local Installation

1. **Install PostgreSQL**
   ```bash
   # Ubuntu/Debian
   sudo apt update
   sudo apt install postgresql postgresql-contrib

   # Start PostgreSQL
   sudo systemctl start postgresql
   sudo systemctl enable postgresql
   ```

2. **Create Database**
   ```bash
   sudo -u postgres psql
   CREATE DATABASE rag_documents;
   CREATE USER postgres WITH PASSWORD 'postgres123';
   GRANT ALL PRIVILEGES ON DATABASE rag_documents TO postgres;
   \q
   ```

3. **Install Python dependencies**
   ```bash
   python -m venv venv
   source venv/bin/activate  # On Windows: venv\Scripts\activate
   pip install -r requirements.txt
   ```

4. **Configure environment**
   ```bash
   cp .env.example .env
   # Edit .env and update your settings
   ```

5. **Run the application**
   ```bash
   python app.py
   ```

6. **Access the application**

   Open your browser and go to: `http://localhost:5000`

## API Endpoints

### Documents
- `GET /api/documents` - List all documents
- `GET /api/documents/<id>` - Get document details
- `POST /api/upload` - Upload a new document

### Search & Query
- `POST /api/search` - Search across documents
  ```json
  {
    "query": "your search query",
    "top_k": 5
  }
  ```

- `POST /api/query` - Ask a question (RAG)
  ```json
  {
    "question": "your question",
    "top_k": 5
  }
  ```

### Health
- `GET /api/health` - Health check

## Configuration

Edit [.env](.env) file:

```env
# Ollama Configuration
OLLAMA_HOST=192.168.86.41:11434
OLLAMA_MODEL=qwen2.5:3b

# PostgreSQL Configuration
DB_HOST=localhost
DB_PORT=5432
DB_NAME=rag_documents
DB_USER=postgres
DB_PASSWORD=postgres123

# Application Settings
DOCUMENTS_DIR=./documents
CHUNK_SIZE=1000
CHUNK_OVERLAP=200
```

## Project Structure

```
.
├── app.py                  # Flask application
├── docker-compose.yml      # Docker Compose configuration
├── Dockerfile              # Docker configuration
├── requirements.txt        # Python dependencies
├── .env                    # Environment variables
├── rag_app/
│   ├── __init__.py
│   ├── rag_engine.py      # Main RAG engine
│   ├── db/
│   │   ├── __init__.py
│   │   └── database.py    # Database models and manager
│   ├── models/
│   │   ├── __init__.py
│   │   └── ollama_client.py  # Ollama LLM client
│   └── utils/
│       ├── __init__.py
│       ├── pdf_processor.py  # PDF text extraction
│       └── embeddings.py     # Embedding generation
├── templates/
│   └── index.html         # Web UI
└── static/
    ├── css/
    │   └── style.css      # Styles
    └── js/
        └── app.js         # Frontend JavaScript
```

## Usage

1. **Upload Documents**
   - Click the upload area or drag & drop PDF/TXT files
   - Wait for processing (embeddings generation)

2. **Search Documents**
   - Enter a search query in the search box
   - View results with similarity scores
   - Click document links to view originals

3. **Ask Questions**
   - Enter your question in the query box
   - Get AI-generated answers based on your documents
   - View source documents used for the answer

## Troubleshooting

### Cannot connect to PostgreSQL
```bash
# Check if PostgreSQL is running
sudo systemctl status postgresql

# Check connection
psql -U postgres -d rag_documents -h localhost
```

### Cannot connect to Ollama
```bash
# Test Ollama connection
curl http://192.168.86.41:11434/api/tags

# Make sure the model is available
ollama list
```

### Docker issues
```bash
# View logs
docker-compose logs -f

# Restart services
docker-compose restart

# Rebuild containers
docker-compose up --build
```

## Performance Tips

- **Chunk Size**: Adjust `CHUNK_SIZE` based on your documents (default: 1000)
- **Chunk Overlap**: Use overlap for better context (default: 200)
- **Top K Results**: Adjust `top_k` in queries (default: 5)

## Security Notes

- Change default PostgreSQL password in production
- Use environment variables for sensitive data
- Enable HTTPS in production
- Implement authentication for production use

## License

MIT License - feel free to use this for your projects!

## Credits

Built with:
- [Flask](https://flask.palletsprojects.com/)
- [Ollama](https://ollama.ai/)
- [PostgreSQL](https://www.postgresql.org/)
- [SQLAlchemy](https://www.sqlalchemy.org/)
