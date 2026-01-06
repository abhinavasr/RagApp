# Embedding Models Guide

## Current Setup

The application now supports **separate models** for embeddings and LLM responses:

- **LLM Model**: `qwen2.5:3b` (or `qwen3:8b`) - Used for generating answers
- **Embedding Model**: `nomic-embed-text` - Used for creating vector embeddings

## Why Separate Models?

Chat models like `qwen2.5:3b` are optimized for **generating text**, not creating embeddings. Using a dedicated embedding model provides:

- ✅ **Better search accuracy** - Purpose-built for semantic similarity
- ✅ **Faster embedding generation** - Optimized for this specific task
- ✅ **Consistent vector dimensions** - Stable embedding size
- ✅ **Better retrieval quality** - More meaningful document matching

## Recommended Embedding Models

### Option 1: nomic-embed-text (Recommended)
```bash
ollama pull nomic-embed-text
```
- **Size**: ~274MB
- **Dimensions**: 768
- **Best for**: General text, documents, RAG applications
- **Speed**: Fast
- **Quality**: Excellent

### Option 2: mxbai-embed-large
```bash
ollama pull mxbai-embed-large
```
- **Size**: ~669MB
- **Dimensions**: 1024
- **Best for**: High-quality embeddings, better accuracy
- **Speed**: Moderate
- **Quality**: Superior

### Option 3: all-minilm
```bash
ollama pull all-minilm
```
- **Size**: ~45MB
- **Dimensions**: 384
- **Best for**: Low resource environments, fast processing
- **Speed**: Very fast
- **Quality**: Good

## Setup Instructions

### 1. On Your Ollama Server (192.168.86.41)

Pull the embedding model:
```bash
ollama pull nomic-embed-text
```

Verify it's available:
```bash
ollama list
```

### 2. Configure the Application

The `.env` file already includes:
```env
OLLAMA_EMBEDDING_MODEL=nomic-embed-text
```

### 3. Test the Connection

```bash
# Test embedding generation
curl http://192.168.86.41:11434/api/embeddings \
  -d '{"model": "nomic-embed-text", "prompt": "test"}'
```

## Configuration Options

### Use Same Model for Both (Not Recommended)
Remove or comment out `OLLAMA_EMBEDDING_MODEL`:
```env
# OLLAMA_EMBEDDING_MODEL=nomic-embed-text
```
The app will fall back to using `OLLAMA_MODEL` for embeddings.

### Use Different Models
```env
OLLAMA_MODEL=qwen2.5:3b              # For LLM responses
OLLAMA_EMBEDDING_MODEL=nomic-embed-text  # For embeddings
```

### For Docker Deployment
Already configured in `docker-compose.yml`:
```yaml
environment:
  OLLAMA_MODEL: qwen2.5:3b
  OLLAMA_EMBEDDING_MODEL: nomic-embed-text
```

## Performance Comparison

| Model | Size | Dimensions | Speed | Quality | Use Case |
|-------|------|------------|-------|---------|----------|
| nomic-embed-text | 274MB | 768 | Fast | Excellent | **Recommended** |
| mxbai-embed-large | 669MB | 1024 | Medium | Superior | High accuracy needs |
| all-minilm | 45MB | 384 | Very Fast | Good | Resource-constrained |
| qwen2.5:3b | 2.0GB | Varies | Slow | Poor | ❌ Not recommended |

## Troubleshooting

### Error: Model not found
```bash
# Pull the model on Ollama server
ollama pull nomic-embed-text
```

### Embeddings returning zeros
Check the model name:
```bash
ollama list | grep embed
```

### Slow embedding generation
Try a smaller model:
```env
OLLAMA_EMBEDDING_MODEL=all-minilm
```

## Changing Models

If you change the embedding model **after** documents are uploaded:

⚠️ **Important**: You must **re-upload all documents** because:
- Different models produce different embedding dimensions
- Embeddings are not compatible across models
- Existing searches will fail with dimension mismatches

**Solution**:
1. Drop the database tables
2. Restart the application (tables auto-recreate)
3. Re-upload all documents

```sql
-- Connect to PostgreSQL
psql -U postgres -d rag_documents

-- Drop tables
DROP TABLE document_chunks;
DROP TABLE documents;
```

Or use Docker:
```bash
docker-compose down -v  # Removes volumes
docker-compose up -d
```

## Best Practice

For production:
```env
OLLAMA_MODEL=qwen2.5:3b              # Larger models for better answers
OLLAMA_EMBEDDING_MODEL=nomic-embed-text  # Dedicated embedding model
```

This gives you the best balance of quality and performance!
