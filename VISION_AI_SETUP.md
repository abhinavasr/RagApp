# Vision AI Setup for PDF Image Processing

## Overview

The application now supports **Vision AI** to understand images, charts, diagrams, and scanned documents using multimodal LLM models instead of basic OCR.

## Why Vision AI?

### Traditional OCR Limitations:
- ❌ Only extracts text characters
- ❌ Loses visual context (charts, diagrams)
- ❌ Poor with complex layouts
- ❌ Misses relationships between elements

### Vision AI Advantages:
- ✅ **Understands images contextually**
- ✅ **Describes charts, graphs, and diagrams**
- ✅ **Interprets tables and layouts**
- ✅ **Handles scanned documents better**
- ✅ **Extracts meaning, not just text**

## Configuration

The application uses **3 separate models**:

```env
OLLAMA_MODEL=qwen2.5:3b              # For generating text answers
OLLAMA_EMBEDDING_MODEL=nomic-embed-text  # For creating embeddings
OLLAMA_VISION_MODEL=llava:7b         # For understanding images
USE_VISION_AI=true                   # Enable/disable vision processing
```

## Supported Vision Models

### Recommended: LLaVA Models

#### 1. **llava:7b** ✅ Best Balance
```bash
ollama pull llava:7b
```
- **Size**: ~4.5GB
- **Quality**: Excellent
- **Speed**: Good
- **Best for**: General use, charts, diagrams

#### 2. **llava:13b** - Higher Quality
```bash
ollama pull llava:13b
```
- **Size**: ~8GB
- **Quality**: Superior
- **Speed**: Slower
- **Best for**: Complex documents, detailed analysis

#### 3. **llava-phi3** - Efficient
```bash
ollama pull llava-phi3
```
- **Size**: ~2.7GB
- **Quality**: Good
- **Speed**: Fast
- **Best for**: Resource-constrained environments

#### 4. **llava-llama3** - Latest
```bash
ollama pull llava-llama3
```
- **Size**: ~4.7GB
- **Quality**: Excellent
- **Speed**: Good
- **Best for**: Latest features and improvements

### Other Options:

- **bakllava** - LLaVA variant with good performance
- **moondream** - Lightweight vision model

### ❌ NOT Vision Models (Won't Work):
- qwen2.5:3b, qwen3:8b (text-only)
- gemma2:8b (text-only)
- llama3, mistral (text-only)
- Any model without vision capabilities

## Setup Instructions

### 1. Pull the Vision Model on Ollama Server

```bash
# SSH to your Ollama server (192.168.86.41)
ssh user@192.168.86.41

# Pull the vision model
ollama pull llava:7b

# Verify it's available
ollama list
```

### 2. Test Vision Model

```bash
# Test with a sample image
ollama run llava:7b "Describe this image" < /path/to/test/image.jpg
```

### 3. Configure the Application

Edit [.env](.env):
```env
USE_VISION_AI=true
OLLAMA_VISION_MODEL=llava:7b
```

### 4. Restart the Application

```bash
# With Docker
docker-compose down
docker-compose up -d

# Or locally
python app.py
```

## How It Works

### For PDFs with Embedded Images:

1. **Extract text** from PDF normally
2. **Extract embedded images** (charts, diagrams, photos)
3. **Vision AI analyzes each image** and generates descriptions
4. **Combine** text + image descriptions into chunks
5. **Create embeddings** and store in database

### For Scanned PDFs:

1. **Detect** if PDF is scanned (little extractable text)
2. **Render each page** as an image
3. **Vision AI processes** the entire page image
4. **Extract** all text and visual information
5. **Create embeddings** and store

### Example Output:

**Original PDF Page with Chart:**
- Text: "Sales Report Q4 2024"
- Image: [Bar chart showing sales data]

**Vision AI Output:**
```
Sales Report Q4 2024

[Visual Content Analysis]
This image shows a bar chart displaying sales data across four months:
- October: $45,000
- November: $52,000
- December: $68,000
- Total Q4: $165,000

The chart uses blue bars with values labeled above each bar.
A clear upward trend is visible, with December showing
the highest sales at $68,000.
```

## Performance Considerations

### Speed Comparison:

| Method | Processing Time | Quality |
|--------|----------------|---------|
| Text-only | 1-2 sec/page | Poor (no images) |
| OCR | 5-10 sec/page | Moderate |
| Vision AI | 10-20 sec/page | Excellent |

### Recommendations:

**For Speed:**
- Use `llava-phi3` (faster, smaller)
- Disable vision for text-heavy documents
- Process documents in background

**For Quality:**
- Use `llava:13b` (best understanding)
- Enable vision for all documents
- Accept slower processing time

**Balanced (Recommended):**
- Use `llava:7b`
- Enable vision AI
- Good balance of speed and quality

## Disabling Vision AI

If you want to use traditional OCR or text-only processing:

```env
USE_VISION_AI=false
```

The application will fall back to:
- Standard text extraction with pdfplumber
- OCR with Tesseract (if installed)
- No image understanding

## Troubleshooting

### Vision model not found
```bash
# Verify model is installed
ollama list | grep llava

# Pull the model
ollama pull llava:7b
```

### Slow processing
Try a smaller model:
```env
OLLAMA_VISION_MODEL=llava-phi3
```

### Out of memory
Vision models are large. Options:
1. Use smaller model (`llava-phi3`)
2. Increase Ollama server RAM
3. Disable vision AI for large documents

### Images not being processed
Check logs for:
- Vision model connectivity
- Image extraction errors
- Model loading issues

## Comparison: OCR vs Vision AI

### Example: Processing a Technical Diagram

**OCR Output:**
```
"Fig. 1.2"
"Database"
"API"
"Frontend"
"→"
"←"
```

**Vision AI Output:**
```
This diagram shows a three-tier architecture:
- Frontend layer connects to API Gateway
- API Gateway communicates with Database
- Bidirectional arrows indicate request/response flow
- Components are labeled and arranged in a hierarchical structure
- The flow shows data moving from frontend through API to database
```

**Winner:** Vision AI provides context and understanding!

## Model Comparison

| Model | Size | Speed | Quality | Use Case |
|-------|------|-------|---------|----------|
| llava:7b | 4.5GB | Good | Excellent | **Recommended** |
| llava:13b | 8GB | Slow | Superior | High accuracy needs |
| llava-phi3 | 2.7GB | Fast | Good | Fast processing |
| llava-llama3 | 4.7GB | Good | Excellent | Latest features |

## Cost-Benefit Analysis

**Enable Vision AI when:**
- ✅ PDFs contain charts, graphs, diagrams
- ✅ Scanned documents
- ✅ Visual data is important
- ✅ Quality matters more than speed

**Disable Vision AI when:**
- ❌ Only plain text documents
- ❌ Processing speed is critical
- ❌ Limited server resources
- ❌ Simple text extraction is sufficient

## Summary

**Current Setup:**
```env
OLLAMA_MODEL=qwen2.5:3b              # Text generation
OLLAMA_EMBEDDING_MODEL=nomic-embed-text  # Embeddings
OLLAMA_VISION_MODEL=llava:7b         # Image understanding
USE_VISION_AI=true                   # Enabled
```

This gives you the best **multi-modal RAG system** that can:
- Read text from PDFs
- Understand images and charts
- Process scanned documents
- Provide context-aware search and answers

🚀 **Your documents with images are now fully understood!**
