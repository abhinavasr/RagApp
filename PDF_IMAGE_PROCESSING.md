# PDF and Image Processing in RAG Application

## How PDFs are Converted to Text Before RAG

### Processing Pipeline

```
PDF Upload
    ↓
[1] File Saved to Disk
    ↓
[2] PDF Analysis
    ├─→ Check if scanned PDF
    └─→ Extract text + images
    ↓
[3] Text Extraction (pdfplumber)
    └─→ Extract all readable text
    ↓
[4] Image Processing (Vision AI)
    ├─→ Extract embedded images
    ├─→ Render scanned pages as images
    └─→ Vision AI analyzes each image
    ↓
[5] Combine Text + Image Descriptions
    └─→ Create unified content
    ↓
[6] Text Chunking
    └─→ Split into 1000-char chunks
    └─→ 200-char overlap
    ↓
[7] Generate Embeddings (Ollama)
    └─→ nomic-embed-text model
    ↓
[8] Store in PostgreSQL
    └─→ Chunks + Embeddings + Metadata
    ↓
Ready for RAG Queries!
```

## Code Flow

### 1. File Upload ([app.py](app.py:104-134))

```python
@app.route('/api/upload', methods=['POST'])
def upload_document():
    # User uploads PDF
    file = request.files['file']
    file.save(filepath)

    # Process with RAG engine
    doc_id = rag_engine.add_document(filepath, 'pdf')
```

### 2. Document Processing ([rag_app/rag_engine.py](rag_app/rag_engine.py:56-108))

```python
def add_document(self, file_path: str, file_type: str = 'pdf'):
    # Step 1: Save file
    shutil.copy2(file_path, dest_path)

    # Step 2: Add to database
    doc = self.db.add_document(filename, dest_path, file_type)

    # Step 3: Process based on type
    if file_type == 'pdf':
        chunks = self.pdf_processor.process_pdf(file_path)

    # Step 4: Generate embeddings for each chunk
    for idx, (chunk_text, page_num) in enumerate(chunks):
        embedding = self.embedding_generator.generate_embedding(chunk_text)
        self.db.add_chunk(doc.id, idx, chunk_text, embedding, page_num)
```

### 3. Vision AI Processing ([rag_app/utils/vision_processor.py](rag_app/utils/vision_processor.py))

```python
def process_pdf_with_vision(self, pdf_path: str):
    # Extract regular text
    pages_text = self.extract_text_pdfplumber(pdf_path)

    # Check if scanned
    if self.is_scanned_pdf(pdf_path):
        # Process entire pages as images
        for page_num, text in pages_text:
            page_image = self.render_page_as_image(pdf_path, page_num)
            vision_text = self.describe_image_with_vision_model(page_image)
    else:
        # Extract embedded images
        images = self.extract_images_from_pdf(pdf_path)

        # Analyze each image with Vision AI
        for page_num, image in images:
            description = self.describe_image_with_vision_model(image)
            # Combine with page text
```

### 4. Vision AI Image Understanding

```python
def describe_image_with_vision_model(self, image: Image.Image):
    # Call LLaVA or other vision model
    response = self.client.generate(
        model='llava:7b',
        prompt="""Analyze this image and extract:
        1. Any text content
        2. Visual elements (charts, diagrams, tables)
        3. Key information and data
        4. Relationships and layout""",
        images=[image_bytes]
    )
    return response['response']
```

## Three Processing Modes

### Mode 1: Text-Only PDF (No Vision AI)

**Input:** PDF with only text
**Process:**
1. pdfplumber extracts text ✅
2. Skip image processing
3. Chunk text
4. Generate embeddings

**Speed:** Fast (1-2 sec/page)
**Quality:** Good for text-only docs

### Mode 2: PDF with Images (Vision AI Enabled)

**Input:** PDF with text + charts/diagrams
**Process:**
1. pdfplumber extracts text ✅
2. PyMuPDF extracts embedded images ✅
3. **Vision AI analyzes each image** 🤖
4. Combine text + image descriptions
5. Chunk combined content
6. Generate embeddings

**Speed:** Moderate (10-20 sec/page)
**Quality:** Excellent - full understanding

### Mode 3: Scanned PDF (Vision AI Enabled)

**Input:** Scanned document (image-based PDF)
**Process:**
1. Detect little extractable text ✅
2. Render each page as high-res image ✅
3. **Vision AI processes entire page** 🤖
4. Extract all text and visual info
5. Chunk extracted content
6. Generate embeddings

**Speed:** Slower (15-30 sec/page)
**Quality:** Best for scanned docs

## Configuration

### Enable Vision AI (Recommended)

```env
USE_VISION_AI=true
OLLAMA_VISION_MODEL=llava:7b
```

**Features:**
- ✅ Understands charts and diagrams
- ✅ Processes scanned documents
- ✅ Extracts text from images
- ✅ Contextual understanding

### Disable Vision AI

```env
USE_VISION_AI=false
```

**Features:**
- ✅ Fast processing
- ❌ Ignores images
- ❌ Poor with scanned docs
- ❌ Text extraction only

## Example Comparison

### Input PDF Page:

**Text:** "Sales increased in Q4 2024"

**Chart:** Bar graph showing monthly sales

### Without Vision AI:
```
"Sales increased in Q4 2024"
[Image ignored - no content extracted]
```

### With Vision AI:
```
Sales increased in Q4 2024

[Visual Content Analysis]
Bar chart showing monthly sales data for Q4 2024:
- October: $45,000
- November: $52,000
- December: $68,000
The chart shows a clear upward trend with December
reaching the highest sales at $68,000, representing
a 51% increase from October.
```

**Result:** Vision AI extracts 10x more information!

## Technical Details

### Text Extraction Library Stack:

1. **pdfplumber** - Primary text extraction
   - Best for text-based PDFs
   - Good layout preservation

2. **PyMuPDF (fitz)** - Image extraction
   - Extracts embedded images
   - Renders pages as images
   - Fast and reliable

3. **Pillow (PIL)** - Image handling
   - Image format conversion
   - Image manipulation

4. **Ollama Vision Models** - AI understanding
   - Analyzes image content
   - Describes visual elements
   - Extracts text from images

### Chunking Strategy:

```python
CHUNK_SIZE = 1000 characters
CHUNK_OVERLAP = 200 characters
```

**Why overlap?**
- Preserves context across chunks
- Better semantic search
- Prevents information loss at boundaries

**Smart chunking:**
- Breaks at sentence boundaries
- Preserves paragraphs when possible
- Maintains readability

## Models Used

### Complete Model Stack:

```env
# Text Generation (Q&A)
OLLAMA_MODEL=qwen2.5:3b

# Embeddings (Vector Search)
OLLAMA_EMBEDDING_MODEL=nomic-embed-text

# Vision (Image Understanding)
OLLAMA_VISION_MODEL=llava:7b
```

**Three separate models for optimal performance:**
1. ✅ Best text generation quality
2. ✅ Best embedding quality
3. ✅ Best image understanding

## Storage

### Database Schema:

```sql
-- Documents table
documents (
    id, filename, filepath, file_type,
    upload_date, total_chunks
)

-- Chunks table with embeddings
document_chunks (
    id, document_id, chunk_index,
    content,          -- The text chunk
    page_number,      -- Source page
    embedding         -- Vector (stored as comma-separated floats)
)
```

**Embedding Storage:**
- Stored as text (comma-separated floats)
- Parsed to numpy array for similarity search
- Efficient cosine similarity calculation

## Query Process

### When User Asks a Question:

```
User Query: "What were the Q4 sales?"
    ↓
[1] Generate Query Embedding
    └─→ nomic-embed-text
    ↓
[2] Vector Similarity Search
    └─→ Find top-5 most similar chunks
    └─→ Cosine similarity
    ↓
[3] Retrieve Source Chunks
    └─→ Get original text + metadata
    ↓
[4] Build Context
    └─→ Combine relevant chunks
    ↓
[5] LLM Generation
    └─→ qwen2.5:3b with context
    ↓
Answer: "Q4 2024 sales totaled $165,000..."
    ↓
[6] Return Answer + Sources
    └─→ Show which documents/pages used
```

## Performance Optimization

### Tips for Faster Processing:

1. **Use smaller vision model**
   ```env
   OLLAMA_VISION_MODEL=llava-phi3
   ```

2. **Disable vision for text-heavy docs**
   ```env
   USE_VISION_AI=false
   ```

3. **Adjust chunk size**
   ```env
   CHUNK_SIZE=500  # Smaller chunks = more chunks but faster
   ```

4. **Process in background**
   - Upload returns immediately
   - Processing happens async
   - Notify when complete

## Summary

### ✅ What Happens to PDFs Before RAG:

1. **Text Extraction** - All readable text extracted
2. **Image Processing** - Vision AI analyzes all images
3. **Content Combination** - Text + image descriptions merged
4. **Chunking** - Split into searchable pieces
5. **Embedding Generation** - Convert to vectors
6. **Storage** - Save in PostgreSQL with metadata

### 🎯 Result:

- **Complete understanding** of PDF content
- **Text and images** both processed
- **Scanned documents** fully supported
- **Semantic search** across all content
- **Source tracking** to original pages

Your PDFs are now **fully prepared for intelligent RAG queries**! 🚀
