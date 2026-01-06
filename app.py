"""
Flask Web Application for RAG Document Search
Similar to Google's File Search API
"""
import os
from flask import Flask, request, jsonify, render_template, send_from_directory
from flask_cors import CORS
from werkzeug.utils import secure_filename
from datetime import datetime

from rag_app import AdvancedRAGEngine

# Initialize Flask app
app = Flask(__name__)
CORS(app)

# Configuration
app.config['MAX_CONTENT_LENGTH'] = 50 * 1024 * 1024  # 50MB max file size
app.config['UPLOAD_FOLDER'] = './uploads'
ALLOWED_EXTENSIONS = {'pdf', 'txt'}

# Ensure upload folder exists
os.makedirs(app.config['UPLOAD_FOLDER'], exist_ok=True)

# Initialize Advanced RAG engine
rag_engine = None


def allowed_file(filename):
    """Check if file extension is allowed"""
    return '.' in filename and filename.rsplit('.', 1)[1].lower() in ALLOWED_EXTENSIONS


@app.before_request
def initialize_engine():
    """Initialize Advanced RAG engine before first request"""
    global rag_engine
    if rag_engine is None:
        rag_engine = AdvancedRAGEngine()
        if not rag_engine.initialize():
            return jsonify({'error': 'Failed to initialize Advanced RAG engine'}), 500


@app.route('/')
def index():
    """Serve the main web interface"""
    return render_template('index.html')


@app.route('/api/health', methods=['GET'])
def health_check():
    """Health check endpoint"""
    return jsonify({
        'status': 'healthy',
        'timestamp': datetime.utcnow().isoformat()
    })


@app.route('/api/documents', methods=['GET'])
def list_documents():
    """List all documents in the system"""
    try:
        documents = rag_engine.list_documents()
        return jsonify({
            'documents': [
                {
                    'id': doc.id,
                    'filename': doc.filename,
                    'file_type': doc.file_type,
                    'upload_date': doc.upload_date.isoformat(),
                    'total_chunks': doc.total_chunks,
                    'filepath': doc.filepath
                }
                for doc in documents
            ]
        })
    except Exception as e:
        return jsonify({'error': str(e)}), 500


@app.route('/api/documents/<int:doc_id>', methods=['GET'])
def get_document(doc_id):
    """Get information about a specific document"""
    try:
        doc = rag_engine.get_document_info(doc_id)
        if not doc:
            return jsonify({'error': 'Document not found'}), 404

        return jsonify({
            'id': doc.id,
            'filename': doc.filename,
            'filepath': doc.filepath,
            'file_type': doc.file_type,
            'upload_date': doc.upload_date.isoformat(),
            'total_chunks': doc.total_chunks
        })
    except Exception as e:
        return jsonify({'error': str(e)}), 500


@app.route('/api/upload', methods=['POST'])
def upload_document():
    """Upload a new document"""
    try:
        # Check if file is present
        if 'file' not in request.files:
            return jsonify({'error': 'No file provided'}), 400

        file = request.files['file']

        # Check if file is selected
        if file.filename == '':
            return jsonify({'error': 'No file selected'}), 400

        # Check if file type is allowed
        if not allowed_file(file.filename):
            return jsonify({'error': f'File type not allowed. Allowed types: {ALLOWED_EXTENSIONS}'}), 400

        # Save file
        filename = secure_filename(file.filename)
        filepath = os.path.join(app.config['UPLOAD_FOLDER'], filename)
        file.save(filepath)

        # Determine file type
        file_ext = filename.rsplit('.', 1)[1].lower()

        # Add document to RAG system
        doc_id = rag_engine.add_document(filepath, file_ext)

        if doc_id is None:
            return jsonify({'error': 'Failed to process document'}), 500

        # Get document info
        doc = rag_engine.get_document_info(doc_id)

        return jsonify({
            'message': 'Document uploaded successfully',
            'document': {
                'id': doc.id,
                'filename': doc.filename,
                'file_type': doc.file_type,
                'upload_date': doc.upload_date.isoformat(),
                'total_chunks': doc.total_chunks
            }
        }), 201

    except Exception as e:
        return jsonify({'error': str(e)}), 500


@app.route('/api/search', methods=['POST'])
def search_documents():
    """Search across all documents"""
    try:
        data = request.get_json()

        if not data or 'query' not in data:
            return jsonify({'error': 'Query is required'}), 400

        query = data['query']
        top_k = data.get('top_k', 5)

        # Perform search
        results = rag_engine.search_documents(query, top_k)

        return jsonify({
            'query': query,
            'results': [
                {
                    'chunk_id': r['chunk_id'],
                    'document_id': r['document_id'],
                    'filename': r['filename'],
                    'content': r['content'],
                    'page_number': r['page_number'],
                    'similarity_score': r['similarity_score'],
                    'filepath': r['filepath']
                }
                for r in results
            ]
        })

    except Exception as e:
        return jsonify({'error': str(e)}), 500


@app.route('/api/query', methods=['POST'])
def query_rag():
    """Query the RAG system (search + LLM generation)"""
    try:
        data = request.get_json()

        if not data or 'question' not in data:
            return jsonify({'error': 'Question is required'}), 400

        question = data['question']
        top_k = data.get('top_k', 5)

        # Perform RAG query (non-streaming for API)
        answer, sources = rag_engine.query(question, top_k, stream=False)

        return jsonify({
            'question': question,
            'answer': answer,
            'sources': [
                {
                    'document_id': s['document_id'],
                    'filename': s['filename'],
                    'content': s['content'][:200] + '...',  # Truncate for brevity
                    'page_number': s['page_number'],
                    'similarity_score': s['similarity_score'],
                    'filepath': s['filepath']
                }
                for s in sources
            ]
        })

    except Exception as e:
        return jsonify({'error': str(e)}), 500


@app.route('/documents/<path:filename>')
def serve_document(filename):
    """Serve uploaded documents"""
    docs_dir = os.getenv('DOCUMENTS_DIR', './documents')
    return send_from_directory(docs_dir, filename)


if __name__ == '__main__':
    # Run the Flask app
    app.run(
        host='0.0.0.0',
        port=5000,
        debug=True
    )
