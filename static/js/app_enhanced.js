// Production RAG Enhanced UI
// With Google-style source citations and metadata visualization

document.addEventListener('DOMContentLoaded', () => {
    // Initialize
    loadDocuments();
    setupEventListeners();
});

function setupEventListeners() {
    // Upload area
    const uploadArea = document.getElementById('uploadArea');
    const fileInput = document.getElementById('fileInput');

    uploadArea.addEventListener('click', () => fileInput.click());
    fileInput.addEventListener('change', handleFileUpload);

    // Drag and drop
    uploadArea.addEventListener('dragover', (e) => {
        e.preventDefault();
        uploadArea.classList.add('dragging');
    });

    uploadArea.addEventListener('dragleave', () => {
        uploadArea.classList.remove('dragging');
    });

    uploadArea.addEventListener('drop', (e) => {
        e.preventDefault();
        uploadArea.classList.remove('dragging');
        const files = e.dataTransfer.files;
        handleFiles(files);
    });

    // Buttons
    document.getElementById('refreshBtn').addEventListener('click', loadDocuments);
    document.getElementById('searchBtn').addEventListener('click', performSearch);
    document.getElementById('queryBtn').addEventListener('click', performQuery);

    // Enter key support
    document.getElementById('searchInput').addEventListener('keypress', (e) => {
        if (e.key === 'Enter') performSearch();
    });

    document.getElementById('queryInput').addEventListener('keypress', (e) => {
        if (e.key === 'Enter' && e.ctrlKey) performQuery();
    });
}

// File Upload
async function handleFileUpload(e) {
    const files = e.target.files;
    handleFiles(files);
}

async function handleFiles(files) {
    const statusDiv = document.getElementById('uploadStatus');
    statusDiv.innerHTML = '';

    for (const file of files) {
        await uploadFile(file, statusDiv);
    }

    // Refresh documents list
    setTimeout(loadDocuments, 1000);
}

async function uploadFile(file, statusDiv) {
    const formData = new FormData();
    formData.append('file', file);

    const statusMsg = document.createElement('div');
    statusMsg.className = 'status-message status-info';
    statusMsg.innerHTML = `<div class="loading"><div class="loading-spinner"></div> Processing ${file.name}...</div>`;
    statusDiv.appendChild(statusMsg);

    try {
        const response = await fetch('/api/upload', {
            method: 'POST',
            body: formData
        });

        const data = await response.json();

        if (response.ok) {
            statusMsg.className = 'status-message status-success';
            statusMsg.innerHTML = `
                ✓ ${file.name} uploaded successfully
                <br><small>Processed ${data.document.total_chunks} chunks with Docling</small>
            `;
        } else {
            statusMsg.className = 'status-message status-error';
            statusMsg.innerHTML = `✗ Error: ${data.error}`;
        }
    } catch (error) {
        statusMsg.className = 'status-message status-error';
        statusMsg.innerHTML = `✗ Upload failed: ${error.message}`;
    }
}

// Load Documents
async function loadDocuments() {
    const container = document.getElementById('documentsList');
    container.innerHTML = '<div class="loading"><div class="loading-spinner"></div> Loading documents...</div>';

    try {
        const response = await fetch('/api/documents');
        const data = await response.json();

        if (data.documents && data.documents.length > 0) {
            container.innerHTML = '';
            data.documents.forEach(doc => {
                const card = createDocumentCard(doc);
                container.appendChild(card);
            });
        } else {
            container.innerHTML = '<p style="color: var(--text-secondary); text-align: center;">No documents uploaded yet. Upload your first document to get started!</p>';
        }
    } catch (error) {
        container.innerHTML = `<div class="status-message status-error">✗ Error loading documents: ${error.message}</div>`;
    }
}

function createDocumentCard(doc) {
    const card = document.createElement('div');
    card.className = 'document-card';

    const date = new Date(doc.upload_date).toLocaleDateString();

    card.innerHTML = `
        <div class="document-header">
            <div class="document-icon">${getFileIcon(doc.file_type)}</div>
        </div>
        <div class="document-info">
            <h3>${doc.filename}</h3>
            <div class="document-meta">
                Uploaded: ${date}
            </div>
            <div class="document-stats">
                <div class="stat-item">
                    <span>📝</span>
                    <span>${doc.total_chunks} chunks</span>
                </div>
                <div class="stat-item">
                    <span>🗂️</span>
                    <span>${doc.file_type.toUpperCase()}</span>
                </div>
            </div>
        </div>
    `;

    return card;
}

function getFileIcon(fileType) {
    const icons = {
        'pdf': '📕',
        'txt': '📄',
        'default': '📄'
    };
    return icons[fileType.toLowerCase()] || icons.default;
}

// Search
async function performSearch() {
    const query = document.getElementById('searchInput').value.trim();
    if (!query) return;

    const resultsDiv = document.getElementById('searchResults');
    resultsDiv.innerHTML = '<div class="loading"><div class="loading-spinner"></div> Performing hybrid search (Vector + BM25 + Reranking)...</div>';

    try {
        const response = await fetch('/api/search', {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify({ query, top_k: 10 })
        });

        const data = await response.json();

        if (data.results && data.results.length > 0) {
            resultsDiv.innerHTML = `
                <div class="status-message status-success">
                    ✓ Found ${data.results.length} results using hybrid search
                </div>
            `;

            data.results.forEach((result, index) => {
                const resultItem = createSearchResult(result, index + 1);
                resultsDiv.appendChild(resultItem);
            });
        } else {
            resultsDiv.innerHTML = '<div class="status-message status-info">No results found. Try different search terms.</div>';
        }
    } catch (error) {
        resultsDiv.innerHTML = `<div class="status-message status-error">✗ Search failed: ${error.message}</div>`;
    }
}

function createSearchResult(result, number) {
    const item = document.createElement('div');
    item.className = 'result-item';

    const hasRerank = result.rerank_score !== undefined;
    const score = hasRerank ? result.rerank_score : result.similarity_score;
    const scorePercent = Math.round(score * 100);

    // Determine metadata tags
    const tags = [];
    if (result.page_number) tags.push(`Page ${result.page_number}`);
    if (result.section_heading) tags.push(`Section: ${result.section_heading}`);
    if (result.has_tables) tags.push('📊 Contains Tables');
    if (result.has_headings) tags.push('📌 Has Headings');

    item.innerHTML = `
        <div class="result-header">
            <div class="result-source">
                <div class="source-icon">${getFileIcon('pdf')}</div>
                <div class="source-info">
                    <div class="source-filename">${result.filename}</div>
                    <div class="source-meta">
                        Document ID: ${result.document_id} • Chunk: ${result.chunk_id}
                    </div>
                </div>
            </div>
            <div class="result-score">
                <div class="score-badge">${scorePercent}% match</div>
                ${hasRerank ? '<small style="color: var(--text-secondary);">Reranked</small>' : ''}
            </div>
        </div>
        ${tags.length > 0 ? `
            <div class="metadata-tags">
                ${tags.map(tag => `<span class="meta-tag">${tag}</span>`).join('')}
            </div>
        ` : ''}
        <div class="result-content">
            ${highlightText(result.content, document.getElementById('searchInput').value)}
        </div>
    `;

    return item;
}

// Query with Agentic RAG
async function performQuery() {
    const question = document.getElementById('queryInput').value.trim();
    if (!question) return;

    const useSubQuestions = document.getElementById('useSubQuestions').checked;
    const resultsDiv = document.getElementById('queryResults');

    const loadingMsg = useSubQuestions
        ? '🧠 Using Sub-Question Query Engine (Complex Reasoning)...'
        : '🔍 Using Standard Query Engine...';

    resultsDiv.innerHTML = `<div class="loading"><div class="loading-spinner"></div> ${loadingMsg}</div>`;

    try {
        const response = await fetch('/api/query', {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify({
                question,
                top_k: 10,
                use_sub_questions: useSubQuestions
            })
        });

        const data = await response.json();

        if (data.answer) {
            resultsDiv.innerHTML = '';
            const answerCard = createAnswerCard(data.question, data.answer, data.sources);
            resultsDiv.appendChild(answerCard);
        } else {
            resultsDiv.innerHTML = '<div class="status-message status-error">No answer generated</div>';
        }
    } catch (error) {
        resultsDiv.innerHTML = `<div class="status-message status-error">✗ Query failed: ${error.message}</div>`;
    }
}

function createAnswerCard(question, answer, sources) {
    const card = document.createElement('div');
    card.className = 'query-answer';

    card.innerHTML = `
        <div class="answer-header">
            <span class="answer-icon">🤖</span>
            <div class="answer-title">Answer</div>
        </div>
        <div class="answer-content">
            ${formatAnswer(answer)}
        </div>
        ${sources && sources.length > 0 ? `
            <div class="sources-section">
                <div class="sources-title">
                    <span>📚</span>
                    <span>Sources (${sources.length})</span>
                </div>
                ${sources.map((source, index) => createSourceCard(source, index + 1)).join('')}
            </div>
        ` : ''}
    `;

    return card;
}

function createSourceCard(source, number) {
    const scorePercent = Math.round((source.score || 0) * 100);

    return `
        <div class="source-card" onclick="viewSource('${source.filepath}', ${source.page_number})">
            <div class="source-card-header">
                <div style="display: flex; align-items: center; gap: 15px;">
                    <div class="source-number">${number}</div>
                    <div class="source-info">
                        <div class="source-filename">${source.filename}</div>
                        <div class="source-meta">
                            Page ${source.page_number}
                            ${source.section_heading ? `• ${source.section_heading}` : ''}
                            ${source.has_tables ? '• 📊 Contains Tables' : ''}
                        </div>
                    </div>
                </div>
                <div class="score-badge">${scorePercent}%</div>
            </div>
            <div class="source-preview">
                "${source.content}"
            </div>
        </div>
    `;
}

function viewSource(filepath, pageNumber) {
    // In production, this would open the PDF viewer at specific page
    console.log(`Opening ${filepath} at page ${pageNumber}`);
    alert(`Feature: Open ${filepath} at page ${pageNumber}\nThis would open a PDF viewer in production.`);
}

// Helpers
function formatAnswer(answer) {
    // Convert markdown-like citations to clickable elements
    return answer
        .split('\n')
        .map(line => {
            if (line.trim() === '') return '<br>';
            if (line.startsWith('**')) {
                return `<strong>${line.replace(/\*\*/g, '')}</strong>`;
            }
            return `<p>${line}</p>`;
        })
        .join('');
}

function highlightText(text, query) {
    if (!query) return text;

    const words = query.split(' ').filter(w => w.length > 2);
    let highlighted = text;

    words.forEach(word => {
        const regex = new RegExp(`(${escapeRegex(word)})`, 'gi');
        highlighted = highlighted.replace(regex, '<mark>$1</mark>');
    });

    return highlighted;
}

function escapeRegex(string) {
    return string.replace(/[.*+?^${}()|[\]\\]/g, '\\$&');
}
