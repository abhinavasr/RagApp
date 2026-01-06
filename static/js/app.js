// API Base URL
const API_BASE = '/api';

// DOM Elements
const uploadArea = document.getElementById('uploadArea');
const fileInput = document.getElementById('fileInput');
const uploadStatus = document.getElementById('uploadStatus');
const documentsList = document.getElementById('documentsList');
const refreshBtn = document.getElementById('refreshBtn');
const searchInput = document.getElementById('searchInput');
const searchBtn = document.getElementById('searchBtn');
const searchResults = document.getElementById('searchResults');
const queryInput = document.getElementById('queryInput');
const queryBtn = document.getElementById('queryBtn');
const queryResults = document.getElementById('queryResults');

// Initialize
document.addEventListener('DOMContentLoaded', () => {
    loadDocuments();
    setupEventListeners();
});

// Event Listeners
function setupEventListeners() {
    // Upload area click
    uploadArea.addEventListener('click', () => fileInput.click());

    // File input change
    fileInput.addEventListener('change', handleFileSelect);

    // Drag and drop
    uploadArea.addEventListener('dragover', (e) => {
        e.preventDefault();
        uploadArea.classList.add('dragover');
    });

    uploadArea.addEventListener('dragleave', () => {
        uploadArea.classList.remove('dragover');
    });

    uploadArea.addEventListener('drop', (e) => {
        e.preventDefault();
        uploadArea.classList.remove('dragover');
        const files = e.dataTransfer.files;
        if (files.length > 0) {
            handleFileUpload(files[0]);
        }
    });

    // Refresh button
    refreshBtn.addEventListener('click', loadDocuments);

    // Search button
    searchBtn.addEventListener('click', performSearch);
    searchInput.addEventListener('keypress', (e) => {
        if (e.key === 'Enter') performSearch();
    });

    // Query button
    queryBtn.addEventListener('click', performQuery);
}

// Handle file selection
function handleFileSelect(e) {
    const file = e.target.files[0];
    if (file) {
        handleFileUpload(file);
    }
}

// Upload file
async function handleFileUpload(file) {
    const formData = new FormData();
    formData.append('file', file);

    showStatus(uploadStatus, 'Uploading and processing document...', 'info');

    try {
        const response = await fetch(`${API_BASE}/upload`, {
            method: 'POST',
            body: formData
        });

        const data = await response.json();

        if (response.ok) {
            showStatus(uploadStatus, `✓ ${data.message}`, 'success');
            loadDocuments();
            fileInput.value = '';
        } else {
            showStatus(uploadStatus, `✗ Error: ${data.error}`, 'error');
        }
    } catch (error) {
        showStatus(uploadStatus, `✗ Error: ${error.message}`, 'error');
    }
}

// Load documents list
async function loadDocuments() {
    try {
        const response = await fetch(`${API_BASE}/documents`);
        const data = await response.json();

        if (response.ok) {
            displayDocuments(data.documents);
        } else {
            documentsList.innerHTML = `<p class="status error">Error loading documents: ${data.error}</p>`;
        }
    } catch (error) {
        documentsList.innerHTML = `<p class="status error">Error loading documents: ${error.message}</p>`;
    }
}

// Display documents
function displayDocuments(documents) {
    if (documents.length === 0) {
        documentsList.innerHTML = '<p class="status info">No documents uploaded yet.</p>';
        return;
    }

    documentsList.innerHTML = documents.map(doc => `
        <div class="document-item">
            <h3>📄 ${doc.filename}</h3>
            <p><strong>Type:</strong> ${doc.file_type.toUpperCase()}</p>
            <p><strong>Uploaded:</strong> ${new Date(doc.upload_date).toLocaleString()}</p>
            <p><strong>Chunks:</strong> ${doc.total_chunks}</p>
            <p><a href="/documents/${doc.filename}" target="_blank" class="document-link">View Document →</a></p>
        </div>
    `).join('');
}

// Perform search
async function performSearch() {
    const query = searchInput.value.trim();

    if (!query) {
        showStatus(searchResults, 'Please enter a search query', 'error');
        return;
    }

    searchResults.innerHTML = '<div class="status info"><span class="loading"></span> Searching...</div>';

    try {
        const response = await fetch(`${API_BASE}/search`, {
            method: 'POST',
            headers: {
                'Content-Type': 'application/json'
            },
            body: JSON.stringify({ query, top_k: 10 })
        });

        const data = await response.json();

        if (response.ok) {
            displaySearchResults(data.results);
        } else {
            showStatus(searchResults, `Error: ${data.error}`, 'error');
        }
    } catch (error) {
        showStatus(searchResults, `Error: ${error.message}`, 'error');
    }
}

// Display search results
function displaySearchResults(results) {
    if (results.length === 0) {
        searchResults.innerHTML = '<p class="status info">No results found.</p>';
        return;
    }

    searchResults.innerHTML = `
        <h3>Found ${results.length} results:</h3>
        ${results.map(result => `
            <div class="result-item">
                <h3>📄 ${result.filename}</h3>
                <div class="result-content">${escapeHtml(result.content.substring(0, 300))}${result.content.length > 300 ? '...' : ''}</div>
                <div class="result-meta">
                    <span>Page: ${result.page_number || 'N/A'}</span>
                    <span class="score">Similarity: ${(result.similarity_score * 100).toFixed(1)}%</span>
                    <span><a href="/documents/${result.filename}" target="_blank" class="document-link">View Document →</a></span>
                </div>
            </div>
        `).join('')}
    `;
}

// Perform RAG query
async function performQuery() {
    const question = queryInput.value.trim();

    if (!question) {
        showStatus(queryResults, 'Please enter a question', 'error');
        return;
    }

    queryResults.innerHTML = '<div class="status info"><span class="loading"></span> Generating answer...</div>';

    try {
        const response = await fetch(`${API_BASE}/query`, {
            method: 'POST',
            headers: {
                'Content-Type': 'application/json'
            },
            body: JSON.stringify({ question, top_k: 5 })
        });

        const data = await response.json();

        if (response.ok) {
            displayQueryResults(data);
        } else {
            showStatus(queryResults, `Error: ${data.error}`, 'error');
        }
    } catch (error) {
        showStatus(queryResults, `Error: ${error.message}`, 'error');
    }
}

// Display query results
function displayQueryResults(data) {
    queryResults.innerHTML = `
        <div class="answer-box">
            <h3>💡 Answer:</h3>
            <div class="answer-content">${escapeHtml(data.answer).replace(/\n/g, '<br>')}</div>
        </div>
        ${data.sources.length > 0 ? `
            <div class="sources-section">
                <h4>📚 Sources:</h4>
                ${data.sources.map(source => `
                    <div class="result-item">
                        <h3>📄 ${source.filename}</h3>
                        <div class="result-content">${escapeHtml(source.content)}</div>
                        <div class="result-meta">
                            <span>Page: ${source.page_number || 'N/A'}</span>
                            <span class="score">Relevance: ${(source.similarity_score * 100).toFixed(1)}%</span>
                            <span><a href="/documents/${source.filename}" target="_blank" class="document-link">View Document →</a></span>
                        </div>
                    </div>
                `).join('')}
            </div>
        ` : ''}
    `;
}

// Show status message
function showStatus(element, message, type) {
    element.innerHTML = `<div class="status ${type}">${message}</div>`;
}

// Escape HTML
function escapeHtml(text) {
    const map = {
        '&': '&amp;',
        '<': '&lt;',
        '>': '&gt;',
        '"': '&quot;',
        "'": '&#039;'
    };
    return text.replace(/[&<>"']/g, m => map[m]);
}
