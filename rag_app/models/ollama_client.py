"""
Ollama client for LLM interactions
"""
import os
from typing import List, Dict, Optional
import ollama


class OllamaClient:
    """Client for interacting with Ollama LLM"""

    def __init__(self, host: str = None, model: str = None):
        self.host = host or os.getenv('OLLAMA_HOST', 'localhost:11434')
        self.model = model or os.getenv('OLLAMA_MODEL', 'qwen2.5:3b')

        # Configure ollama client
        self.client = ollama.Client(host=f"http://{self.host}")

    def test_connection(self) -> bool:
        """Test connection to Ollama server"""
        try:
            models = self.client.list()
            print(f"✓ Connected to Ollama at {self.host}")
            print(f"Available models: {[m['name'] for m in models['models']]}")
            return True
        except Exception as e:
            print(f"✗ Failed to connect to Ollama: {e}")
            return False

    def generate_response(self, prompt: str, context: Optional[List[str]] = None,
                          sources: Optional[List[Dict]] = None, stream: bool = False) -> str:
        """
        Generate a response from the LLM with citation support

        Args:
            prompt: User query
            context: List of relevant document chunks for context
            sources: List of source metadata dicts
            stream: Whether to stream the response

        Returns:
            Generated response text
        """
        # Build the full prompt with context and citation instructions
        if context:
            # Build context with source references
            context_parts = []
            for i, doc in enumerate(context):
                source_info = ""
                if sources and i < len(sources):
                    source = sources[i]
                    filename = source.get('filename', 'Unknown')
                    page = source.get('page_number', 'N/A')
                    source_info = f" [Source: {filename}, Page: {page}]"

                context_parts.append(f"Document {i+1}{source_info}:\n{doc}")

            context_text = "\n\n".join(context_parts)

            full_prompt = f"""You are a helpful assistant that answers questions based on provided documents.

IMPORTANT INSTRUCTIONS:
1. Answer the question using ONLY the information from the provided documents
2. ALWAYS cite your sources by mentioning the document number and source information
3. Use this format for citations: [Document X: filename, Page Y]
4. Every factual statement should have a citation
5. If the answer cannot be found in the provided documents, clearly state that

Context Documents:
{context_text}

User Question: {prompt}

Answer (with citations):"""
        else:
            full_prompt = prompt

        try:
            if stream:
                # Streaming response
                response_text = ""
                for chunk in self.client.chat(
                    model=self.model,
                    messages=[{'role': 'user', 'content': full_prompt}],
                    stream=True
                ):
                    content = chunk['message']['content']
                    print(content, end='', flush=True)
                    response_text += content
                print()  # New line after streaming
                return response_text
            else:
                # Non-streaming response
                response = self.client.chat(
                    model=self.model,
                    messages=[{'role': 'user', 'content': full_prompt}]
                )
                return response['message']['content']

        except Exception as e:
            return f"Error generating response: {e}"

    def generate_simple_response(self, prompt: str, stream: bool = False) -> str:
        """
        Generate a simple response without RAG context
        """
        return self.generate_response(prompt, context=None, stream=stream)
