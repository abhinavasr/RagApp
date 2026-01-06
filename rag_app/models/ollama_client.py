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
                          stream: bool = False) -> str:
        """
        Generate a response from the LLM

        Args:
            prompt: User query
            context: List of relevant document chunks for context
            stream: Whether to stream the response

        Returns:
            Generated response text
        """
        # Build the full prompt with context
        if context:
            context_text = "\n\n".join([f"Document {i+1}:\n{doc}" for i, doc in enumerate(context)])
            full_prompt = f"""You are a helpful assistant that answers questions based on the provided documents.

Context Documents:
{context_text}

User Question: {prompt}

Please answer the question based on the context provided above. If the answer cannot be found in the context, say so."""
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
