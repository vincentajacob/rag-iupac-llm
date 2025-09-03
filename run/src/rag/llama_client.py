import requests
import json
from typing import Dict, Optional
import logging

class LLaMAClient:
    def __init__(self, config):
        self.config = config
        self.base_url = config['model']['base_url']
        self.model_name = config['model']['name']
    
    def generate_response(self, prompt: str, system_prompt: Optional[str] = None) -> str:
        """Generate response from LLaMA via Ollama"""
        
        if system_prompt:
            full_prompt = f"{system_prompt}\n\n{prompt}"
        else:
            full_prompt = prompt
        
        payload = {
            "model": self.model_name,
            "prompt": full_prompt,
            "stream": False,
            "options": {
                "temperature": self.config['model']['temperature'],
                "num_predict": self.config['model']['max_tokens']
            }
        }
        
        try:
            response = requests.post(
                f"{self.base_url}/api/generate",
                json=payload,
                timeout=120
            )
            response.raise_for_status()
            return response.json()['response']
        
        except requests.exceptions.RequestException as e:
            logging.error(f"Error calling LLaMA API: {e}")
            return f"Error: Could not get response from LLaMA - {str(e)}"
    
    def test_connection(self):
        """Test if LLaMA/Ollama is responding"""
        try:
            test_response = self.generate_response("Hello, respond with 'OK' if you can read this.")
            return "OK" in test_response or "ok" in test_response.lower()
        except:
            return False

