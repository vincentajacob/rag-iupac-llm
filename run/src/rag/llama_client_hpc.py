import requests
import json
import time
import logging
from typing import Dict, Optional, List
from urllib.parse import urlparse
import socket

class LLaMAClientHPC:
    """Enhanced LLaMA client for HPC environments"""
    
    def __init__(self, config):
        self.config = config
        self.base_url = config['model']['base_url']
        self.model_name = config['model']['name']
        self.timeout = config['model'].get('timeout', 300)
        self.retry_attempts = config['model'].get('retry_attempts', 3)
        
        # HPC-specific settings
        self.hpc_config = config.get('hpc', {})
        self.verify_ssl = self.hpc_config.get('verify_ssl', False)
        self.proxy = self.hpc_config.get('proxy', None)
        
        # Connection testing
        self.connection_tested = False
        self.available_nodes = []
        
    def test_node_connectivity(self, node_url: str) -> bool:
        """Test if a specific node is reachable"""
        try:
            parsed = urlparse(node_url)
            host = parsed.hostname
            port = parsed.port or 11434
            
            # Test socket connection
            sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
            sock.settimeout(5)
            result = sock.connect_ex((host, port))
            sock.close()
            
            if result == 0:
                # Test HTTP endpoint
                response = requests.get(f"{node_url}/api/tags", timeout=10, verify=self.verify_ssl)
                return response.status_code == 200
            return False
            
        except Exception as e:
            logging.warning(f"Node {node_url} connectivity test failed: {e}")
            return False
    
    def find_available_nodes(self) -> List[str]:
        """Find available Ollama nodes on the HPC"""
        available_nodes = []
        
        # Test current base URL
        if self.test_node_connectivity(self.base_url):
            available_nodes.append(self.base_url)
        
        # Test alternative nodes from config
        for node in self.hpc_config.get('compute_nodes', []):
            node_url = f"http://{node}:{self.hpc_config.get('ollama_port', 11434)}"
            if self.test_node_connectivity(node_url):
                available_nodes.append(node_url)
        
        # Test localhost as fallback
        localhost_url = "http://localhost:11434"
        if self.test_node_connectivity(localhost_url):
            available_nodes.append(localhost_url)
        
        self.available_nodes = available_nodes
        return available_nodes
    
    def get_working_node(self) -> str:
        """Get a working node URL"""
        if not self.available_nodes:
            self.find_available_nodes()
        
        if self.available_nodes:
            return self.available_nodes[0]
        else:
            raise ConnectionError("No available Ollama nodes found on HPC")
    
    def generate_response(self, prompt: str, system_prompt: Optional[str] = None) -> str:
        """Generate response from LLaMA via Ollama with HPC retry logic"""
        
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
        
        # Try multiple nodes with retry logic
        for attempt in range(self.retry_attempts):
            try:
                # Get working node
                working_url = self.get_working_node()
                
                # Make request
                response = requests.post(
                    f"{working_url}/api/generate",
                    json=payload,
                    timeout=self.timeout,
                    verify=self.verify_ssl,
                    proxies={'http': self.proxy, 'https': self.proxy} if self.proxy else None
                )
                response.raise_for_status()
                
                # Success - update base URL to working node
                if working_url != self.base_url:
                    logging.info(f"Switched to working node: {working_url}")
                    self.base_url = working_url
                
                return response.json()['response']
                
            except requests.exceptions.RequestException as e:
                logging.error(f"Attempt {attempt + 1} failed on {self.base_url}: {e}")
                
                if attempt < self.retry_attempts - 1:
                    # Try to find new working node
                    try:
                        self.find_available_nodes()
                        time.sleep(2 ** attempt)  # Exponential backoff
                    except Exception as retry_e:
                        logging.error(f"Retry attempt failed: {retry_e}")
                else:
                    return f"Error: Could not get response from LLaMA after {self.retry_attempts} attempts - {str(e)}"
        
        return "Error: All retry attempts failed"
    
    def test_connection(self) -> bool:
        """Test if LLaMA/Ollama is responding on HPC"""
        try:
            # Find available nodes first
            available_nodes = self.find_available_nodes()
            
            if not available_nodes:
                logging.error("No available Ollama nodes found on HPC")
                return False
            
            logging.info(f"Found {len(available_nodes)} available Ollama nodes: {available_nodes}")
            
            # Test with a simple prompt
            test_response = self.generate_response("Hello, respond with 'OK' if you can read this.")
            success = "OK" in test_response or "ok" in test_response.lower()
            
            if success:
                logging.info(f"Successfully connected to Ollama on HPC at {self.base_url}")
            else:
                logging.warning(f"Connection test response: {test_response}")
            
            return success
            
        except Exception as e:
            logging.error(f"HPC connection test failed: {e}")
            return False
    
    def get_model_info(self) -> Dict:
        """Get information about available models on HPC"""
        try:
            working_url = self.get_working_node()
            response = requests.get(f"{working_url}/api/tags", timeout=30, verify=self.verify_ssl)
            response.raise_for_status()
            return response.json()
        except Exception as e:
            logging.error(f"Failed to get model info: {e}")
            return {}
    
    def check_model_availability(self) -> bool:
        """Check if the specified model is available on HPC"""
        try:
            models = self.get_model_info()
            available_models = [model.get('name', '') for model in models.get('models', [])]
            
            if self.model_name in available_models:
                logging.info(f"Model {self.model_name} is available on HPC")
                return True
            else:
                logging.warning(f"Model {self.model_name} not found. Available models: {available_models}")
                return False
                
        except Exception as e:
            logging.error(f"Failed to check model availability: {e}")
            return False
    
    def diagnose_connection_issues(self) -> str:
        """Provide detailed diagnosis of connection issues"""
        diagnosis = []
        
        # Test basic connectivity
        try:
            available_nodes = self.find_available_nodes()
            if available_nodes:
                diagnosis.append(f"✅ Found {len(available_nodes)} available Ollama nodes")
                for node in available_nodes:
                    diagnosis.append(f"   - {node}")
            else:
                diagnosis.append("❌ No available Ollama nodes found")
        except Exception as e:
            diagnosis.append(f"❌ Error finding nodes: {e}")
        
        # Test model availability
        if self.check_model_availability():
            diagnosis.append(f"✅ Model {self.model_name} is available")
        else:
            diagnosis.append(f"❌ Model {self.model_name} not found")
        
        # Test actual connection
        if self.test_connection():
            diagnosis.append("✅ Connection test successful")
        else:
            diagnosis.append("❌ Connection test failed")
        
        return "\n".join(diagnosis)

