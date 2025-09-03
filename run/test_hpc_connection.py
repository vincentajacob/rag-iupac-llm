#!/usr/bin/env python3
"""
HPC Connection Test Script
Tests connectivity to Ollama on HPC and provides detailed diagnosis
"""

import logging
import sys
from pathlib import Path

# Add src to path
sys.path.append(str(Path(__file__).parent / "src"))

from utils.config import load_config_hpc
from rag.llama_client_hpc import LLaMAClientHPC

def test_hpc_connection():
    """Test HPC connection and provide diagnosis"""
    print("🔧 HPC Connection Test for Chemistry RAG Pipeline")
    print("=" * 60)
    
    try:
        # Load HPC config
        config = load_config_hpc()
        print(f"✅ Config loaded successfully")
        print(f"   Model: {config['model']['name']}")
        print(f"   Base URL: {config['model']['base_url']}")
        print(f"   Timeout: {config['model'].get('timeout', 300)}s")
        print(f"   Retry attempts: {config['model'].get('retry_attempts', 3)}")
        
        # Create HPC client
        client = LLaMAClientHPC(config)
        print(f"\n✅ HPC client created")
        
        # Test connectivity
        print(f"\n🔍 Testing HPC connectivity...")
        available_nodes = client.find_available_nodes()
        
        if available_nodes:
            print(f"✅ Found {len(available_nodes)} available Ollama nodes:")
            for i, node in enumerate(available_nodes, 1):
                print(f"   {i}. {node}")
        else:
            print(f"❌ No available Ollama nodes found")
            print(f"\n🔧 Troubleshooting steps:")
            print(f"   1. Check if Ollama is running on HPC")
            print(f"   2. Verify node names in config_hpc.yaml")
            print(f"   3. Check network connectivity")
            print(f"   4. Verify Ollama port (default: 11434)")
            return False
        
        # Test model availability
        print(f"\n🔍 Checking model availability...")
        if client.check_model_availability():
            print(f"✅ Model {config['model']['name']} is available")
        else:
            print(f"❌ Model {config['model']['name']} not found")
            print(f"\n🔧 Troubleshooting steps:")
            print(f"   1. Pull the model: ollama pull {config['model']['name']}")
            print(f"   2. Check available models: ollama list")
            print(f"   3. Verify model name spelling")
            return False
        
        # Test actual connection
        print(f"\n🔍 Testing actual connection...")
        if client.test_connection():
            print(f"✅ Connection test successful!")
            print(f"   Working node: {client.base_url}")
            return True
        else:
            print(f"❌ Connection test failed")
            return False
            
    except Exception as e:
        print(f"❌ Error during testing: {e}")
        return False

def diagnose_issues():
    """Provide detailed diagnosis"""
    print(f"\n🔍 Detailed Diagnosis")
    print("=" * 60)
    
    try:
        config = load_config_hpc()
        client = LLaMAClientHPC(config)
        
        diagnosis = client.diagnose_connection_issues()
        print(diagnosis)
        
    except Exception as e:
        print(f"❌ Diagnosis failed: {e}")

def show_hpc_setup_guide():
    """Show HPC setup guide"""
    print(f"\n📚 HPC Setup Guide")
    print("=" * 60)
    
    print(f"1. UPDATE CONFIG:")
    print(f"   Edit src/utils/config_hpc.yaml:")
    print(f"   - Set base_url to your HPC node")
    print(f"   - Add compute node names")
    print(f"   - Configure authentication if needed")
    
    print(f"\n2. VERIFY OLLAMA:")
    print(f"   On HPC, check if Ollama is running:")
    print(f"   $ ps aux | grep ollama")
    print(f"   $ netstat -tlnp | grep 11434")
    
    print(f"\n3. TEST CONNECTIVITY:")
    print(f"   Test basic connectivity:")
    print(f"   $ ping your-compute-node")
    print(f"   $ telnet your-compute-node 11434")
    
    print(f"\n4. CHECK MODEL:")
    print(f"   Verify model is available:")
    print(f"   $ ollama list")
    print(f"   $ ollama pull llama3.3:70b")
    
    print(f"\n5. RUN TEST:")
    print(f"   $ python test_hpc_connection.py")

def main():
    """Main test function"""
    logging.basicConfig(level=logging.INFO)
    
    # Test connection
    success = test_hpc_connection()
    
    if not success:
        print(f"\n❌ Connection test failed. Running diagnosis...")
        diagnose_issues()
        show_hpc_setup_guide()
    else:
        print(f"\n🎉 HPC connection successful!")
        print(f"   You can now run the RAG pipeline on HPC")
    
    return success

if __name__ == "__main__":
    main()

