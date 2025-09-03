#!/usr/bin/env python3
"""
Simple RAG Pipeline Test Script
Tests the basic functionality of the RAG pipeline
"""

import sys
from pathlib import Path

# Add src to path
sys.path.append(str(Path(__file__).parent / "src"))

from utils.config import load_config_hpc
from rag.pipeline import ChemistryRAGPipeline

def test_rag_pipeline():
    """Test basic RAG pipeline functionality"""
    print("🧪 Testing RAG Pipeline")
    print("=" * 50)
    
    try:
        # Load config
        config = load_config_hpc()
        print("✅ Config loaded")
        
        # Initialize pipeline
        vectorstore_path = config['data']['vectorstore_path']
        print(f"📚 Using vectorstore: {vectorstore_path}")
        
        pipeline = ChemistryRAGPipeline(config, vectorstore_path)
        print("✅ Pipeline initialized")
        
        # Test connection
        print("🔌 Testing LLaMA connection...")
        if pipeline.llama_client_hpc.test_connection():
            print("✅ LLaMA connection successful")
        else:
            print("❌ LLaMA connection failed")
            return False
        
        # Test simple query
        print("🔍 Testing simple query...")
        test_question = "What is entropy?"
        
        try:
            result = pipeline.query(test_question)
            print("✅ Query successful")
            print(f"   Response length: {len(result['response']) if result['response'] else 0}")
            print(f"   Retrieved docs: {len(result.get('retrieved_docs', []))}")
            print(f"   Sources: {len(result.get('sources', []))}")
            
            if result['response'] and not result['response'].startswith('Error'):
                print("✅ RAG pipeline working correctly!")
                return True
            else:
                print(f"❌ RAG response contains error: {result['response']}")
                return False
                
        except Exception as e:
            print(f"❌ Query failed: {e}")
            import traceback
            traceback.print_exc()
            return False
            
    except Exception as e:
        print(f"❌ Test failed: {e}")
        import traceback
        traceback.print_exc()
        return False

def main():
    """Main test function"""
    success = test_rag_pipeline()
    
    if success:
        print("\n🎉 RAG pipeline test successful!")
        print("   You can now run the full experiment")
    else:
        print("\n❌ RAG pipeline test failed!")
        print("   Check the error messages above")
    
    return success

if __name__ == "__main__":
    main()
