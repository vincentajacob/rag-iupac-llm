from langchain_community.vectorstores import FAISS
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain.schema import Document
from sentence_transformers import SentenceTransformer, models
import torch
import json
from pathlib import Path
import logging
import re

class VectorStoreBuilder:
    def __init__(self, config):
        self.config = config

        # Get model name and device from config
        model_name = config['embeddings']['model_name']
        device = config['embeddings'].get('device', 'cpu')

        # Auto-fallback to CPU if CUDA requested but not available
        if device.lower().startswith("cuda") and not torch.cuda.is_available():
            logging.warning("⚠️ CUDA requested but not available. Falling back to CPU.")
            device = "cpu"
	
        '''self.config = config
        self.embeddings = HuggingFaceEmbeddings(
            model_name=config['embeddings']['model_name'],
            model_kwargs={'device': config['embeddings']['device']}
        )'''

	# Special handling for SciBERT (no pooling by default)
        if "scibert" in model_name.lower():
            '''logging.info(f"⚗️ Initializing SciBERT with mean pooling: {model_name}")
            self.embeddings = SentenceTransformer(model_name, device=device)'''

            # Explicitly create SciBERT with mean pooling
            '''word_embedding_model = models.Transformer(model_name)
            pooling_model = models.Pooling(
                word_embedding_model.get_word_embedding_dimension(),
                pooling_mode_mean_tokens=True
            )
            self.embeddings = SentenceTransformer(modules=[word_embedding_model, pooling_model], device=device)'''

            word_emb = models.Transformer(model_name)
            pooling = models.Pooling(
                word_emb.get_word_embedding_dimension(),
                pooling_mode_mean_tokens=True
            )
            sentence_model = SentenceTransformer(modules=[word_emb, pooling], device=device)
            self.use_scibert_directly = True  # Flag for FAISS call

            self.embeddings = HuggingFaceEmbeddings(model=sentence_model)
        else:
            self.embeddings = HuggingFaceEmbeddings(
                model_name=model_name,
                model_kwargs={'device': device}
            )
        
        # Chemistry-specific patterns for better chunking
        self.chemistry_patterns = {
            'units': r'[A-Z][a-z]?\s*(?:mol⁻¹|K⁻¹|m³|Pa|J|N|V|Ω|T|A|cd|lm|lx|Wb|F|H|S|Gy|Sv|Bq|kat)',
            'symbols': r'\b[A-Z][a-z]?\b',
            'formulas': r'(?:[A-Z][a-z]?[0-9]*)+(?:\([A-Z][a-z]?[0-9]*\))?[0-9]*(?:[+-][0-9]*)?',
            'equations': r'(?:[A-Z][a-z]?\s*[=+\-*/()0-9\s]*[A-Z][a-z]?\s*[=+\-*/()0-9\s]*)+'
        }
    
    def load_chunks(self, chunks_path):
        """Load your pre-processed Green Book chunks"""
        with open(chunks_path, 'r') as f:
            data = json.load(f)
        return data.get('chunks', [])
    
    def chunks_to_documents(self, chunks):
        """Convert chunks to LangChain documents with enhanced processing"""
        documents = []
        for i, chunk in enumerate(chunks):
            # Enhanced content processing
            enhanced_content = self._enhance_chunk_content(chunk)
            
            # Create document with enhanced metadata
            doc = Document(
                page_content=enhanced_content,
                metadata={
                    'chunk_id': i,
                    'source': 'green_book',
                    'original_content': chunk.get('content', ''),
                    'source_pdf': chunk.get('source_pdf', 'Unknown'),
                    'equations': chunk.get('equations', []),
                    'units': chunk.get('units', []),
                    'symbols': chunk.get('symbols', []),
                    'chemical_formulas': chunk.get('chemical_formulas', []),
                    **chunk.get('metadata', {})
                }
            )
            documents.append(doc)
        return documents
    
    def _enhance_chunk_content(self, chunk):
        """Enhance chunk content for better retrieval"""
        content = chunk.get('content', '')
        
        # Add chemistry context from extracted entities
        enhanced_parts = [content]
        
        # Add equations if present
        if chunk.get('equations'):
            enhanced_parts.append(f"Equations: {'; '.join(chunk['equations'])}")
        
        # Add units if present
        if chunk.get('units'):
            enhanced_parts.append(f"Units: {'; '.join(chunk['units'])}")
        
        # Add symbols if present
        if chunk.get('symbols'):
            enhanced_parts.append(f"Symbols: {'; '.join(chunk['symbols'])}")
        
        # Add chemical formulas if present
        if chunk.get('chemical_formulas'):
            enhanced_parts.append(f"Chemical Formulas: {'; '.join(chunk['chemical_formulas'])}")
        
        # Combine all parts
        enhanced_content = ' | '.join(enhanced_parts)
        
        # Clean up the content
        enhanced_content = self._clean_content(enhanced_content)
        
        return enhanced_content
    
    def _clean_content(self, content):
        """Clean and normalize content"""
        # Remove excessive whitespace
        content = re.sub(r'\s+', ' ', content)
        
        # Normalize unicode characters
        content = content.replace('×', 'x')
        content = content.replace('−', '-')
        content = content.replace('°', ' degrees ')
        
        # Clean up markdown artifacts
        content = re.sub(r'#+\s*', '', content)
        content = re.sub(r'\|\s*', '', content)
        content = re.sub(r'_{2,}', '', content)
        
        return content.strip()
    
    def build_vectorstore(self, chunks_path, save_path):
        """Build and save vector store with enhanced processing"""
        '''print("Loading chunks...")
        chunks = self.load_chunks(chunks_path)
        
        print("Converting to enhanced documents...")
        documents = self.chunks_to_documents(chunks)
        
        print(f"Building vector store from {len(documents)} enhanced documents...")
        vectorstore = FAISS.from_documents(documents, self.embeddings)
        
        print(f"Saving vector store to {save_path}")
        vectorstore.save_local(save_path)
        
        return vectorstore'''
        
        chunks = self.load_chunks(chunks_path)
        documents = self.chunks_to_documents(chunks)

        if getattr(self, "use_scibert_directly", False):
            # Pass SentenceTransformer object directly to FAISS
            vectorstore = FAISS.from_documents(documents, embedding=self.embeddings)
        else:
            # Standard HuggingFaceEmbeddings path
            vectorstore = FAISS.from_documents(documents, self.embeddings)

        vectorstore.save_local(save_path)
        return vectorstore
        
    def analyze_chunks(self, chunks_path):
        """Analyze chunk quality and content distribution"""
        chunks = self.load_chunks(chunks_path)
        
        print("=== CHUNK ANALYSIS ===")
        print(f"Total chunks: {len(chunks)}")
        
        # Content length analysis
        lengths = [len(chunk.get('content', '')) for chunk in chunks]
        avg_length = sum(lengths) / len(lengths)
        print(f"Average content length: {avg_length:.1f} characters")
        print(f"Min length: {min(lengths)} characters")
        print(f"Max length: {max(lengths)} characters")
        
        # Chemistry entity analysis
        total_equations = sum(len(chunk.get('equations', [])) for chunk in chunks)
        total_units = sum(len(chunk.get('units', [])) for chunk in chunks)
        total_symbols = sum(len(chunk.get('symbols', [])) for chunk in chunks)
        total_formulas = sum(len(chunk.get('chemical_formulas', [])) for chunk in chunks)
        
        print(f"Total equations: {total_equations}")
        print(f"Total units: {total_units}")
        print(f"Total symbols: {total_symbols}")
        print(f"Total chemical formulas: {total_formulas}")
        
        # Sample chunk preview
        if chunks:
            print(f"\nSample chunk content:")
            sample = chunks[0]
            print(f"Chunk ID: {sample.get('chunk_id', 'Unknown')}")
            print(f"Content preview: {sample.get('content', '')[:200]}...")
            print(f"Equations: {sample.get('equations', [])}")
            print(f"Units: {sample.get('units', [])}")
        
        return {
            'total_chunks': len(chunks),
            'avg_length': avg_length,
            'total_equations': total_equations,
            'total_units': total_units,
            'total_symbols': total_symbols,
            'total_formulas': total_formulas
        }
