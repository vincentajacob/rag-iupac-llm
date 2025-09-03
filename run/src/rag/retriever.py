from langchain_community.vectorstores import FAISS
from src.rag.vectorstore_neww import SciBERTEmbeddings
import logging
import re
from typing import List, Dict, Any

class ChemistryRetriever:
    def __init__(self, config, vectorstore_path):
        self.config = config
        self.embeddings = SciBERTEmbeddings(
            model_name=config['embeddings']['model_name'],
            device=config['embeddings']['device']
        )
        self.vectorstore = FAISS.load_local(vectorstore_path, self.embeddings, allow_dangerous_deserialization=True)
        
        # Chemistry-specific keywords for better retrieval
        self.chemistry_keywords = {
            'entropy': ['entropy', 'S', 'J mol⁻¹ K⁻¹', 'joule per mole kelvin'],
            'enthalpy': ['enthalpy', 'H', 'J mol⁻¹', 'joule per mole'],
            'gibbs': ['gibbs', 'G', 'free energy', 'J mol⁻¹'],
            'boltzmann': ['boltzmann', 'kB', 'k', 'J K⁻¹'],
            'gas_constant': ['gas constant', 'R', 'universal gas constant', 'J mol⁻¹ K⁻¹'],
            'mole': ['mole', 'mol', 'amount of substance', 'avogadro'],
            'temperature': ['temperature', 'T', 'kelvin', 'K', 'celsius'],
            'pressure': ['pressure', 'p', 'pascal', 'Pa', 'bar'],
            'volume': ['volume', 'V', 'm³', 'cubic meter', 'liter']
        }
    
    def retrieve(self, query: str, top_k: int = None, use_hybrid: bool = True) -> List[Any]:
        """Retrieve relevant documents using hybrid approach"""
        if top_k is None:
            top_k = self.config['rag']['top_k']
        
        if use_hybrid:
            return self._hybrid_retrieve(query, top_k)
        else:
            return self.vectorstore.similarity_search(query, k=top_k)
    
    def _hybrid_retrieve(self, query: str, top_k: int) -> List[Any]:
        """Hybrid retrieval combining semantic search and keyword matching"""
        # First, get semantic search results
        semantic_docs = self.vectorstore.similarity_search(query, k=top_k * 2)
        
        # Extract chemistry keywords from query
        query_keywords = self._extract_chemistry_keywords(query.lower())
        
        # Score documents based on keyword relevance
        scored_docs = []
        for doc in semantic_docs:
            score = self._calculate_keyword_score(doc.page_content, query_keywords)
            scored_docs.append((doc, score))
        
        # Sort by keyword score and return top_k
        scored_docs.sort(key=lambda x: x[1], reverse=True)
        return [doc for doc, score in scored_docs[:top_k]]
    
    def _extract_chemistry_keywords(self, query: str) -> List[str]:
        """Extract relevant chemistry keywords from query"""
        keywords = []
        for concept, terms in self.chemistry_keywords.items():
            if any(term in query for term in terms):
                keywords.extend(terms)
        return keywords
    
    def _calculate_keyword_score(self, content: str, keywords: List[str]) -> float:
        """Calculate relevance score based on keyword presence"""
        if not keywords:
            return 0.0
        
        content_lower = content.lower()
        matches = sum(1 for keyword in keywords if keyword in content_lower)
        return matches / len(keywords)
    
    def retrieve_by_concept(self, concept: str, top_k: int = None) -> List[Any]:
        """Retrieve documents by specific chemistry concept"""
        if top_k is None:
            top_k = self.config['rag']['top_k']
        
        if concept in self.chemistry_keywords:
            keywords = self.chemistry_keywords[concept]
            query = f"{concept} {' '.join(keywords)}"
            return self._hybrid_retrieve(query, top_k)
        else:
            return self.vectorstore.similarity_search(concept, k=top_k)
    
    def format_context(self, docs: List[Any]) -> str:
        """Format retrieved documents into context with better structure"""
        context_parts = []
        for i, doc in enumerate(docs):
            # Clean and structure the content
            content = self._clean_content(doc.page_content)
            context_parts.append(f"Reference {i+1}:\n{content}")
        return "\n\n".join(context_parts)
    
    def _clean_content(self, content: str) -> str:
        """Clean and structure content for better readability"""
        # Remove excessive whitespace
        content = re.sub(r'\s+', ' ', content)
        
        # Add line breaks for better structure
        content = re.sub(r'([.!?])\s+', r'\1\n', content)
        
        # Clean up markdown artifacts
        content = re.sub(r'#+\s*', '', content)
        content = re.sub(r'\|\s*', '', content)
        
        return content.strip()
    
    def get_chemistry_entities(self, content: str) -> Dict[str, List[str]]:
        """Extract chemistry entities from content"""
        entities = {
            'units': re.findall(r'[A-Z][a-z]?\s*(?:mol⁻¹|K⁻¹|m³|Pa|J|N|V|Ω|T|A|cd|lm|lx|Wb|F|H|S|Gy|Sv|Bq|kat)', content),
            'symbols': re.findall(r'\b[A-Z][a-z]?\b', content),
            'formulas': re.findall(r'(?:[A-Z][a-z]?[0-9]*)+(?:\([A-Z][a-z]?[0-9]*\))?[0-9]*(?:[+-][0-9]*)?', content),
            'equations': re.findall(r'(?:[A-Z][a-z]?\s*[=+\-*/()0-9\s]*[A-Z][a-z]?\s*[=+\-*/()0-9\s]*)+', content)
        }
        return entities
