from .retriever import ChemistryRetriever
from .llama_client_hpc import LLaMAClientHPC
import logging
from typing import Dict

class ChemistryRAGPipeline:
    def __init__(self, config, vectorstore_path):
        self.config = config
        self.retriever = ChemistryRetriever(config, vectorstore_path)
        self.llama_client_hpc = LLaMAClientHPC(config)
        
    def create_chemistry_prompt(self, question: str, context: str) -> str:
        """Create specialized prompt for chemistry questions with model-specific optimization"""
        model_type = self.config['model'].get('model_type', 'default')
        citation_boost = self.config['model'].get('citation_boost', False)
        
        if model_type == "qwen2" and citation_boost:
            # Qwen2-optimized prompt for better citation behavior
            system_prompt = """You are a chemistry expert assistant. Your CRITICAL task is to answer chemistry questions using ONLY the provided IUPAC Green Book information. You MUST follow these STRICT rules:

1. **ALWAYS cite your sources** - Every piece of information MUST be attributed to the Green Book
2. **Use proper IUPAC notation** (e.g., J mol⁻¹ K⁻¹, not J/mol/K)
3. **Include proper scientific symbols and formatting**
4. **Be precise with units and symbols**
5. **NEVER make up information** - only use what's provided in the context
6. **Structure EVERY response** with this format:
   - Start with: "According to the IUPAC Green Book..."
   - Include: "The Green Book defines..."
   - End with: "This information comes directly from the Green Book source."

7. **Citation examples you MUST use**:
   - "According to the IUPAC Green Book, [information]"
   - "The Green Book defines [concept] as [definition]"
   - "Based on the Green Book information, [explanation]"
   - "The Green Book states that [fact]"

8. **If you cannot find information in the context, say**: "The Green Book context provided does not contain specific information about [topic]."

Remember: Your primary goal is to demonstrate that you are using the Green Book source, not generating creative answers."""

            user_prompt = f"""Using ONLY the following information from the IUPAC Green Book:

{context}

Question: {question}

**CRITICAL INSTRUCTIONS FOR QWEN2:**
1. You MUST cite the Green Book source in EVERY sentence that contains information
2. Begin with "According to the IUPAC Green Book" or "The Green Book defines"
3. Use phrases like "The Green Book states", "Based on the Green Book", "The Green Book information shows"
4. Structure your answer to clearly show you're using the provided source
5. Do not add any information not present in the Green Book context
6. Provide an accurate answer using proper IUPAC standards and notation

Your response must demonstrate clear source attribution throughout."""

        elif model_type == "gemma" and citation_boost:
            # Gemma-optimized prompt for better citation behavior
            system_prompt = """You are a chemistry expert assistant. Your task is to answer chemistry questions using ONLY the provided IUPAC Green Book information. Follow these strict rules:

1. ALWAYS cite your sources - mention "Green Book" or "IUPAC Green Book" when using information
2. Use proper IUPAC notation (e.g., J mol⁻¹ K⁻¹, not J/mol/K)
3. Include proper scientific symbols and formatting
4. Be precise with units and symbols
5. If information comes from the Green Book, explicitly state "According to the IUPAC Green Book" or "The Green Book defines"
6. Do not make up information - only use what's provided in the context
7. Structure your response: Definition + Source Citation + Explanation + Units/Notation"""

            user_prompt = f"""Using ONLY the following information from the IUPAC Green Book:

{context}

Question: {question}

IMPORTANT: You MUST cite the Green Book source in your answer. Begin relevant statements with phrases like "According to the IUPAC Green Book" or "The Green Book defines". Provide an accurate answer using proper IUPAC standards and notation."""

        else:
            # Standard prompt for other models
            system_prompt = """You are a chemistry expert assistant. Use the provided IUPAC Green Book information to give accurate answers following these rules:

1. Use proper IUPAC notation (e.g., J mol⁻¹ K⁻¹, not J/mol/K)
2. Include proper scientific symbols and formatting
3. If information comes from the Green Book, mention it
4. Be precise with units and symbols
5. If you're unsure, state your uncertainty clearly"""

            user_prompt = f"""Based on the following information from the IUPAC Green Book:

{context}

Question: {question}

Please provide an accurate answer using proper IUPAC standards and notation."""

        return system_prompt, user_prompt
    
    def query(self, question: str) -> Dict:
        """Main RAG query method"""
        try:
            # Retrieve relevant documents
            relevant_docs = self.retriever.retrieve(question)
            context = self.retriever.format_context(relevant_docs)
            
            # Create prompts
            system_prompt, user_prompt = self.create_chemistry_prompt(question, context)
            
            # Generate response using the correct attribute name
            response = self.llama_client_hpc.generate_response(user_prompt, system_prompt)
            
            return {
                'question': question,
                'context': context,
                'response': response,
                'retrieved_docs': relevant_docs,  # Return actual docs, not length
                'sources': [doc.metadata for doc in relevant_docs] if relevant_docs else [],
                'processing_time': 0  # Add placeholder for processing time
            }
        except Exception as e:
            logging.error(f"Error in RAG query: {e}")
            return {
                'question': question,
                'context': '',
                'response': f"Error: {str(e)}",
                'retrieved_docs': [],
                'sources': [],
                'processing_time': 0
            }
    
    def query_base_model(self, question: str) -> str:
        """Query base model without RAG for comparison"""
        try:
            prompt = f"Question: {question}\n\nPlease provide an accurate chemistry answer with proper units and notation."
            response = self.llama_client_hpc.generate_response(prompt)
            
            # Ensure we always return a string
            if response is None:
                return "Error: No response from base model"
            elif isinstance(response, str):
                return response
            else:
                return str(response)
                
        except Exception as e:
            logging.error(f"Error in base model query: {e}")
            return f"Error: Could not get response from base model - {str(e)}"
