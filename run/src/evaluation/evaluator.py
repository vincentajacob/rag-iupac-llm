import re
from typing import Dict, List, Any

class ChemistryEvaluator:
    def __init__(self):
        self.unit_patterns = {
            'proper_notation': r'mol⁻¹|K⁻¹|Pa|J\s+mol⁻¹\s+K⁻¹|g\s+mol⁻¹|m\s+s⁻¹',
            'improper_notation': r'mol\*\*-1|/mol/K|mol\^-1|g/mol'
        }
        
        self.iupac_symbols = ['H', 'G', 'S', 'R', 'T', 'p', 'V', 'n', 'NA', 'F', 'A', 'Re', 'γ', 'σ', 'ν', 'η', 'ρ', 'D']
        
    def evaluate_response(self, question_data: Dict, base_response: str, rag_response: str) -> Dict:
        """Evaluate both responses against criteria"""
        
        base_score = self._score_response(base_response, question_data)
        rag_score = self._score_response(rag_response, question_data)
        
        return {
            'question_id': question_data.get('id', 'unknown'),
            'category': question_data.get('category', 'unknown'),
            'difficulty': question_data.get('difficulty', 'unknown'),
            'question': question_data.get('question', ''),
            'base_response': base_response,
            'rag_response': rag_response,
            'base_score': base_score,
            'rag_score': rag_score,
            'improvement': rag_score['total'] - base_score['total'],
            'rag_cites_source': self._cites_green_book(rag_response),
            'keyword_coverage': self._calculate_keyword_coverage(rag_response, question_data.get('expected_keywords', [])),
            'response_quality': self._assess_response_quality(rag_response)
        }
    
    def _score_response(self, response: str, question_data: Dict) -> Dict:
        """Score individual response"""
        # Ensure response is a string
        if response is None:
            response = ""
        elif not isinstance(response, str):
            response = str(response)
        
        score = {
            'units_correct': self._check_units(response),
            'symbols_correct': self._check_symbols(response), 
            'completeness': min(len(response) / 150, 1.0),  # Normalize length, expect longer responses
            'contains_keywords': self._check_keywords(response, question_data.get('expected_keywords', [])),
            'mathematical_accuracy': self._check_mathematical_expressions(response),
            'scientific_notation': self._check_scientific_notation(response)
        }
        score['total'] = sum(score.values()) / len(score)
        return score
    
    def _check_units(self, text: str) -> float:
        """Check for proper unit notation"""
        # Ensure text is a string
        if not isinstance(text, str):
            text = str(text) if text is not None else ""
        
        if re.search(self.unit_patterns['proper_notation'], text):
            return 1.0
        elif re.search(self.unit_patterns['improper_notation'], text):
            return 0.5  # Partial credit for correct units, wrong notation
        return 0.0
    
    def _check_symbols(self, text: str) -> float:
        """Check for IUPAC symbols"""
        # Ensure text is a string
        if not isinstance(text, str):
            text = str(text) if text is not None else ""
        
        found_symbols = sum(1 for symbol in self.iupac_symbols if f' {symbol} ' in text or f' {symbol}.' in text or f'({symbol})' in text)
        return min(found_symbols / 3, 1.0)  # Normalize to max 3 symbols
    
    def _check_keywords(self, text: str, keywords: List[str]) -> float:
        """Check for expected keywords"""
        if not keywords:
            return 1.0
        
        # Ensure text is a string
        if not isinstance(text, str):
            text = str(text) if text is not None else ""
        
        # Normalize text and keywords for comparison
        text_lower = text.lower()
        found = 0
        
        for keyword in keywords:
            # Handle mathematical expressions and special characters
            if any(char in keyword for char in ['=', '×', '⁻', '°', '⊖']):
                # For mathematical expressions, check if key parts are present
                key_parts = re.findall(r'[a-zA-Z0-9]+', keyword)
                if all(part.lower() in text_lower for part in key_parts):
                    found += 1
            else:
                # For regular keywords, check if they appear
                if keyword.lower() in text_lower:
                    found += 1
        
        return found / len(keywords)
    
    def _check_mathematical_expressions(self, text: str) -> float:
        """Check for mathematical expressions and formulas"""
        # Ensure text is a string
        if not isinstance(text, str):
            text = str(text) if text is not None else ""
        
        # Look for mathematical patterns
        math_patterns = [
            r'[A-Z]\s*=\s*[A-Z]\s*[+\-]\s*[A-Z]',  # A = B + C
            r'[A-Z]\s*=\s*[A-Z]\s*[+\-]\s*[A-Z]\s*[+\-]\s*[A-Z]',  # A = B + C - D
            r'[A-Z]\s*=\s*[A-Z]\s*[+\-]\s*[A-Z]\s*[+\-]\s*[A-Z]\s*[+\-]\s*[A-Z]',  # A = B + C - D + E
            r'[A-Z][a-z]?\s*=\s*[A-Z][a-z]?\s*[+\-]\s*[A-Z][a-z]?\s*[+\-]\s*[A-Z][a-z]?',  # Cp = Cv + R
        ]
        
        for pattern in math_patterns:
            if re.search(pattern, text):
                return 1.0
        
        return 0.0
    
    def _check_scientific_notation(self, text: str) -> float:
        """Check for scientific notation and numerical values"""
        # Ensure text is a string
        if not isinstance(text, str):
            text = str(text) if text is not None else ""
        
        # Look for scientific notation patterns
        sci_patterns = [
            r'\d+\s*×\s*10\^?[+-]?\d+',  # 6.022 × 10^23
            r'\d+\s*×\s*10\^?[+-]?\d+',  # 6.022 × 10^23
            r'\d+\s*\.\s*\d+\s*×\s*10\^?[+-]?\d+',  # 6.022 140 76 × 10^23
            r'\d+\s*\.\s*\d+\s*×\s*10\^?[+-]?\d+',  # 6.022 140 76 × 10^23
        ]
        
        for pattern in sci_patterns:
            if re.search(pattern, text):
                return 1.0
        
        return 0.0
    
    def _cites_green_book(self, text: str) -> bool:
        """Check if response cites Green Book - enhanced for Qwen2 and other models"""
        # Ensure text is a string
        if not isinstance(text, str):
            text = str(text) if text is not None else ""
        
        # Enhanced citation patterns for better detection
        citations = [
            # Standard citations
            'green book', 'iupac', 'green book section', 'according to iupac',
            'iupac green book', 'green book defines', 'green book states',
            'section', 'chapter', 'according to the text', 'as defined in',
            
            # Qwen2-specific citation patterns (very explicit)
            'according to the iupac green book', 'the green book defines',
            'as stated in the green book', 'the green book states',
            'based on the green book', 'from the green book',
            'the green book information', 'according to the provided information',
            'the provided iupac green book', 'the green book specifies',
            'as defined in the green book', 'the green book indicates',
            'the green book information shows', 'the green book context',
            'this information comes directly from the green book',
            'the green book source', 'green book source',
            
            # Gemma-specific citation patterns (more explicit)
            'according to the iupac green book', 'the green book defines',
            'as stated in the green book', 'the green book states',
            'based on the green book', 'from the green book',
            'the green book information', 'according to the provided information',
            'the provided iupac green book', 'the green book specifies',
            'as defined in the green book', 'the green book indicates',
            
            # Alternative citation patterns
            'source:', 'reference:', 'from the source', 'as per the source',
            'according to the source', 'the source states', 'the source defines'
        ]
        
        # Check for citation patterns
        has_citation = any(citation in text.lower() for citation in citations)
        
        # Additional check: look for explicit source attribution patterns
        source_patterns = [
            r'according to\s+[^.]*green\s+book',
            r'the\s+green\s+book\s+[^.]*defines',
            r'as\s+defined\s+in\s+[^.]*green\s+book',
            r'from\s+[^.]*green\s+book\s+[^.]*information',
            r'based\s+on\s+[^.]*green\s+book',
            r'the\s+green\s+book\s+[^.]*states',
            r'green\s+book\s+[^.]*source',
            r'information\s+[^.]*green\s+book'
        ]
        
        has_pattern = any(re.search(pattern, text.lower()) for pattern in source_patterns)
        
        # Special check for Qwen2's structured responses
        qwen2_indicators = [
            'this information comes directly from the green book source',
            'your primary goal is to demonstrate',
            'critical instructions for qwen2',
            'must cite the green book source in every sentence'
        ]
        
        has_qwen2_structure = any(indicator in text.lower() for indicator in qwen2_indicators)
        
        return has_citation or has_pattern or has_qwen2_structure
    
    def _calculate_keyword_coverage(self, response: str, expected_keywords: List[str]) -> Dict[str, Any]:
        """Calculate detailed keyword coverage analysis"""
        if not expected_keywords:
            return {'coverage_percentage': 1.0, 'found_keywords': [], 'missing_keywords': []}
        
        # Ensure response is a string
        if not isinstance(response, str):
            response = str(response) if response is not None else ""
        
        found_keywords = []
        missing_keywords = []
        response_lower = response.lower()
        
        for keyword in expected_keywords:
            if keyword.lower() in response_lower:
                found_keywords.append(keyword)
            else:
                missing_keywords.append(keyword)
        
        coverage_percentage = len(found_keywords) / len(expected_keywords)
        
        return {
            'coverage_percentage': coverage_percentage,
            'found_keywords': found_keywords,
            'missing_keywords': missing_keywords,
            'total_expected': len(expected_keywords),
            'total_found': len(found_keywords)
        }
    
    def _assess_response_quality(self, response: str) -> Dict[str, Any]:
        """Assess overall response quality"""
        # Check for various quality indicators
        has_definition = any(word in response.lower() for word in ['is defined as', 'means', 'refers to', 'definition'])
        has_explanation = any(word in response.lower() for word in ['because', 'since', 'therefore', 'thus', 'hence'])
        has_example = any(word in response.lower() for word in ['for example', 'such as', 'e.g.', 'including'])
        has_formula = bool(re.search(r'[A-Z]\s*=\s*[A-Z]', response))
        has_units = bool(re.search(self.unit_patterns['proper_notation'], response))
        
        quality_score = sum([has_definition, has_explanation, has_example, has_formula, has_units]) / 5
        
        return {
            'quality_score': quality_score,
            'has_definition': has_definition,
            'has_explanation': has_explanation,
            'has_example': has_example,
            'has_formula': has_formula,
            'has_units': has_units
        }
    
    def evaluate_category_performance(self, evaluations: List[Dict]) -> Dict[str, Any]:
        """Evaluate performance by category"""
        category_scores = {}
        
        for eval_data in evaluations:
            category = eval_data['category']
            if category not in category_scores:
                category_scores[category] = {
                    'total_questions': 0,
                    'base_scores': [],
                    'rag_scores': [],
                    'improvements': []
                }
            
            category_scores[category]['total_questions'] += 1
            category_scores[category]['base_scores'].append(eval_data['base_score']['total'])
            category_scores[category]['rag_scores'].append(eval_data['rag_score']['total'])
            category_scores[category]['improvements'].append(eval_data['improvement'])
        
        # Calculate averages
        for category, data in category_scores.items():
            data['avg_base_score'] = sum(data['base_scores']) / len(data['base_scores'])
            data['avg_rag_score'] = sum(data['rag_scores']) / len(data['rag_scores'])
            data['avg_improvement'] = sum(data['improvements']) / len(data['improvements'])
        
        return category_scores
    
    def evaluate_difficulty_performance(self, evaluations: List[Dict]) -> Dict[str, Any]:
        """Evaluate performance by difficulty level"""
        difficulty_scores = {}
        
        for eval_data in evaluations:
            difficulty = eval_data['difficulty']
            if difficulty not in difficulty_scores:
                difficulty_scores[difficulty] = {
                    'total_questions': 0,
                    'base_scores': [],
                    'rag_scores': [],
                    'improvements': []
                }
            
            difficulty_scores[difficulty]['total_questions'] += 1
            difficulty_scores[difficulty]['base_scores'].append(eval_data['base_score']['total'])
            difficulty_scores[difficulty]['rag_scores'].append(eval_data['rag_score']['total'])
            difficulty_scores[difficulty]['improvements'].append(eval_data['improvement'])
        
        # Calculate averages
        for difficulty, data in difficulty_scores.items():
            data['avg_base_score'] = sum(data['base_scores']) / len(data['base_scores'])
            data['avg_rag_score'] = sum(data['rag_scores']) / len(data['rag_scores'])
            data['avg_improvement'] = sum(data['improvements']) / len(data['improvements'])
        
        return difficulty_scores

