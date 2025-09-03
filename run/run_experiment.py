#!/usr/bin/env/python3
"""
Chemistry RAG Pipeline - Enhanced Experiment Runner
Runs comprehensive evaluation using the new 50-question dataset
"""

from src.utils.config import load_config_hpc
from src.rag.vectorstore_final import VectorStoreBuilder
from src.rag.pipeline import ChemistryRAGPipeline
from src.evaluation.questions import (
    get_questions_by_category, 
    get_questions_by_difficulty,
    get_random_question_subset,
    get_question_statistics
)
from src.evaluation.evaluator import ChemistryEvaluator
import json
import pandas as pd
from pathlib import Path
from tqdm import tqdm
import logging
import argparse

def setup_logging():
    """Setup logging configuration"""
    logging.basicConfig(
        level=logging.INFO,
        format='%(asctime)s - %(levelname)s - %(message)s',
        handlers=[
            logging.FileHandler('results/experiment.log'),
            logging.StreamHandler()
        ]
    )
    return logging.getLogger(__name__)

def build_and_save(config, chunks_path, vectorstore_path):
    """Build or load vector store"""
    print("=== Building/Loading Vector Store ===")
    
    # Debug current working directory
    print(f"Current working directory: {Path.cwd()}")
    print(f"Chunks path: {chunks_path}")
    print(f"Vectorstore path: {vectorstore_path}")
    
    # Resolve paths relative to script location
    script_dir = Path(__file__).parent
    chunks_path = script_dir / chunks_path
    vectorstore_path = script_dir / vectorstore_path
    
    print(f"Resolved chunks path: {chunks_path}")
    print(f"Resolved vectorstore path: {vectorstore_path}")
    
    builder = VectorStoreBuilder(config)

    index_file = Path(vectorstore_path)/"index.faiss"
    
    if not index_file.exists():
        print(f"Building new vector store from {chunks_path}...")
        vectorstore = builder.build_and_save(chunks_path, vectorstore_path)
        print("--> Vector store built and saved!")
    else:
        print("--> Vector store already exists, loading...")
        # Load existing vector store using FAISS directly
        from langchain_community.vectorstores import FAISS
        from src.rag.vectorstore_neww import SciBERTEmbeddings
        
        embeddings = SciBERTEmbeddings(
            model_name=config['embeddings']['model_name'],
            device=config['embeddings']['device']
        )
        
        vectorstore = FAISS.load_local(vectorstore_path, embeddings, allow_dangerous_deserialization=True)
        print("--> Vector store loaded successfully!")
    
    return vectorstore

def initialize_rag_pipeline(config, vectorstore_path):
    """Initialize RAG pipeline and test connection"""
    print("=== Initializing RAG Pipeline ===")
    rag_pipeline = ChemistryRAGPipeline(config, vectorstore_path)
    
    # Test connection
    if not rag_pipeline.llama_client_hpc.test_connection():
        print("--> ERROR: Cannot connect to LLaMA/Ollama. Make sure it's running!")
        print("-> Try running: python test_hpc_connection.py")
        return None
    
    print("--> LLaMA connection successful!")
    return rag_pipeline

def run_evaluation(rag_pipeline, questions, evaluator, results_dir):
    """Run evaluation on questions"""
    print(f"=== Running Evaluation on {len(questions)} Questions ===")
    
    results = []
    
    for qid, question_data in tqdm(questions.items(), desc="Processing questions"):
        print(f"\n-> Processing: {question_data['question'][:80]}...")
        
        try:
            # Get base model response
            print(f"   -> Getting base model response...")
            base_response = rag_pipeline.query_base_model(question_data['question'])
            print(f"   --> Base response length: {len(base_response) if base_response else 0}")
            
            # Get RAG response
            print(f"   🔍 Getting RAG response...")
            rag_result = rag_pipeline.query(question_data['question'])
            print(f"   --> RAG result keys: {list(rag_result.keys())}")
            
            # Debug retrieved_docs
            retrieved_docs = rag_result.get('retrieved_docs', [])
            print(f"   --> Retrieved docs type: {type(retrieved_docs)}, length: {len(retrieved_docs) if retrieved_docs else 0}")
            
            # Debug sources
            sources = rag_result.get('sources', [])
            print(f"   -> Sources type: {type(sources)}, length: {len(sources) if sources else 0}")
            
            rag_response = rag_result['response']
            print(f"   --> RAG response length: {len(rag_response) if rag_response else 0}")
            
            # Evaluate both responses
            print(f"   -> Evaluating responses...")
            evaluation = evaluator.evaluate_response(question_data, base_response, rag_response)
            print(f"   --> Evaluation completed")
            
            # Add additional metadata
            result = {
                **evaluation,
                'question_id': qid,
                'retrieved_docs': len(retrieved_docs) if retrieved_docs else 0,
                'sources': sources if sources else [],
                'processing_time': rag_result.get('processing_time', 0)
            }
            
            results.append(result)
            
            # Save incrementally
            results_file = Path(results_dir) / 'experiment_results.json'
            with open(results_file, 'w') as f:
                json.dump(results, f, indent=2)
            
            # Print progress
            print(f"   --> Base Score: {evaluation['base_score']['total']:.3f}")
            print(f"   --> RAG Score: {evaluation['rag_score']['total']:.3f}")
            print(f"   --> Improvement: {evaluation['improvement']:.3f}")
            
        except Exception as e:
            print(f"   --> Error processing question {qid}: {e}")
            print(f"   -> Error type: {type(e)}")
            import traceback
            print(f"   -> Full traceback:")
            traceback.print_exc()
            logging.error(f"Error processing question {qid}: {e}")
            continue
    
    return results

def analyze_results(results, results_dir):
    """Analyze and save results"""
    print("=== Analyzing Results ===")
    
    if not results:
        print("--> No results to analyze!")
        return
    
    df = pd.DataFrame(results)
    
    # Basic statistics
    print(f"--> Total Questions Processed: {len(results)}")
    print(f"--> Average Base Score: {df['base_score'].apply(lambda x: x['total']).mean():.3f}")
    print(f"--> Average RAG Score: {df['rag_score'].apply(lambda x: x['total']).mean():.3f}")
    print(f"--> Average Improvement: {df['improvement'].mean():.3f}")
    print(f"--> RAG Citation Rate: {df['rag_cites_source'].mean():.1%}")
    
    # Category analysis
    if 'category' in df.columns:
        print(f"\n-> Performance by Category:")
        category_stats = df.groupby('category').agg({
            'improvement': 'mean',
            'rag_score': lambda x: x.apply(lambda y: y['total']).mean(),
            'base_score': lambda x: x.apply(lambda y: y['total']).mean()
        }).round(3)
        print(category_stats)
    
    # Difficulty analysis
    if 'difficulty' in df.columns:
        print(f"\n-> Performance by Difficulty:")
        difficulty_stats = df.groupby('difficulty').agg({
            'improvement': 'mean',
            'rag_score': lambda x: x.apply(lambda y: y['total']).mean(),
            'base_score': lambda x: x.apply(lambda y: y['total']).mean()
        }).round(3)
        print(difficulty_stats)
    
    # Save detailed results
    results_file = Path(results_dir) / 'detailed_results.csv'
    df.to_csv(results_file, index=False)
    print(f"--> Detailed results saved to {results_file}")
    
    # Save summary statistics
    summary = {
        'total_questions': len(results),
        'avg_base_score': df['base_score'].apply(lambda x: x['total']).mean(),
        'avg_rag_score': df['rag_score'].apply(lambda x: x['total']).mean(),
        'avg_improvement': df['improvement'].mean(),
        'rag_citation_rate': df['rag_cites_source'].mean(),
        'category_performance': category_stats.to_dict() if 'category' in df.columns else {},
        'difficulty_performance': difficulty_stats.to_dict() if 'difficulty' in df.columns else {}
    }
    
    summary_file = Path(results_dir) / 'summary_statistics.json'
    with open(summary_file, 'w') as f:
        json.dump(summary, f, indent=2)
    print(f"--> Summary statistics saved to {summary_file}")
    
    return df

def show_question_summary():
    """Show summary of available questions"""
    print("=== Available Questions Summary ===")
    stats = get_question_statistics()
    
    print(f"--> Total Questions: {stats['total_questions']}")
    print(f"--> Categories: {list(stats['categories'].keys())}")
    print(f"--> Difficulties: {list(stats['difficulties'].keys())}")
    
    print(f"\n-> Question Breakdown:")
    for category, count in stats['categories'].items():
        print(f"   {category}: {count} questions")
    
    print(f"\n-> Difficulty Breakdown:")
    for difficulty, count in stats['difficulties'].items():
        print(f"   {difficulty}: {count} questions")

def main():
    """Main experiment function"""
    parser = argparse.ArgumentParser(description='Run Chemistry RAG Pipeline Experiment')
    parser.add_argument('--questions', type=int, default=50, 
                       help='Number of questions to evaluate (default: 50)')
    parser.add_argument('--category', type=str, 
                       help='Filter questions by category')
    parser.add_argument('--difficulty', type=str, choices=['Easy', 'Medium', 'Hard'],
                       help='Filter questions by difficulty')
    parser.add_argument('--chunks', type=str, default='data/green_book_man_chunks.json',
                       help='Path to Green Book chunks file')
    parser.add_argument('--show-questions', action='store_true',
                       help='Show available questions summary and exit')
    
    args = parser.parse_args()
    
    # Show questions summary if requested
    if args.show_questions:
        show_question_summary()
        return
    
    # Create results directory
    results_dir = Path('results')
    results_dir.mkdir(exist_ok=True)
    
    # Setup logging
    logger = setup_logging()
    logger.info("Starting Chemistry RAG Pipeline Experiment")
    
    try:
        # Load configuration
        config = load_config_hpc()
        
        # Step 1: Build/load vector store
        chunks_path = args.chunks
        vectorstore_path = config['data']['vectorstore_path']
        
        # Debug paths
        print(f"Script directory: {Path(__file__).parent}")
        print(f"Chunks path: {chunks_path}")
        print(f"Vectorstore path: {vectorstore_path}")
        
        vectorstore = build_and_save(config, chunks_path, vectorstore_path)
        
        # Step 2: Initialize RAG pipeline
        rag_pipeline = initialize_rag_pipeline(config, vectorstore_path)
        if not rag_pipeline:
            return
        
        # Step 3: Select questions for evaluation
        print("=== Selecting Questions for Evaluation ===")
        
        if args.category:
            questions = get_questions_by_category(args.category)
            print(f"--> Selected {len(questions)} questions from category: {args.category}")
        elif args.difficulty:
            questions = get_questions_by_difficulty(args.difficulty)
            print(f"--> Selected {len(questions)} questions with difficulty: {args.difficulty}")
        else:
            questions = get_random_question_subset(args.questions)
            print(f"--> Selected {len(questions)} random questions")
        
        # Show question breakdown
        if questions:
            categories = {}
            difficulties = {}
            for q in questions.values():
                categories[q['category']] = categories.get(q['category'], 0) + 1
                difficulties[q['difficulty']] = difficulties.get(q['difficulty'], 0) + 1
            
            print(f"📊 Question Breakdown:")
            print(f"   Categories: {categories}")
            print(f"   Difficulties: {difficulties}")
        
        # Step 4: Run evaluation
        evaluator = ChemistryEvaluator()
        results = run_evaluation(rag_pipeline, questions, evaluator, results_dir)
        
        # Step 5: Analyze results
        if results:
            analyze_results(results, results_dir)
            print(f"\n--> Experiment completed successfully!")
            print(f"-> Results saved in: {results_dir}")
        else:
            print("--> No results generated!")
            
    except Exception as e:
        logger.error(f"Experiment failed: {e}")
        print(f"--> Experiment failed: {e}")
        raise

if __name__ == "__main__":
    main()
