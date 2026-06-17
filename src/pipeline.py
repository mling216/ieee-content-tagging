"""
Main Pipeline for IEEE Content Tagging

This script orchestrates the full classification pipeline:
1. Load papers from papers/ directory
2. Embed and find top 50 similar taxonomy terms
3. Refine to top 10 using Claude API with relevance scores
4. Save results to CSV

Usage:
    python src/pipeline.py [--papers-dir PAPERS_DIR] [--output-csv OUTPUT_CSV] [--skip-llm]
"""

import argparse
import csv
import json
from pathlib import Path
from typing import List, Dict, Tuple
from tqdm import tqdm
import sys

from .embedding import EmbeddingEngine
from .llm_refiner import LLMRefiner


class ClassificationPipeline:
    """Main pipeline for paper classification."""
    
    def __init__(self, taxonomy_csv: Path, papers_dir: Path, output_csv: Path, 
                 use_llm: bool = True, top_k_initial: int = 50, top_k_final: int = 10):
        """
        Initialize the pipeline.
        
        Args:
            taxonomy_csv: Path to taxonomy CSV
            papers_dir: Directory containing paper text files
            output_csv: Output CSV file path
            use_llm: Whether to use LLM refinement
            top_k_initial: Number of initial similar terms to find
            top_k_final: Number of final terms to select
        """
        self.taxonomy_csv = Path(taxonomy_csv)
        self.papers_dir = Path(papers_dir)
        self.output_csv = Path(output_csv)
        self.use_llm = use_llm
        self.top_k_initial = top_k_initial
        self.top_k_final = top_k_final
        
        # Initialize embedding engine
        print("Initializing embedding engine...")
        self.embedding_engine = EmbeddingEngine(self.taxonomy_csv)
        
        # Initialize LLM refiner if needed
        if self.use_llm:
            print("Initializing LLM refiner...")
            try:
                self.llm_refiner = LLMRefiner()
            except ValueError as e:
                print(f"Warning: {e}")
                print("Falling back to similarity-only classification")
                self.use_llm = False
                self.llm_refiner = None
        else:
            self.llm_refiner = None
    
    def load_papers(self) -> Dict[str, str]:
        """
        Load all papers from the papers directory.
        
        Returns:
            Dict mapping paper filename (without extension) to paper text
        """
        papers = {}
        
        if not self.papers_dir.exists():
            print(f"Papers directory not found: {self.papers_dir}")
            return papers
        
        # Look for .txt files
        for paper_path in sorted(self.papers_dir.glob('*.txt')):
            try:
                with open(paper_path, 'r', encoding='utf-8') as f:
                    papers[paper_path.stem] = f.read()
            except Exception as e:
                print(f"Error reading {paper_path}: {e}")
        
        print(f"Loaded {len(papers)} papers from {self.papers_dir}")
        return papers
    
    def classify_paper(self, paper_id: str, paper_text: str) -> Dict:
        """
        Classify a single paper.
        
        Args:
            paper_id: Unique identifier for the paper
            paper_text: Full text of the paper
        
        Returns:
            Dict with paper_id and classification results
        """
        result = {'paper_id': paper_id}
        
        # Step 1: Find top 50 similar terms
        try:
            top_50 = self.embedding_engine.find_top_similar(paper_text, top_k=self.top_k_initial)
            result['status'] = 'success'
        except Exception as e:
            result['status'] = f'error: {str(e)}'
            return result
        
        # Step 2: Refine to top 10 with LLM if enabled
        if self.use_llm and self.llm_refiner:
            try:
                top_10 = self.llm_refiner.refine_classification(paper_text, top_50)
            except Exception as e:
                print(f"\nWarning: LLM refinement failed for {paper_id}: {e}")
                print("Falling back to similarity-based ranking")
                # Use top 10 from similarity score
                top_10 = [
                    {
                        'topic': topic,
                        'relevance_score': float(sim),
                        'reasoning': 'From similarity embedding'
                    }
                    for topic, sim, _ in top_50[:self.top_k_final]
                ]
        else:
            # Use top 10 from similarity score
            top_10 = [
                {
                    'topic': topic,
                    'relevance_score': float(sim),
                    'reasoning': 'From similarity embedding'
                }
                for topic, sim, _ in top_50[:self.top_k_final]
            ]
        
        # Add results
        result['classifications'] = top_10
        
        return result
    
    def run(self):
        """Run the full classification pipeline."""
        # Load papers
        papers = self.load_papers()
        
        if not papers:
            print("No papers found to classify")
            return
        
        # Classify each paper
        results = []
        for paper_id, paper_text in tqdm(papers.items(), desc="Classifying papers"):
            result = self.classify_paper(paper_id, paper_text)
            results.append(result)
        
        # Save results
        self._save_results(results)
        
        print(f"\n{'='*80}")
        print(f"Classification complete! Results saved to {self.output_csv}")
        print(f"{'='*80}")
    
    def _save_results(self, results: List[Dict]):
        """
        Save classification results to CSV.
        
        Args:
            results: List of classification results
        """
        # Create output directory if needed
        self.output_csv.parent.mkdir(parents=True, exist_ok=True)
        
        with open(self.output_csv, 'w', newline='', encoding='utf-8') as f:
            writer = csv.writer(f)
            
            # Header
            writer.writerow([
                'paper_id',
                'rank',
                'topic',
                'relevance_score',
                'reasoning'
            ])
            
            # Write results
            for result in results:
                paper_id = result['paper_id']
                status = result.get('status', 'unknown')
                
                if status != 'success':
                    writer.writerow([paper_id, 'ERROR', status, '', ''])
                else:
                    classifications = result.get('classifications', [])
                    for rank, item in enumerate(classifications, 1):
                        writer.writerow([
                            paper_id,
                            rank,
                            item['topic'],
                            f"{item['relevance_score']:.4f}",
                            item.get('reasoning', '')
                        ])


def main():
    parser = argparse.ArgumentParser(
        description='IEEE Content Tagging Pipeline'
    )
    parser.add_argument(
        '--papers-dir',
        type=str,
        default='papers',
        help='Directory containing paper text files'
    )
    parser.add_argument(
        '--output-csv',
        type=str,
        default='results/classifications.csv',
        help='Output CSV file path'
    )
    parser.add_argument(
        '--taxonomy-csv',
        type=str,
        default='data/ieee_taxonomy.csv',
        help='Path to taxonomy CSV file'
    )
    parser.add_argument(
        '--skip-llm',
        action='store_true',
        help='Skip LLM refinement, use only similarity scores'
    )
    parser.add_argument(
        '--top-k-initial',
        type=int,
        default=50,
        help='Number of initial similar terms to find'
    )
    parser.add_argument(
        '--top-k-final',
        type=int,
        default=10,
        help='Number of final terms to select'
    )
    
    args = parser.parse_args()
    
    # Construct absolute paths from project root
    project_root = Path(__file__).parent.parent
    taxonomy_csv = project_root / args.taxonomy_csv
    papers_dir = project_root / args.papers_dir
    output_csv = project_root / args.output_csv
    
    # Run pipeline
    pipeline = ClassificationPipeline(
        taxonomy_csv=taxonomy_csv,
        papers_dir=papers_dir,
        output_csv=output_csv,
        use_llm=not args.skip_llm,
        top_k_initial=args.top_k_initial,
        top_k_final=args.top_k_final
    )
    
    pipeline.run()


if __name__ == '__main__':
    main()
