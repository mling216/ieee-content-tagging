"""
Embedding and Similarity Search for IEEE Taxonomy Terms

This module handles:
1. Loading and embedding IEEE taxonomy terms using sentence-transformer
2. Embedding paper text
3. Finding top-k most similar taxonomy terms for a given paper

Usage:
    from src.embedding import EmbeddingEngine
    
    engine = EmbeddingEngine(taxonomy_csv_path)
    similarities = engine.find_top_similar(paper_text, top_k=50)
"""

import csv
import numpy as np
from pathlib import Path
from typing import List, Tuple, Dict
import pickle
from sentence_transformers import SentenceTransformer
from tqdm import tqdm


class EmbeddingEngine:
    """Handle embedding and similarity search for taxonomy terms."""
    
    def __init__(self, taxonomy_csv: Path, model_name: str = 'all-mpnet-base-v2',
                 cache_embeddings: bool = True):
        """
        Initialize the embedding engine.
        
        Args:
            taxonomy_csv: Path to the taxonomy CSV file
            model_name: Name of the sentence-transformer model to use
            cache_embeddings: Whether to cache embeddings to disk
        """
        self.taxonomy_csv = Path(taxonomy_csv)
        self.model_name = model_name
        self.cache_embeddings = cache_embeddings
        self.cache_dir = self.taxonomy_csv.parent / '.embeddings_cache'
        
        # Initialize model
        print(f"Loading sentence-transformer model: {model_name}")
        self.model = SentenceTransformer(model_name)
        
        # Load taxonomy
        self.topics = self._load_taxonomy()
        print(f"Loaded {len(self.topics)} topics from taxonomy")
        
        # Load or create embeddings
        self.embeddings = self._load_or_create_embeddings()
        print(f"Loaded embeddings with shape: {self.embeddings.shape}")
    
    def _load_taxonomy(self) -> List[Dict[str, str]]:
        """Load topics from the taxonomy CSV file."""
        topics = []
        with open(self.taxonomy_csv, 'r', encoding='utf-8') as f:
            reader = csv.DictReader(f)
            for row in reader:
                topics.append({
                    'topic': row['topic'],
                    'hierarchy': row['hierarchy'],
                    'topic_id': row['topic_id'],
                    'url': row['url']
                })
        return topics
    
    def _get_cache_path(self) -> Path:
        """Get the path for cached embeddings."""
        self.cache_dir.mkdir(exist_ok=True)
        # Create a cache filename based on model name and number of topics
        cache_name = f"embeddings_{self.model_name.replace('/', '_')}_{len(self.topics)}.pkl"
        return self.cache_dir / cache_name
    
    def _load_or_create_embeddings(self) -> np.ndarray:
        """Load cached embeddings or create new ones."""
        cache_path = self._get_cache_path()
        
        # Try to load from cache
        if self.cache_embeddings and cache_path.exists():
            print(f"Loading embeddings from cache: {cache_path}")
            with open(cache_path, 'rb') as f:
                embeddings = pickle.load(f)
            return embeddings
        
        # Create new embeddings
        print("Creating embeddings for all taxonomy terms...")
        topics_text = [topic['topic'] for topic in self.topics]
        
        embeddings = self.model.encode(topics_text, show_progress_bar=True, batch_size=32)
        
        # Cache embeddings
        if self.cache_embeddings:
            print(f"Caching embeddings to: {cache_path}")
            with open(cache_path, 'wb') as f:
                pickle.dump(embeddings, f)
        
        return embeddings
    
    def find_top_similar(self, text: str, top_k: int = 50) -> List[Tuple[str, float, Dict[str, str]]]:
        """
        Find the top-k most similar taxonomy terms for the given text.
        
        Args:
            text: The input text (e.g., paper content)
            top_k: Number of top similar terms to return
        
        Returns:
            List of tuples: (topic_name, similarity_score, topic_metadata)
        """
        # Embed the input text
        text_embedding = self.model.encode(text, convert_to_numpy=True)
        
        # Compute cosine similarities
        # Normalize embeddings for cosine similarity
        embeddings_norm = self.embeddings / np.linalg.norm(self.embeddings, axis=1, keepdims=True)
        text_embedding_norm = text_embedding / np.linalg.norm(text_embedding)
        
        similarities = np.dot(embeddings_norm, text_embedding_norm)
        
        # Get top-k indices
        top_indices = np.argsort(similarities)[::-1][:top_k]
        
        # Build results
        results = []
        for idx in top_indices:
            topic = self.topics[idx]
            similarity = float(similarities[idx])
            results.append((
                topic['topic'],
                similarity,
                topic
            ))
        
        return results
    
    def batch_find_top_similar(self, texts: List[str], top_k: int = 50) -> List[List[Tuple[str, float, Dict[str, str]]]]:
        """
        Find top-k similar terms for multiple texts.
        
        Args:
            texts: List of input texts
            top_k: Number of top similar terms to return for each text
        
        Returns:
            List of result lists (one per input text)
        """
        results = []
        for text in tqdm(texts, desc="Processing texts"):
            results.append(self.find_top_similar(text, top_k))
        return results


if __name__ == '__main__':
    # Example usage
    project_root = Path(__file__).parent.parent
    taxonomy_csv = project_root / 'data' / 'ieee_taxonomy.csv'
    
    # Initialize engine
    engine = EmbeddingEngine(taxonomy_csv)
    
    # Example: find similar terms for paper01
    paper01_path = project_root / 'papers' / 'paper01.txt'
    with open(paper01_path, 'r', encoding='utf-8') as f:
        paper_text = f.read()
    
    print("\n" + "="*80)
    print("Top 10 similar terms for paper01:")
    print("="*80)
    
    results = engine.find_top_similar(paper_text, top_k=10)
    for i, (topic, similarity, metadata) in enumerate(results, 1):
        print(f"{i:2d}. {topic:40s} (similarity: {similarity:.4f})")
