"""
Configuration Management for IEEE Content Tagging

Centralized configuration for the entire system.
Can be customized through environment variables or direct modification.
"""

import os
from pathlib import Path
from dotenv import load_dotenv

# Load environment variables
PROJECT_ROOT = Path(__file__).parent
ENV_FILE = PROJECT_ROOT / '.env'
if ENV_FILE.exists():
    load_dotenv(dotenv_path=ENV_FILE)

# API Configuration
ANTHROPIC_API_KEY = os.getenv('ANTHROPIC_API_KEY', '')
CLAUDE_MODEL = os.getenv('CLAUDE_MODEL', 'claude-haiku-4.5')
CLAUDE_TEMPERATURE = float(os.getenv('CLAUDE_TEMPERATURE', '0.0'))
CLAUDE_MAX_TOKENS = int(os.getenv('CLAUDE_MAX_TOKENS', '1000'))

# Embedding Configuration
EMBEDDING_MODEL = os.getenv('SENTENCE_TRANSFORMER_MODEL', 'all-mpnet-base-v2')
EMBEDDING_BATCH_SIZE = int(os.getenv('EMBEDDING_BATCH_SIZE', '32'))
CACHE_EMBEDDINGS = os.getenv('CACHE_EMBEDDINGS', 'true').lower() == 'true'

# Classification Configuration
TOP_K_INITIAL = int(os.getenv('TOP_K_INITIAL', '50'))
TOP_K_FINAL = int(os.getenv('TOP_K_FINAL', '10'))
USE_LLM = os.getenv('USE_LLM', 'true').lower() == 'true'

# File Paths
TAXONOMY_CSV = PROJECT_ROOT / 'data' / 'ieee_taxonomy.csv'
TAXONOMY_XML = PROJECT_ROOT / 'taxonomy' / 'ieee-taxonomy-2025.xml'
PAPERS_DIR = PROJECT_ROOT / 'papers'
RESULTS_DIR = PROJECT_ROOT / 'results'
OUTPUT_CSV = RESULTS_DIR / 'classifications.csv'

# Create necessary directories
RESULTS_DIR.mkdir(parents=True, exist_ok=True)

# Logging Configuration
LOG_LEVEL = os.getenv('LOG_LEVEL', 'INFO')
LOG_FILE = os.getenv('LOG_FILE', str(RESULTS_DIR / 'pipeline.log'))

# Advanced Options
ENABLE_PROGRESS_BAR = os.getenv('ENABLE_PROGRESS_BAR', 'true').lower() == 'true'
PARALLEL_PROCESSING = int(os.getenv('PARALLEL_PROCESSING', '1'))
TIMEOUT_SECONDS = int(os.getenv('TIMEOUT_SECONDS', '300'))


class Config:
    """Configuration object for easy access."""
    
    # API
    anthropic_api_key = ANTHROPIC_API_KEY
    claude_model = CLAUDE_MODEL
    claude_temperature = CLAUDE_TEMPERATURE
    claude_max_tokens = CLAUDE_MAX_TOKENS
    
    # Embedding
    embedding_model = EMBEDDING_MODEL
    embedding_batch_size = EMBEDDING_BATCH_SIZE
    cache_embeddings = CACHE_EMBEDDINGS
    
    # Classification
    top_k_initial = TOP_K_INITIAL
    top_k_final = TOP_K_FINAL
    use_llm = USE_LLM
    
    # Paths
    project_root = PROJECT_ROOT
    taxonomy_csv = TAXONOMY_CSV
    taxonomy_xml = TAXONOMY_XML
    papers_dir = PAPERS_DIR
    results_dir = RESULTS_DIR
    output_csv = OUTPUT_CSV
    
    # Logging
    log_level = LOG_LEVEL
    log_file = LOG_FILE
    
    # Advanced
    enable_progress_bar = ENABLE_PROGRESS_BAR
    parallel_processing = PARALLEL_PROCESSING
    timeout_seconds = TIMEOUT_SECONDS
    
    @classmethod
    def validate(cls) -> bool:
        """Validate configuration."""
        if not cls.anthropic_api_key:
            print("Warning: ANTHROPIC_API_KEY not set. LLM refinement will fail.")
            return False
        
        if not cls.taxonomy_csv.exists():
            print(f"Warning: Taxonomy CSV not found at {cls.taxonomy_csv}")
            return False
        
        return True
    
    @classmethod
    def print_summary(cls):
        """Print configuration summary."""
        print("\n" + "="*60)
        print("Configuration Summary")
        print("="*60)
        print(f"Project Root:     {cls.project_root}")
        print(f"Embedding Model:  {cls.embedding_model}")
        print(f"Claude Model:     {cls.claude_model}")
        print(f"Top-K Initial:    {cls.top_k_initial}")
        print(f"Top-K Final:      {cls.top_k_final}")
        print(f"Use LLM:          {cls.use_llm}")
        print(f"Cache Embeddings: {cls.cache_embeddings}")
        print(f"Papers Dir:       {cls.papers_dir}")
        print(f"Output CSV:       {cls.output_csv}")
        print("="*60 + "\n")


if __name__ == '__main__':
    Config.print_summary()
    Config.validate()
