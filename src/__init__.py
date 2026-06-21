"""
IEEE Content Tagging System

A machine learning pipeline for automatically classifying research papers
using the IEEE taxonomy. The system combines sentence transformers for
semantic similarity with LLM APIs (Claude or OpenAI) for intelligent refinement.

Modules:
    - extract_taxonomy: Convert IEEE taxonomy XML to CSV with hierarchy
    - embedding: Semantic embedding and similarity search
    - claude_refiner: Claude API-based refinement of classifications
    - openai_refiner: OpenAI GPT-based refinement of classifications (optional)
    - pipeline: Main orchestration and execution pipeline
"""

__version__ = '1.0.0'
__author__ = 'IEEE Content Tagging Team'

from .embedding import EmbeddingEngine
from .claude_refiner import ClaudeRefiner
from .pipeline import ClassificationPipeline

# Optional OpenAI support
try:
    from .openai_refiner import OpenAIRefiner
    __all__ = [
        'EmbeddingEngine',
        'ClaudeRefiner',
        'OpenAIRefiner',
        'ClassificationPipeline'
    ]
except ImportError:
    __all__ = [
        'EmbeddingEngine',
        'ClaudeRefiner',
        'ClassificationPipeline'
    ]
