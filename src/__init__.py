"""
IEEE Content Tagging System

A machine learning pipeline for automatically classifying research papers
using the IEEE taxonomy. The system combines sentence transformers for
semantic similarity with Claude API for intelligent refinement.

Modules:
    - extract_taxonomy: Convert IEEE taxonomy XML to CSV with hierarchy
    - embedding: Semantic embedding and similarity search
    - llm_refiner: Claude API-based refinement of classifications
    - pipeline: Main orchestration and execution pipeline
"""

__version__ = '1.0.0'
__author__ = 'IEEE Content Tagging Team'

from .embedding import EmbeddingEngine
from .llm_refiner import LLMRefiner
from .pipeline import ClassificationPipeline

__all__ = [
    'EmbeddingEngine',
    'LLMRefiner',
    'ClassificationPipeline'
]
