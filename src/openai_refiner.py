"""
OpenAI-based Refinement of Taxonomy Classification

This module uses OpenAI's GPT models to refine the initial similarity-based results
by selecting the top 10 most relevant taxonomy terms and assigning relevance scores.

Usage:
    from src.openai_refiner import OpenAIRefiner
    
    refiner = OpenAIRefiner()
    top_10 = refiner.refine_classification(paper_text, top_50_terms)
"""

import json
import os
from typing import List, Tuple, Dict
from pathlib import Path
from dotenv import load_dotenv

try:
    from openai import OpenAI
except ImportError:
    print("Warning: openai package not installed. Install with: pip install openai")


class OpenAIRefiner:
    """Use OpenAI GPT models to refine taxonomy classification."""
    
    def __init__(self, model: str = 'gpt-5-mini', temperature: float = 0):
        """
        Initialize the OpenAI refiner.
        
        Args:
            model: OpenAI model to use (default: gpt-5-mini, comparable to claude-sonnet-4-6)
                   Use 'gpt-5' for higher quality (closer to Claude Opus tier)
            temperature: Temperature for LLM response (0 for deterministic)
        """
        self.model = model
        self.temperature = temperature
        
        # Load environment variables
        env_path = Path(__file__).parent.parent / '.env'
        load_dotenv(dotenv_path=env_path)
        
        # Initialize OpenAI client
        api_key = os.getenv('OPENAI_API_KEY')
        if not api_key:
            raise ValueError(
                "OPENAI_API_KEY not found in environment. "
                "Please set it in .env file or as environment variable."
            )
        
        self.client = OpenAI(api_key=api_key)
    
    def refine_classification(
        self,
        paper_text: str,
        top_50_terms: List[Tuple[str, float, Dict]],
        max_tokens: int = 1500
    ) -> List[Dict[str, any]]:
        """
        Use OpenAI GPT to refine the top 50 terms to top 10 with relevance scores.
        
        Args:
            paper_text: The full text of the paper
            top_50_terms: List of (topic, similarity, metadata) tuples
            max_tokens: Maximum tokens for LLM response
        
        Returns:
            List of dicts with keys: topic, relevance_score, reasoning
        """
        
        # Prepare the list of terms for the prompt
        terms_list = "\n".join([
            f"{i+1}. {topic} (initial similarity: {sim:.4f})"
            for i, (topic, sim, _) in enumerate(top_50_terms)
        ])
        
        # Create the prompt - use developer role for newer models (o1+, gpt-5 family)
        developer_instructions = """You are an expert in IEEE taxonomy and scientific paper classification.
Your task is to analyze a paper and select the top 5 most relevant taxonomy terms from a provided list.
For each selected term, provide the term name, a relevance score from 0 to 1, and brief reasoning.
Always respond with valid JSON only."""

        user_prompt = f"""Analyze the following paper and select the top 5 most relevant IEEE taxonomy terms.

PAPER TEXT:
{paper_text[:2000]}

AVAILABLE TERMS (top 50 by similarity):
{terms_list}

Return a JSON object with key "results" containing an array of exactly 5 entries. Each entry must have:
- "topic": the exact taxonomy term name from the list above
- "relevance_score": a number between 0 and 1
- "reasoning": 1-2 sentences explaining relevance"""
        
        try:
            response = self.client.chat.completions.create(
                model=self.model,
                max_completion_tokens=max_tokens,
                response_format={"type": "json_object"},
                messages=[
                    {"role": "developer", "content": developer_instructions},
                    {"role": "user", "content": user_prompt}
                ]
            )
            
            # Extract the response text
            response_text = response.choices[0].message.content
            if not response_text:
                raise ValueError(f"Empty response from model. Finish reason: {response.choices[0].finish_reason}")
            
            # Try to parse as JSON
            result = self._parse_json_response(response_text)
            
            return result
        
        except Exception as e:
            print(f"Error calling OpenAI API: {e}")
            raise
    
    def _parse_json_response(self, response_text: str) -> List[Dict[str, any]]:
        """
        Parse JSON response from OpenAI, handling potential formatting issues.
        
        Args:
            response_text: The response text from OpenAI
        
        Returns:
            Parsed JSON as list of dicts
        """
        # Try to extract JSON from markdown code blocks if present
        text = response_text.strip()
        if text.startswith("```"):
            start = text.find('[')
            end = text.rfind(']') + 1
            if start != -1 and end > start:
                text = text[start:end]
        
        # Parse JSON - handle both array and object wrapping {"results": [...]}
        try:
            data = json.loads(text)
            # If it's a dict (json_object mode wraps arrays), extract the list
            if isinstance(data, dict):
                # Find the first list value
                for v in data.values():
                    if isinstance(v, list) and len(v) > 0:
                        data = v
                        break
                else:
                    raise ValueError(f"Could not find a list in JSON object: {list(data.keys())}")
            # Validate structure
            if not isinstance(data, list) or len(data) == 0:
                raise ValueError("Response is not a non-empty list")
            
            for item in data:
                if not all(k in item for k in ['topic', 'relevance_score', 'reasoning']):
                    raise ValueError("Missing required keys in response item")
            
            return data
        except json.JSONDecodeError as e:
            print(f"Failed to parse JSON: {e}")
            print(f"Response text: {text[:200]}")
            raise
