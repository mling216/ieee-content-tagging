"""
Claude-based Refinement of Taxonomy Classification

This module uses the Anthropic Claude API to refine the initial similarity-based results
by selecting the top 5 most relevant taxonomy terms and assigning relevance scores.
Prompt caching is enabled to reduce cost across repeated runs.

Usage:
    from src.claude_refiner import ClaudeRefiner
    
    refiner = ClaudeRefiner()
    top_5 = refiner.refine_classification(paper_text, top_50_terms)
"""

import json
import anthropic
from typing import List, Tuple, Dict
from pathlib import Path
from dotenv import load_dotenv
import os


class ClaudeRefiner:
    """Use Claude API to refine taxonomy classification."""
    
    def __init__(self, model: str = 'claude-sonnet-4-6', temperature: float = 1.0):
        """
        Initialize the LLM refiner.
        
        Args:
            model: Claude model to use (default: claude-sonnet-4-6)
            temperature: Temperature for LLM response (0 for deterministic)
        """
        self.model = model
        self.temperature = temperature
        
        # Load environment variables
        env_path = Path(__file__).parent.parent / '.env'
        load_dotenv(dotenv_path=env_path)
        
        # Initialize Anthropic client
        api_key = os.getenv('ANTHROPIC_API_KEY')
        if not api_key:
            raise ValueError(
                "ANTHROPIC_API_KEY not found in environment. "
                "Please set it in .env file or as environment variable."
            )
        
        self.client = anthropic.Anthropic(api_key=api_key)
    
    def refine_classification(
        self,
        paper_text: str,
        top_50_terms: List[Tuple[str, float, Dict]],
        max_tokens: int = 1000
    ) -> List[Dict[str, any]]:
        """
        Use Claude to refine the top 50 terms to top 5 with relevance scores.
        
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
        
        # Create the prompt
        system_prompt = """You are an expert in IEEE taxonomy and scientific paper classification.
Your task is to analyze a paper and select the top 5 most relevant taxonomy terms from a provided list.

For each selected term, provide:
1. The term name
2. A relevance score from 0 to 1 (where 1 is perfectly relevant, 0 is not relevant)
3. Brief reasoning for the score

Consider the paper's content, research focus, methodology, and domains when selecting terms.
Always respond with valid JSON only."""
        
        user_prompt = f"""Analyze the following paper and select the top 5 most relevant IEEE taxonomy terms from the list below.

PAPER TEXT:
{paper_text[:2000]}

AVAILABLE TERMS (top 50 by similarity):
{terms_list}

Return a JSON array with exactly 5 entries. Each entry must have:
- "topic": the exact taxonomy term name from the list above
- "relevance_score": a number between 0 and 1
- "reasoning": 1-2 sentences explaining the relevance

Format:
[
  {{
    "topic": "term name",
    "relevance_score": 0.85,
    "reasoning": "Explanation"
  }},
  ...
]"""
        
        try:
            response = self.client.messages.create(
                model=self.model,
                max_tokens=max_tokens,
                temperature=self.temperature,
                system=[
                    {
                        "type": "text",
                        "text": system_prompt,
                        "cache_control": {"type": "ephemeral"}
                    }
                ],
                messages=[
                    {
                        "role": "user",
                        "content": [
                            {
                                "type": "text",
                                "text": user_prompt,
                                "cache_control": {"type": "ephemeral"}
                            }
                        ]
                    }
                ]
            )
            
            # Extract the response text
            response_text = response.content[0].text
            
            # Try to parse as JSON
            result = self._parse_json_response(response_text)
            
            return result
        
        except anthropic.RateLimitError:
            print("Rate limited by Claude API. Please retry after a moment.")
            raise
        except Exception as e:
            print(f"Error calling Claude API: {e}")
            raise
    
    def _parse_json_response(self, response_text: str) -> List[Dict[str, any]]:
        """
        Parse JSON response from Claude, handling potential formatting issues.
        
        Args:
            response_text: The response text from Claude
        
        Returns:
            Parsed JSON as list of dicts
        """
        # Try to extract JSON from markdown code blocks if present
        text = response_text.strip()
        if text.startswith("```"):
            # Extract content between ```json and ```
            start = text.find('[')
            end = text.rfind(']') + 1
            if start != -1 and end > start:
                text = text[start:end]
        
        # Parse JSON
        try:
            result = json.loads(text)
            
            # Validate structure
            if not isinstance(result, list):
                raise ValueError("Expected JSON array")
            
            for item in result:
                if not isinstance(item, dict):
                    raise ValueError("Expected array of objects")
                if 'topic' not in item or 'relevance_score' not in item:
                    raise ValueError("Missing required fields in item")
                
                # Ensure relevance_score is float between 0 and 1
                score = float(item['relevance_score'])
                if not (0 <= score <= 1):
                    item['relevance_score'] = max(0, min(1, score))
                else:
                    item['relevance_score'] = score
            
            return result
        
        except json.JSONDecodeError as e:
            print(f"Failed to parse JSON response: {e}")
            print(f"Response text: {response_text[:500]}")
            raise


if __name__ == '__main__':
    # Example usage
    from embedding import EmbeddingEngine
    
    project_root = Path(__file__).parent.parent
    taxonomy_csv = project_root / 'data' / 'ieee_taxonomy.csv'
    
    # Initialize engines
    print("Initializing embedding engine...")
    embedding_engine = EmbeddingEngine(taxonomy_csv)
    
    print("Initializing Claude refiner...")
    refiner = ClaudeRefiner()
    
    # Example: process paper01
    paper01_path = project_root / 'papers' / 'paper01.txt'
    with open(paper01_path, 'r', encoding='utf-8') as f:
        paper_text = f.read()
    
    print("\n" + "="*80)
    print("Finding top 50 similar terms...")
    print("="*80)
    top_50 = embedding_engine.find_top_similar(paper_text, top_k=50)
    
    print("\n" + "="*80)
    print("Refining to top 5 with Claude...")
    print("="*80)
    top_5 = refiner.refine_classification(paper_text, top_50)
    
    print("\n" + "="*80)
    print("Top 5 Most Relevant Taxonomy Terms:")
    print("="*80)
    for i, item in enumerate(top_5, 1):
        print(f"\n{i}. {item['topic']}")
        print(f"   Relevance Score: {item['relevance_score']:.2f}")
        if 'reasoning' in item:
            print(f"   Reasoning: {item['reasoning']}")
