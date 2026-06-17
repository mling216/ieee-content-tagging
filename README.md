# IEEE Content Tagging System

Automatic classification of research papers using IEEE taxonomy with semantic embeddings and intelligent LLM refinement.

## Overview

This system provides an end-to-end pipeline for:

1. **Taxonomy Extraction**: Convert IEEE taxonomy RDF/XML to a structured CSV format with hierarchical paths
2. **Semantic Embedding**: Use sentence-transformers (`all-mpnet-base-v2`) to embed both taxonomy terms and paper content
3. **Similarity Search**: Find top 50 most similar taxonomy terms for each paper
4. **LLM Refinement**: Use Claude API to intelligently select top 10 terms and assign relevance scores (0-1)

## Architecture

```
Research Papers (text files)
        ↓
    Embedding Engine (sentence-transformers)
        ↓
    Top 50 Similar Terms (cosine similarity)
        ↓
    LLM Refiner (Claude API)
        ↓
    Top 10 Terms + Relevance Scores (0-1)
        ↓
    CSV Output
```

## Project Structure

```
ieee-content-tagging/
├── src/
│   ├── __init__.py
│   ├── extract_taxonomy.py      # Parse IEEE taxonomy XML → CSV
│   ├── embedding.py              # Embedding & similarity search
│   ├── llm_refiner.py           # Claude API refinement
│   └── pipeline.py              # Main orchestration
├── data/
│   ├── ieee_taxonomy.csv        # Extracted taxonomy (generated)
│   └── ieee_thesaurus_2023.xml
├── taxonomy/
│   ├── ieee-taxonomy-2025.xml   # Source taxonomy
│   └── ieee_thesaurus_2023.xml
├── papers/
│   ├── paper01.txt
│   ├── paper02.txt
│   └── ...
├── results/
│   └── classifications.csv      # Output classifications (generated)
├── .env                         # API keys (create from .env.template)
├── .env.template               # Template for .env
├── .gitignore
├── requirements.txt            # Python dependencies
└── README.md                   # This file
```

## Installation

### 1. Clone Repository

```bash
git clone <repository-url>
cd ieee-content-tagging
```

### 2. Create Virtual Environment

```bash
# Using venv
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate

# Or using conda
conda create -n ieee-tagging python=3.10
conda activate ieee-tagging
```

### 3. Install Dependencies

```bash
pip install -r requirements.txt
```

**Note**: The first time you use `sentence-transformers`, it will download the model (~400MB). This is cached locally for future use.

### 4. Configure API Keys

```bash
# Copy template to actual .env file
cp .env.template .env

# Edit .env and add your Anthropic API key
# ANTHROPIC_API_KEY=your_key_here
```

Get your API key from: https://console.anthropic.com/

## Usage

### Quick Start: Classify All Papers

```bash
# Navigate to project root
cd ieee-content-tagging

# Run the full pipeline with LLM refinement
python -m src.pipeline

# Or skip LLM refinement (faster, lower cost):
python -m src.pipeline --skip-llm
```

### Advanced: Using Individual Components

#### 1. Extract Taxonomy (one-time setup)

```bash
python src/extract_taxonomy.py
```

This creates `data/ieee_taxonomy.csv` with 5,941 topics and their hierarchies.

#### 2. Use Embedding Engine Directly

```python
from src.embedding import EmbeddingEngine

# Initialize
engine = EmbeddingEngine('data/ieee_taxonomy.csv')

# Find top 50 similar terms for a paper
with open('papers/paper01.txt', 'r') as f:
    paper_text = f.read()

results = engine.find_top_similar(paper_text, top_k=50)

# Results: [(topic, similarity_score, metadata), ...]
for topic, score, metadata in results[:10]:
    print(f"{topic}: {score:.4f}")
```

#### 3. Use LLM Refiner

```python
from src.embedding import EmbeddingEngine
from src.llm_refiner import LLMRefiner

# Get top 50 terms
engine = EmbeddingEngine('data/ieee_taxonomy.csv')
top_50 = engine.find_top_similar(paper_text, top_k=50)

# Refine to top 10 with LLM
refiner = LLMRefiner()
top_10 = refiner.refine_classification(paper_text, top_50)

# Results include relevance scores
for item in top_10:
    print(f"{item['topic']}: {item['relevance_score']:.2f}")
    print(f"  Reasoning: {item['reasoning']}")
```

### Command-Line Options

```bash
python -m src.pipeline --help

Options:
  --papers-dir PAPERS_DIR         Directory with paper text files (default: papers)
  --output-csv OUTPUT_CSV         Output CSV file path (default: results/classifications.csv)
  --taxonomy-csv TAXONOMY_CSV     Path to taxonomy CSV (default: data/ieee_taxonomy.csv)
  --skip-llm                      Skip LLM refinement, use only similarity
  --top-k-initial TOP_K_INITIAL   Initial similar terms to find (default: 50)
  --top-k-final TOP_K_FINAL       Final terms to select (default: 10)
```

### Example: Custom Classification

```bash
# Classify papers in custom directory
python -m src.pipeline \
    --papers-dir my_papers \
    --output-csv my_results/classifications.csv \
    --skip-llm  # Optional: faster, no API cost
```

## Input Format

### Paper Files

Place paper text files in the `papers/` directory:
- Format: Plain text (`.txt`)
- Encoding: UTF-8
- Can include title, abstract, and body text

Example structure:
```
papers/
├── paper01.txt
├── paper02.txt
├── my_research.txt
└── ...
```

## Output Format

### CSV Columns

The output CSV (`results/classifications.csv`) contains:

| Column | Description |
|--------|-------------|
| `paper_id` | Filename without extension |
| `rank` | Ranking (1-10) |
| `topic` | IEEE taxonomy term |
| `relevance_score` | Score from 0 to 1 |
| `reasoning` | LLM explanation (or source if LLM not used) |

### Example Output

```
paper_id,rank,topic,relevance_score,reasoning
paper01,1,Virtual Reality,0.92,"The paper focuses on VR training systems and adaptive VR applications..."
paper01,2,Affective Computing,0.87,"Mental workload and affective states are central to the study..."
paper01,3,Human-Computer Interaction,0.81,"User experience and interaction paradigms are key aspects..."
...
```

## How It Works

### 1. Taxonomy Extraction

- Parses IEEE taxonomy RDF/XML format
- Extracts topic labels and parent-child relationships (skos:broader)
- Builds hierarchy paths using "//" as separator (e.g., "Engineering // Software // Programming Languages")
- Outputs flattened topic list with 5,941 unique terms

### 2. Embedding Phase

- Uses `sentence-transformers` with `all-mpnet-base-v2` model
- Encodes each taxonomy term as 768-dimensional vector
- Encodes paper text (first 2000 characters) as same dimension
- Embeddings are cached locally for speed

### 3. Similarity Search

- Computes cosine similarity between paper embedding and all taxonomy terms
- Returns top 50 most similar terms with similarity scores
- These serve as context for LLM refinement

### 4. LLM Refinement

- Passes paper text + top 50 terms to Claude API
- LLM performs intelligent filtering based on:
  - Paper content and research focus
  - Methodology and domains
  - Relevance of terms to specific aspects
- Returns top 10 terms with:
  - Relevance scores (0-1)
  - Brief reasoning for each score
- Temperature set to 0 for consistency

## Performance Notes

### Speed

- **Embedding only**: ~5 seconds per paper (1st run), <1 second with cache
- **With LLM**: ~30-60 seconds per paper (depends on API latency)
- **Batch processing**: Can process multiple papers in parallel

### Costs

- **Embedding**: Free (local, no API calls)
- **LLM**: Claude Haiku-4.5 is very cost-effective (~$0.80 per million input tokens)
  - Typical paper: ~1,500 tokens input + taxonomy context
  - Cost per paper: <$0.01

### Memory

- Model weights: ~400MB (cached)
- Taxonomy embeddings: ~200MB
- Embeddings cache: Automatically managed

## Troubleshooting

### Missing ANTHROPIC_API_KEY

```
ValueError: ANTHROPIC_API_KEY not found in environment
```

**Solution**: Create `.env` file and add your API key:
```bash
cp .env.template .env
# Edit .env and add your key
```

### Model Download Issues

If the first run hangs while downloading the sentence-transformer model:

```bash
# Pre-download the model
python -c "from sentence_transformers import SentenceTransformer; SentenceTransformer('all-mpnet-base-v2')"
```

### LLM Refinement Failures

If LLM calls fail:
- Check API key is valid
- Check rate limits (Claude API has usage limits)
- Check internet connection
- Use `--skip-llm` flag to continue with similarity-only results

### Out of Memory

For very large papers or limited RAM:
- Reduce `--top-k-initial` (fewer similarity comparisons)
- Process papers individually
- Use `--skip-llm` to reduce memory usage

## Configuration

### Using Different Embedding Models

Edit `src/embedding.py`:

```python
# In EmbeddingEngine.__init__:
self.model = SentenceTransformer('sentence-transformers/paraphrase-multilingual-mpnet-base-v2')
```

Available models: https://www.sbert.net/docs/pretrained_models.html

### Using Different Claude Model

Edit `src/llm_refiner.py`:

```python
# In LLMRefiner.__init__:
self.model = 'claude-opus-4'  # or other available models
```

## API Reference

### EmbeddingEngine

```python
class EmbeddingEngine:
    def __init__(self, taxonomy_csv, model_name='all-mpnet-base-v2', cache_embeddings=True)
    def find_top_similar(self, text, top_k=50) -> List[Tuple[str, float, Dict]]
    def batch_find_top_similar(self, texts, top_k=50) -> List[List]
```

### LLMRefiner

```python
class LLMRefiner:
    def __init__(self, model='claude-haiku-4.5', temperature=0)
    def refine_classification(self, paper_text, top_50_terms) -> List[Dict]
```

### ClassificationPipeline

```python
class ClassificationPipeline:
    def __init__(self, taxonomy_csv, papers_dir, output_csv, use_llm=True)
    def load_papers() -> Dict[str, str]
    def classify_paper(paper_id, paper_text) -> Dict
    def run()
```

## Development

### Running Tests

```bash
pytest tests/
```

### Code Style

```bash
# Format code
black src/

# Check style
flake8 src/
```

### Contributing

1. Create a feature branch: `git checkout -b feature/my-feature`
2. Make changes and test
3. Commit: `git commit -am 'Add feature'`
4. Push: `git push origin feature/my-feature`
5. Create Pull Request

## Citation

If you use this system in research, please cite:

```bibtex
@software{ieee_content_tagging_2025,
  title={IEEE Content Tagging System},
  author={Your Name},
  year={2025},
  url={https://github.com/yourusername/ieee-content-tagging}
}
```

## License

This project is licensed under the MIT License - see [LICENSE](LICENSE) file for details.

## Acknowledgments

- IEEE Taxonomy: https://taxonomy.ieee.org/
- Sentence Transformers: https://www.sbert.net/
- Anthropic Claude: https://www.anthropic.com/

## Support

For issues, questions, or suggestions:

1. Check existing [Issues](../../issues)
2. Search [Discussions](../../discussions)
3. Create a new issue with detailed description
4. Join our community [Discord](https://discord.gg/...)

## Changelog

### v1.0.0 (2025-06-17)

- Initial release
- Taxonomy extraction from RDF/XML
- Semantic embedding with sentence-transformers
- Top-k similarity search
- LLM-based refinement with Claude API
- CSV output format
- Comprehensive documentation

## Future Enhancements

- [ ] Web UI for interactive classification
- [ ] Batch processing with progress tracking
- [ ] Support for multiple taxonomy sources
- [ ] Fine-tuned embedding models
- [ ] Hierarchical classification output
- [ ] Integration with paper databases (arXiv, ACM Digital Library)
- [ ] Confidence scores per classification
- [ ] Feedback loop for model improvement

---

**Last Updated**: 2025-06-17  
**Maintained by**: IEEE Content Tagging Team
