# Contributing to IEEE Content Tagging

Thank you for your interest in contributing! We welcome contributions from the community.

## How to Contribute

### 1. Report Bugs

Found a bug? Please create an issue with:
- Clear description of the problem
- Steps to reproduce
- Expected vs actual behavior
- Your environment (Python version, OS, etc.)

### 2. Suggest Enhancements

Have an idea? Submit a feature request with:
- Clear description of the enhancement
- Motivation and use cases
- Potential implementation approach

### 3. Submit Code Changes

1. Fork the repository
2. Create a feature branch: `git checkout -b feature/amazing-feature`
3. Make your changes following the code style guidelines
4. Add or update tests as needed
5. Commit with clear messages: `git commit -m 'Add amazing feature'`
6. Push to your branch: `git push origin feature/amazing-feature`
7. Open a Pull Request

## Development Setup

```bash
# Clone your fork
git clone https://github.com/YOUR_USERNAME/ieee-content-tagging.git
cd ieee-content-tagging

# Create virtual environment
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate

# Install dependencies (including dev tools)
pip install -r requirements.txt

# Set up pre-commit hooks (optional but recommended)
pip install pre-commit
pre-commit install
```

## Code Style

We follow PEP 8 with some preferences:

```bash
# Format code with black
black src/

# Check style with flake8
flake8 src/ --max-line-length=100

# Type hints are appreciated for public functions
def refine_classification(self, text: str, terms: List[Dict]) -> List[Dict]:
    """Clear docstring following Google style."""
    pass
```

## Testing

Please add tests for new functionality:

```bash
# Run tests
pytest tests/

# Run with coverage
pytest --cov=src tests/
```

## Documentation

- Update README.md for user-facing changes
- Add docstrings to all public functions/classes
- Include examples for complex features
- Update CHANGELOG.md with notable changes

## Commit Messages

Follow conventional commits format:

```
feat: add new embedding model support
fix: correct cosine similarity calculation
docs: update API documentation
test: add tests for LLM refiner
refactor: simplify embedding cache logic
chore: update dependencies
```

## Pull Request Process

1. Ensure code passes all tests and style checks
2. Update documentation as needed
3. Fill out the PR template
4. Request review from maintainers
5. Address any feedback
6. Maintainers will merge when ready

## Review Guidelines

When reviewing PRs:
- Focus on code quality, not personal style
- Suggest improvements constructively
- Acknowledge good work
- Ask questions to understand intent

## License

By contributing, you agree that your contributions will be licensed under the MIT License.

## Questions?

Open a discussion in the [Discussions](../../discussions) tab or reach out to the maintainers.

Thank you for making this project better! 🎉
