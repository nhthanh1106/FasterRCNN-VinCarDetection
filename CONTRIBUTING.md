# Contributing Guidelines 🤝

Thank you for your interest in contributing to the FasterRCNN-PyTorch project!

## Getting Started

### Prerequisites
- Python 3.8+
- PyTorch 1.11+
- CUDA 11.0+ (optional, for GPU support)
- Git

### Setup Development Environment

```bash
# Clone the repository
git clone <repository-url>
cd FasterRCNN-PyTorch

# Create virtual environment
python -m venv .venv
source .venv/bin/activate  # On Windows: .venv\Scripts\activate

# Install dependencies
pip install -r requirements.txt

# Install development tools (optional)
pip install black flake8 pytest
```

## Development Workflow

### 1. Create a Feature Branch
```bash
git checkout -b feature/your-feature-name
# or for bug fixes:
git checkout -b bugfix/issue-description
```

### 2. Make Changes

- Write clean, readable code
- Follow PEP 8 style guidelines
- Add comments for complex logic
- Keep functions modular and testable

### 3. Test Your Changes

```bash
# Run tests if available
pytest

# Test with sample data
python tools/infer.py --image sample.jpg --model_path vin_car_detection/faster_rcnn_vin_car_detection.pth
```

### 4. Format Code (Optional)
```bash
# Format with black
black .

# Check with flake8
flake8 .
```

### 5. Commit & Push
```bash
git add .
git commit -m "feat: Add your feature description"
git push origin feature/your-feature-name
```

## Pull Request Process

1. **Before submitting:**
   - Ensure tests pass
   - Update documentation if needed
   - Check for conflicts with main branch

2. **PR Description:**
   - Clear title and description
   - Reference related issues
   - Explain changes and their motivation

3. **PR Guidelines:**
   - Provide before/after examples if applicable
   - Link to related issues or PRs
   - Ensure CI/CD checks pass

## Code Style

### Python Style Guide
- Follow [PEP 8](https://www.python.org/dev/peps/pep-0008/)
- Use meaningful variable names
- Add docstrings for functions and classes
- Keep functions focused and small

### Example:
```python
def calculate_map(predictions, ground_truth, iou_threshold=0.5):
    """
    Calculate Mean Average Precision.
    
    Args:
        predictions: List of predicted bounding boxes
        ground_truth: List of ground truth annotations
        iou_threshold: IoU threshold for matching (default: 0.5)
    
    Returns:
        float: mAP score
    """
    # Implementation
    pass
```

## Areas for Contribution

### 🟢 Easy Contributions
- Fix typos in documentation
- Improve README sections
- Add usage examples
- Update dependencies

### 🟡 Medium Contributions
- Add new data augmentation techniques
- Improve inference speed
- Add more evaluation metrics
- Enhance visualization tools

### 🔴 Advanced Contributions
- Multi-class detection support
- Model compression/distillation
- Ensemble methods
- Additional backbone architectures

## Reporting Issues

When reporting bugs, please include:
1. **Description:** Clear explanation of the issue
2. **Steps to reproduce:** Detailed reproduction steps
3. **Expected behavior:** What should happen
4. **Actual behavior:** What actually happened
5. **Environment:** Python version, PyTorch version, OS, GPU info
6. **Log output:** Error messages or stack traces

### Issue Template:
```
## Description
[Clear explanation]

## Steps to Reproduce
1. [Step 1]
2. [Step 2]

## Environment
- OS: [e.g., Windows 10]
- Python: [version]
- PyTorch: [version]
- CUDA: [version if applicable]

## Error Log
[Stack trace or error message]
```

## Feature Requests

For feature requests, please provide:
- **Motivation:** Why this feature is needed
- **Use case:** How it would be used
- **Implementation idea:** Suggestions for implementation
- **Alternatives:** Any alternative approaches

## Documentation

- Update [README.md](README.md) for major changes
- Add docstrings to new functions
- Include usage examples
- Keep [config/voc.yaml](config/voc.yaml) up-to-date

## Commit Message Guidelines

Use clear, descriptive commit messages:

```
feat: Add new augmentation strategy for small objects
fix: Resolve NMS threshold issue in inference
docs: Update installation instructions
refactor: Simplify RPN anchor generation code
perf: Optimize batch processing speed
test: Add unit tests for dataset loader
```

### Format:
```
<type>(<scope>): <subject>

<body>

<footer>
```

## Testing

If adding new features, please include tests:

```bash
# Run all tests
pytest

# Run specific test
pytest tests/test_model.py

# Run with coverage
pytest --cov=.
```

## Code Review Process

1. Automated checks must pass (CI/CD)
2. At least one maintainer review required
3. Address review comments
4. Merge after approval

## Questions?

- Open an issue on GitHub
- Check existing documentation
- Review project structure in README

## Code of Conduct

- Be respectful and inclusive
- Welcome diverse perspectives
- Focus on the code, not the person
- Help others learn and grow

---

**Thank you for contributing! 🎉**
