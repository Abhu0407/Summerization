# EZLearn Evaluation Guide

This guide explains how to evaluate the EZLearn summarization model and benchmark it against other state-of-the-art models.

## Overview

The evaluation system provides:
- **ROUGE metrics** (ROUGE-1, ROUGE-2, ROUGE-L, ROUGE-Lsum) for summarization quality
- **BLEU scores** for n-gram overlap evaluation
- **Accuracy, F1, Precision, Recall** for classification tasks
- **Benchmarking** against BART, T5, and PEGASUS models

## Installation

Make sure you have installed all required dependencies:

```bash
pip install -r requirements.txt
```

The evaluation system requires:
- `rouge-score` - For ROUGE metric computation
- `nltk` - For BLEU score computation and tokenization
- `scikit-learn` - For classification metrics (already included)

## Data Format

Evaluation data should be in JSON or CSV format.

### JSON Format

```json
[
  {
    "text": "Input text to summarize...",
    "summary": "Reference summary (ground truth)..."
  },
  ...
]
```

### CSV Format

CSV files should have columns:
- `text` - Input text to summarize
- `summary` or `reference_summary` or `reference` or `ground_truth` - Reference summary

Example:
```csv
text,summary
"Long input text...","Reference summary..."
```

See `evaluation_data_example.json` for a complete example.

## Usage

### 1. Evaluate EZLearn Model Only

Evaluate the EZLearn model on your dataset:

```bash
python evaluate.py eval --data_path evaluation_data.json --output_path results.json
```

Options:
- `--data_path`: Path to your evaluation data (JSON or CSV)
- `--output_path`: Path to save results (default: `evaluation_results.json`)
- `--no_bleu`: Skip BLEU score computation (faster)

Example:
```bash
python evaluate.py eval --data_path evaluation_data_example.json --output_path ezlearn_results.json
```

### 2. Benchmark Against Other Models

Compare EZLearn against BART, T5, and PEGASUS:

```bash
python evaluate.py benchmark --data_path evaluation_data.json --output_path benchmark_results.json
```

Options:
- `--data_path`: Path to your evaluation data (JSON or CSV)
- `--output_path`: Path to save results (default: `benchmark_results.json`)
- `--models`: Specify which models to benchmark (choices: `ezlearn`, `bart`, `t5`, `pegasus`)
  - Default: all models
- `--no_bleu`: Skip BLEU score computation

Examples:
```bash
# Benchmark all models
python evaluate.py benchmark --data_path evaluation_data.json

# Benchmark only EZLearn and BART
python evaluate.py benchmark --data_path evaluation_data.json --models ezlearn bart

# Benchmark without BLEU (faster)
python evaluate.py benchmark --data_path evaluation_data.json --no_bleu
```

## Understanding Metrics

### ROUGE Scores

ROUGE (Recall-Oriented Understudy for Gisting Evaluation) measures overlap between generated and reference summaries:

- **ROUGE-1**: Unigram (word) overlap
- **ROUGE-2**: Bigram overlap
- **ROUGE-L**: Longest Common Subsequence (LCS) based
- **ROUGE-Lsum**: LCS-based at summary level

Each ROUGE score includes:
- **Precision**: Fraction of generated n-grams in reference
- **Recall**: Fraction of reference n-grams in generated summary
- **F-measure**: Harmonic mean of precision and recall

Higher scores (0-1) indicate better quality.

### BLEU Score

BLEU (Bilingual Evaluation Understudy) measures n-gram precision between generated and reference summaries. Score range: 0-1, higher is better.

### Classification Metrics

For classification tasks:
- **Accuracy**: Fraction of correctly classified samples
- **F1 Score**: Harmonic mean of precision and recall
- **Precision**: Fraction of positive predictions that are correct
- **Recall**: Fraction of positive samples correctly identified

## Output Format

### Evaluation Results

```json
{
  "rouge": {
    "rouge1": {
      "precision": 0.45,
      "recall": 0.42,
      "fmeasure": 0.43
    },
    "rouge2": { ... },
    "rougeL": { ... },
    "rougeLsum": { ... }
  },
  "bleu": 0.35,
  "candidates": ["generated summary 1", ...],
  "references": ["reference summary 1", ...]
}
```

### Benchmark Results

```json
{
  "benchmark_results": {
    "ezlearn": {
      "metrics": { ... },
      "candidates": [ ... ]
    },
    "bart": { ... },
    "t5": { ... },
    "pegasus": { ... }
  },
  "comparison": {
    "models": {
      "ezlearn": {
        "rouge1_f": 0.43,
        "rouge2_f": 0.28,
        "rougeL_f": 0.40,
        "bleu": 0.35
      },
      ...
    },
    "best_rouge1_f": "bart",
    "best_rouge2_f": "t5",
    ...
  }
}
```

## Programmatic Usage

You can also use the evaluation modules programmatically:

```python
from evaluation.evaluator import SummarizationEvaluator

evaluator = SummarizationEvaluator()

# Single evaluation
rouge_scores = evaluator.compute_rouge(reference, candidate)
bleu_score = evaluator.compute_bleu(reference, candidate)

# Batch evaluation
results = evaluator.evaluate_batch(references, candidates)
```

```python
from evaluation.benchmark import ModelBenchmark, BARTBenchmark, EZLearnBenchmark

benchmark = ModelBenchmark()
benchmark.register_model('ezlearn', EZLearnBenchmark())
benchmark.register_model('bart', BARTBenchmark())

results = benchmark.benchmark(texts, references, model_names=['ezlearn', 'bart'])
comparison = benchmark.compare_results(results)
```

## Tips

1. **Data Quality**: Ensure your reference summaries are high-quality and representative
2. **Dataset Size**: Larger datasets (100+ samples) provide more reliable metrics
3. **GPU Usage**: Benchmark models will use GPU if available (faster inference)
4. **Memory**: Large models (BART-large, T5-base) require significant RAM/VRAM
5. **Time**: Benchmarking multiple models can take time; consider using `--no_bleu` for faster runs

## Troubleshooting

### Missing Dependencies
```bash
pip install rouge-score nltk
```

### NLTK Data Download
If you see NLTK errors, download required data:
```python
import nltk
nltk.download('punkt')
```

### CUDA/GPU Issues
Models will automatically use CPU if CUDA is unavailable. For CPU-only:
```python
import os
os.environ['CUDA_VISIBLE_DEVICES'] = ''
```

### Model Download
First-time benchmarking will download models from Hugging Face (several GB). Ensure stable internet connection.

## Example Workflow

1. **Prepare your data**:
   ```bash
   # Create evaluation_data.json with your test set
   ```

2. **Evaluate EZLearn**:
   ```bash
   python evaluate.py eval --data_path evaluation_data.json
   ```

3. **Benchmark against baselines**:
   ```bash
   python evaluate.py benchmark --data_path evaluation_data.json
   ```

4. **Compare results**:
   - Check the output JSON files
   - Look for models with 🏆 markers in console output
   - Analyze which model performs best on your specific dataset

## References

- ROUGE: Lin, C.Y. (2004). ROUGE: A Package for Automatic Evaluation of Summaries
- BLEU: Papineni et al. (2002). BLEU: a Method for Automatic Evaluation of Machine Translation
- Hugging Face Transformers: https://huggingface.co/docs/transformers

