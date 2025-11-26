# evaluate.py
"""
Evaluation script for EZLearn summarization pipeline.
Computes metrics (ROUGE, BLEU) and benchmarks against other models.
"""

import os
import sys
import argparse
import json
from typing import List, Dict, Optional

# Suppress TensorFlow warnings
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '2'
os.environ['TF_ENABLE_ONEDNN_OPTS'] = '0'

from evaluation.evaluator import (
    SummarizationEvaluator,
    ClassificationEvaluator,
    load_evaluation_data,
    save_evaluation_results
)
from evaluation.benchmark import (
    ModelBenchmark,
    BARTBenchmark,
    T5Benchmark,
    PEGASUSBenchmark,
    EZLearnBenchmark
)
from project_pipeline.summarizer import load_summarizer, summarize_text
from project_pipeline.extractors import get_text_from_file
from project_pipeline.preprocess import clean_text


def evaluate_ezlearn(
    data_path: str,
    output_path: Optional[str] = None,
    compute_bleu: bool = True
) -> Dict:
    """
    Evaluate EZLearn model on a dataset.
    
    Args:
        data_path: Path to evaluation data (JSON or CSV)
        output_path: Optional path to save results
        compute_bleu: Whether to compute BLEU scores
        
    Returns:
        Dictionary with evaluation results
    """
    print("="*60)
    print("Evaluating EZLearn Model")
    print("="*60)
    
    # Load data
    print(f"\nLoading evaluation data from: {data_path}")
    data = load_evaluation_data(data_path)
    print(f"✅ Loaded {len(data)} samples")
    
    # Extract texts and references
    texts = [item['text'] for item in data]
    references = [item['summary'] for item in data]
    
    # Load EZLearn summarizer
    print("\nLoading EZLearn summarizer...")
    summarizer = load_summarizer()
    print("✅ Summarizer loaded")
    
    # Generate summaries
    print(f"\nGenerating summaries for {len(texts)} texts...")
    candidates = []
    for i, text in enumerate(texts):
        if (i + 1) % 10 == 0:
            print(f"  Processed {i + 1}/{len(texts)} texts...")
        try:
            # Clean text if needed
            clean = clean_text(text)
            summary = summarize_text(summarizer, clean)
            candidates.append(summary)
        except Exception as e:
            print(f"  ⚠️ Error summarizing text {i + 1}: {e}")
            candidates.append("")
    
    # Evaluate
    print("\nComputing evaluation metrics...")
    evaluator = SummarizationEvaluator()
    results = evaluator.evaluate_batch(references, candidates, compute_bleu=compute_bleu)
    
    # Add candidates to results
    results['candidates'] = candidates
    results['references'] = references
    
    # Save results
    if output_path:
        save_evaluation_results(results, output_path)
    
    # Print summary
    print("\n" + "="*60)
    print("Evaluation Results Summary")
    print("="*60)
    print(f"\nROUGE-1 F-measure: {results['rouge']['rouge1']['fmeasure']:.4f}")
    print(f"ROUGE-2 F-measure: {results['rouge']['rouge2']['fmeasure']:.4f}")
    print(f"ROUGE-L F-measure: {results['rouge']['rougeL']['fmeasure']:.4f}")
    if 'bleu' in results:
        print(f"BLEU Score: {results['bleu']:.4f}")
    
    return results


def benchmark_models(
    data_path: str,
    output_path: Optional[str] = None,
    models: Optional[List[str]] = None,
    compute_bleu: bool = True
) -> Dict:
    """
    Benchmark EZLearn against other models.
    
    Args:
        data_path: Path to evaluation data (JSON or CSV)
        output_path: Optional path to save results
        models: List of models to benchmark (None = all: ezlearn, bart, t5, pegasus)
        compute_bleu: Whether to compute BLEU scores
        
    Returns:
        Dictionary with benchmark results
    """
    print("="*60)
    print("Benchmarking Models")
    print("="*60)
    
    # Load data
    print(f"\nLoading evaluation data from: {data_path}")
    data = load_evaluation_data(data_path)
    print(f"✅ Loaded {len(data)} samples")
    
    # Extract texts and references
    texts = [item['text'] for item in data]
    references = [item['summary'] for item in data]
    
    # Initialize benchmark
    benchmark = ModelBenchmark()
    
    # Register models
    if models is None:
        models = ['ezlearn', 'bart', 't5', 'pegasus']
    
    if 'ezlearn' in models:
        benchmark.register_model('ezlearn', EZLearnBenchmark())
    if 'bart' in models:
        benchmark.register_model('bart', BARTBenchmark())
    if 't5' in models:
        benchmark.register_model('t5', T5Benchmark())
    if 'pegasus' in models:
        benchmark.register_model('pegasus', PEGASUSBenchmark())
    
    # Run benchmark
    results = benchmark.benchmark(
        texts, 
        references, 
        model_names=models,
        compute_bleu=compute_bleu
    )
    
    # Compare results
    comparison = benchmark.compare_results(results)
    
    # Prepare output
    output = {
        'benchmark_results': results,
        'comparison': comparison
    }
    
    # Save results
    if output_path:
        save_evaluation_results(output, output_path)
    
    # Print comparison
    print("\n" + "="*60)
    print("Benchmark Comparison Summary")
    print("="*60)
    
    print("\nROUGE-1 F-measure:")
    for model_name in models:
        if model_name in comparison['models']:
            score = comparison['models'][model_name].get('rouge1_f', 'N/A')
            marker = " 🏆" if comparison['best_rouge1_f'] == model_name else ""
            print(f"  {model_name:12s}: {score:.4f}{marker}")
    
    print("\nROUGE-2 F-measure:")
    for model_name in models:
        if model_name in comparison['models']:
            score = comparison['models'][model_name].get('rouge2_f', 'N/A')
            marker = " 🏆" if comparison['best_rouge2_f'] == model_name else ""
            print(f"  {model_name:12s}: {score:.4f}{marker}")
    
    print("\nROUGE-L F-measure:")
    for model_name in models:
        if model_name in comparison['models']:
            score = comparison['models'][model_name].get('rougeL_f', 'N/A')
            marker = " 🏆" if comparison['best_rougeL_f'] == model_name else ""
            print(f"  {model_name:12s}: {score:.4f}{marker}")
    
    if compute_bleu:
        print("\nBLEU Score:")
        for model_name in models:
            if model_name in comparison['models']:
                score = comparison['models'][model_name].get('bleu', 'N/A')
                marker = " 🏆" if comparison['best_bleu'] == model_name else ""
                print(f"  {model_name:12s}: {score:.4f}{marker}")
    
    return output


def main():
    parser = argparse.ArgumentParser(
        description="Evaluate EZLearn summarization model and benchmark against other models"
    )
    
    subparsers = parser.add_subparsers(dest='mode', help='Evaluation mode')
    
    # Eval mode
    eval_parser = subparsers.add_parser('eval', help='Evaluate EZLearn model')
    eval_parser.add_argument(
        '--data_path',
        type=str,
        required=True,
        help='Path to evaluation data (JSON or CSV)'
    )
    eval_parser.add_argument(
        '--output_path',
        type=str,
        default=None,
        help='Path to save evaluation results (JSON)'
    )
    eval_parser.add_argument(
        '--no_bleu',
        action='store_true',
        help='Skip BLEU score computation'
    )
    
    # Benchmark mode
    benchmark_parser = subparsers.add_parser('benchmark', help='Benchmark against other models')
    benchmark_parser.add_argument(
        '--data_path',
        type=str,
        required=True,
        help='Path to evaluation data (JSON or CSV)'
    )
    benchmark_parser.add_argument(
        '--output_path',
        type=str,
        default=None,
        help='Path to save benchmark results (JSON)'
    )
    benchmark_parser.add_argument(
        '--models',
        type=str,
        nargs='+',
        choices=['ezlearn', 'bart', 't5', 'pegasus'],
        default=None,
        help='Models to benchmark (default: all)'
    )
    benchmark_parser.add_argument(
        '--no_bleu',
        action='store_true',
        help='Skip BLEU score computation'
    )
    
    args = parser.parse_args()
    
    if args.mode == 'eval':
        output_path = args.output_path or 'evaluation_results.json'
        evaluate_ezlearn(
            args.data_path,
            output_path=output_path,
            compute_bleu=not args.no_bleu
        )
    elif args.mode == 'benchmark':
        output_path = args.output_path or 'benchmark_results.json'
        benchmark_models(
            args.data_path,
            output_path=output_path,
            models=args.models,
            compute_bleu=not args.no_bleu
        )
    else:
        parser.print_help()
        sys.exit(1)


if __name__ == "__main__":
    main()

