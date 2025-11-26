# evaluation/__init__.py
"""
Evaluation package for EZLearn.
Provides evaluation metrics and benchmarking capabilities.
"""

from .evaluator import (
    SummarizationEvaluator,
    ClassificationEvaluator,
    load_evaluation_data,
    save_evaluation_results
)

from .benchmark import (
    ModelBenchmark,
    BARTBenchmark,
    T5Benchmark,
    PEGASUSBenchmark,
    EZLearnBenchmark
)

__all__ = [
    'SummarizationEvaluator',
    'ClassificationEvaluator',
    'load_evaluation_data',
    'save_evaluation_results',
    'ModelBenchmark',
    'BARTBenchmark',
    'T5Benchmark',
    'PEGASUSBenchmark',
    'EZLearnBenchmark'
]

