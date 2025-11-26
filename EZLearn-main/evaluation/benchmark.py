# nlp_pipeline/benchmark.py
"""
Benchmarking module for comparing EZLearn against other summarization models.
Supports BART, T5, and PEGASUS models from Hugging Face.
"""

import os
import torch
from typing import List, Dict, Optional, Union
from transformers import (
    AutoTokenizer, 
    AutoModelForSeq2SeqLM,
    BartForConditionalGeneration,
    BartTokenizer,
    T5ForConditionalGeneration,
    T5Tokenizer,
    PegasusForConditionalGeneration,
    PegasusTokenizer
)

from .evaluator import SummarizationEvaluator
from project_pipeline.config import DEVICE


class BenchmarkModel:
    """Base class for benchmark models."""
    
    def __init__(self, model_name: str, tokenizer_name: Optional[str] = None):
        """
        Initialize a benchmark model.
        
        Args:
            model_name: Hugging Face model identifier
            tokenizer_name: Optional tokenizer name (defaults to model_name)
        """
        self.model_name = model_name
        self.tokenizer_name = tokenizer_name or model_name
        self.model = None
        self.tokenizer = None
        self.device = DEVICE
    
    def load(self):
        """Load the model and tokenizer."""
        raise NotImplementedError
    
    def summarize(self, text: str, max_length: int = 180, min_length: int = 60) -> str:
        """Generate a summary for the given text."""
        raise NotImplementedError
    
    def summarize_batch(self, texts: List[str], **kwargs) -> List[str]:
        """Generate summaries for a batch of texts."""
        return [self.summarize(text, **kwargs) for text in texts]


class BARTBenchmark(BenchmarkModel):
    """BART model for benchmarking."""
    
    def __init__(self):
        super().__init__("facebook/bart-large-cnn")
    
    def load(self):
        """Load BART model and tokenizer."""
        print(f"Loading BART model: {self.model_name}")
        self.tokenizer = BartTokenizer.from_pretrained(self.model_name)
        self.model = BartForConditionalGeneration.from_pretrained(self.model_name)
        self.model.to(self.device)
        self.model.eval()
        print("✅ BART model loaded")
    
    def summarize(self, text: str, max_length: int = 180, min_length: int = 60) -> str:
        """Generate summary using BART."""
        if self.model is None or self.tokenizer is None:
            self.load()
        
        # Tokenize
        inputs = self.tokenizer(
            text,
            max_length=1024,
            truncation=True,
            return_tensors="pt"
        ).to(self.device)
        
        # Generate
        with torch.no_grad():
            summary_ids = self.model.generate(
                inputs["input_ids"],
                max_length=max_length,
                min_length=min_length,
                num_beams=4,
                early_stopping=True,
                no_repeat_ngram_size=3
            )
        
        # Decode
        summary = self.tokenizer.decode(summary_ids[0], skip_special_tokens=True)
        return summary


class T5Benchmark(BenchmarkModel):
    """T5 model for benchmarking."""
    
    def __init__(self):
        super().__init__("t5-base")
    
    def load(self):
        """Load T5 model and tokenizer."""
        print(f"Loading T5 model: {self.model_name}")
        self.tokenizer = T5Tokenizer.from_pretrained(self.model_name)
        self.model = T5ForConditionalGeneration.from_pretrained(self.model_name)
        self.model.to(self.device)
        self.model.eval()
        print("✅ T5 model loaded")
    
    def summarize(self, text: str, max_length: int = 180, min_length: int = 60) -> str:
        """Generate summary using T5."""
        if self.model is None or self.tokenizer is None:
            self.load()
        
        # T5 requires a prefix
        input_text = f"summarize: {text}"
        
        # Tokenize
        inputs = self.tokenizer(
            input_text,
            max_length=512,
            truncation=True,
            return_tensors="pt"
        ).to(self.device)
        
        # Generate
        with torch.no_grad():
            summary_ids = self.model.generate(
                inputs["input_ids"],
                max_length=max_length,
                min_length=min_length,
                num_beams=4,
                early_stopping=True
            )
        
        # Decode
        summary = self.tokenizer.decode(summary_ids[0], skip_special_tokens=True)
        return summary


class PEGASUSBenchmark(BenchmarkModel):
    """PEGASUS model for benchmarking."""
    
    def __init__(self):
        super().__init__("google/pegasus-xsum")
    
    def load(self):
        """Load PEGASUS model and tokenizer."""
        print(f"Loading PEGASUS model: {self.model_name}")
        self.tokenizer = PegasusTokenizer.from_pretrained(self.model_name)
        self.model = PegasusForConditionalGeneration.from_pretrained(self.model_name)
        self.model.to(self.device)
        self.model.eval()
        print("✅ PEGASUS model loaded")
    
    def summarize(self, text: str, max_length: int = 180, min_length: int = 60) -> str:
        """Generate summary using PEGASUS."""
        if self.model is None or self.tokenizer is None:
            self.load()
        
        # Tokenize
        inputs = self.tokenizer(
            text,
            max_length=1024,
            truncation=True,
            padding="max_length",
            return_tensors="pt"
        ).to(self.device)
        
        # Generate
        with torch.no_grad():
            summary_ids = self.model.generate(
                inputs["input_ids"],
                max_length=max_length,
                min_length=min_length,
                num_beams=4,
                early_stopping=True
            )
        
        # Decode
        summary = self.tokenizer.decode(summary_ids[0], skip_special_tokens=True)
        return summary


class EZLearnBenchmark:
    """EZLearn model wrapper for benchmarking."""
    
    def __init__(self):
        from project_pipeline.summarizer import load_summarizer, summarize_text
        self.summarizer = None
        self.summarize_text = summarize_text
    
    def load(self):
        """Load EZLearn summarizer."""
        print("Loading EZLearn summarizer...")
        from project_pipeline.summarizer import load_summarizer
        self.summarizer = load_summarizer()
        print("✅ EZLearn summarizer loaded")
    
    def summarize(self, text: str, **kwargs) -> str:
        """Generate summary using EZLearn."""
        if self.summarizer is None:
            self.load()
        return self.summarize_text(self.summarizer, text)


class ModelBenchmark:
    """Main benchmarking class for comparing multiple models."""
    
    def __init__(self):
        self.evaluator = SummarizationEvaluator()
        self.models = {}
    
    def register_model(self, name: str, model: BenchmarkModel):
        """Register a model for benchmarking."""
        self.models[name] = model
    
    def benchmark(
        self,
        texts: List[str],
        references: List[str],
        model_names: Optional[List[str]] = None,
        compute_bleu: bool = True
    ) -> Dict[str, Dict]:
        """
        Benchmark multiple models on a dataset.
        
        Args:
            texts: List of input texts to summarize
            references: List of reference summaries
            model_names: List of model names to benchmark (None = all registered models)
            compute_bleu: Whether to compute BLEU scores
            
        Returns:
            Dictionary with results for each model
        """
        if len(texts) != len(references):
            raise ValueError("Texts and references must have the same length")
        
        if model_names is None:
            model_names = list(self.models.keys())
        
        results = {}
        
        for model_name in model_names:
            if model_name not in self.models:
                print(f"⚠️ Warning: Model '{model_name}' not found. Skipping.")
                continue
            
            print(f"\n{'='*60}")
            print(f"Benchmarking: {model_name}")
            print(f"{'='*60}")
            
            model = self.models[model_name]
            
            # Load model if not loaded
            if hasattr(model, 'load'):
                try:
                    model.load()
                except Exception as e:
                    print(f"❌ Error loading {model_name}: {e}")
                    continue
            
            # Generate summaries
            print(f"Generating summaries for {len(texts)} texts...")
            candidates = []
            for i, text in enumerate(texts):
                if (i + 1) % 10 == 0:
                    print(f"  Processed {i + 1}/{len(texts)} texts...")
                try:
                    summary = model.summarize(text)
                    candidates.append(summary)
                except Exception as e:
                    print(f"  ⚠️ Error summarizing text {i + 1}: {e}")
                    candidates.append("")  # Empty summary on error
            
            # Evaluate
            print(f"Evaluating {model_name}...")
            try:
                metrics = self.evaluator.evaluate_batch(
                    references, 
                    candidates, 
                    compute_bleu=compute_bleu
                )
                results[model_name] = {
                    'metrics': metrics,
                    'candidates': candidates
                }
                print(f"✅ {model_name} evaluation complete")
            except Exception as e:
                print(f"❌ Error evaluating {model_name}: {e}")
                results[model_name] = {'error': str(e)}
        
        return results
    
    def compare_results(self, results: Dict[str, Dict]) -> Dict:
        """
        Compare results across models and generate a summary.
        
        Args:
            results: Results dictionary from benchmark()
            
        Returns:
            Comparison summary with best performing models
        """
        comparison = {
            'models': {},
            'best_rouge1_f': None,
            'best_rouge2_f': None,
            'best_rougeL_f': None,
            'best_bleu': None
        }
        
        best_scores = {
            'rouge1_f': -1,
            'rouge2_f': -1,
            'rougeL_f': -1,
            'bleu': -1
        }
        
        for model_name, result in results.items():
            if 'error' in result:
                continue
            
            metrics = result.get('metrics', {})
            rouge = metrics.get('rouge', {})
            
            model_scores = {}
            
            # Extract ROUGE F-measures
            for rouge_type in ['rouge1', 'rouge2', 'rougeL']:
                if rouge_type in rouge:
                    f_score = rouge[rouge_type]['fmeasure']
                    model_scores[f'{rouge_type}_f'] = f_score
                    
                    if f_score > best_scores[f'{rouge_type}_f']:
                        best_scores[f'{rouge_type}_f'] = f_score
                        comparison[f'best_{rouge_type}_f'] = model_name
            
            # Extract BLEU
            if 'bleu' in metrics:
                bleu = metrics['bleu']
                model_scores['bleu'] = bleu
                if bleu > best_scores['bleu']:
                    best_scores['bleu'] = bleu
                    comparison['best_bleu'] = model_name
            
            comparison['models'][model_name] = model_scores
        
        return comparison

