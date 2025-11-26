# nlp_pipeline/evaluator.py
"""
Evaluation module for computing metrics on summarization and classification tasks.
Supports ROUGE, BLEU, accuracy, and F1 scores.
"""

import json
from typing import List, Dict, Optional, Union
from collections import defaultdict

try:
    from rouge_score import rouge_scorer
    ROUGE_AVAILABLE = True
except ImportError:
    ROUGE_AVAILABLE = False
    print("Warning: rouge_score not installed. Install with: pip install rouge-score")

try:
    from nltk.translate.bleu_score import sentence_bleu, SmoothingFunction
    from nltk.tokenize import word_tokenize
    import nltk
    BLEU_AVAILABLE = True
    # Download required NLTK data
    try:
        nltk.data.find('tokenizers/punkt')
    except LookupError:
        nltk.download('punkt', quiet=True)
except ImportError:
    BLEU_AVAILABLE = False
    print("Warning: nltk not installed. Install with: pip install nltk")

try:
    from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score
    SKLEARN_AVAILABLE = True
except ImportError:
    SKLEARN_AVAILABLE = False
    print("Warning: scikit-learn not installed. Install with: pip install scikit-learn")


class SummarizationEvaluator:
    """Evaluator for summarization tasks using ROUGE and BLEU metrics."""
    
    def __init__(self, use_stemmer: bool = True):
        """
        Initialize the summarization evaluator.
        
        Args:
            use_stemmer: Whether to use stemming for ROUGE calculation
        """
        self.use_stemmer = use_stemmer
        if ROUGE_AVAILABLE:
            self.rouge_scorer = rouge_scorer.RougeScorer(
                ['rouge1', 'rouge2', 'rougeL', 'rougeLsum'],
                use_stemmer=use_stemmer
            )
        else:
            self.rouge_scorer = None
    
    def compute_rouge(
        self, 
        reference: str, 
        candidate: str
    ) -> Dict[str, Dict[str, float]]:
        """
        Compute ROUGE scores between reference and candidate summaries.
        
        Args:
            reference: Reference summary (ground truth)
            candidate: Candidate summary (model output)
            
        Returns:
            Dictionary with ROUGE-1, ROUGE-2, ROUGE-L, and ROUGE-Lsum scores
            Each score contains precision, recall, and fmeasure
        """
        if not ROUGE_AVAILABLE:
            raise ImportError("rouge_score package is required. Install with: pip install rouge-score")
        
        if self.rouge_scorer is None:
            self.rouge_scorer = rouge_scorer.RougeScorer(
                ['rouge1', 'rouge2', 'rougeL', 'rougeLsum'],
                use_stemmer=self.use_stemmer
            )
        
        scores = self.rouge_scorer.score(reference, candidate)
        
        # Convert to dictionary format
        result = {}
        for metric_name, score in scores.items():
            result[metric_name] = {
                'precision': score.precision,
                'recall': score.recall,
                'fmeasure': score.fmeasure
            }
        
        return result
    
    def compute_bleu(
        self, 
        reference: str, 
        candidate: str,
        smoothing: bool = True
    ) -> float:
        """
        Compute BLEU score between reference and candidate summaries.
        
        Args:
            reference: Reference summary (ground truth)
            candidate: Candidate summary (model output)
            smoothing: Whether to use smoothing function
            
        Returns:
            BLEU score (0-1)
        """
        if not BLEU_AVAILABLE:
            raise ImportError("nltk package is required. Install with: pip install nltk")
        
        # Tokenize
        ref_tokens = word_tokenize(reference.lower())
        cand_tokens = word_tokenize(candidate.lower())
        
        # Handle empty cases
        if len(cand_tokens) == 0:
            return 0.0
        if len(ref_tokens) == 0:
            return 0.0
        
        # BLEU expects list of reference tokens (can be multiple references)
        references = [ref_tokens]
        
        try:
            if smoothing:
                smoothing_function = SmoothingFunction().method1
                score = sentence_bleu(references, cand_tokens, smoothing_function=smoothing_function)
            else:
                score = sentence_bleu(references, cand_tokens)
            return score
        except (TypeError, ValueError) as e:
            # Handle Python 3.12 compatibility issue with NLTK
            # Fallback to a simple n-gram precision calculation
            if "_normalize" in str(e) or "Fraction" in str(e):
                # Simple BLEU-like score using n-gram precision
                return self._compute_simple_bleu(ref_tokens, cand_tokens)
            else:
                raise e
    
    def _compute_simple_bleu(self, ref_tokens: List[str], cand_tokens: List[str]) -> float:
        """
        Simple BLEU-like score computation as fallback for Python 3.12 compatibility.
        Computes geometric mean of n-gram precisions with brevity penalty.
        """
        from collections import Counter
        import math
        
        # Compute n-gram precisions for n=1 to 4
        precisions = []
        
        for n in range(1, 5):
            # Get n-grams
            ref_ngrams = Counter()
            cand_ngrams = Counter()
            
            # Reference n-grams
            for i in range(len(ref_tokens) - n + 1):
                ngram = tuple(ref_tokens[i:i+n])
                ref_ngrams[ngram] += 1
            
            # Candidate n-grams
            for i in range(len(cand_tokens) - n + 1):
                ngram = tuple(cand_tokens[i:i+n])
                cand_ngrams[ngram] += 1
            
            # Compute precision
            matches = sum(min(ref_ngrams[ngram], cand_ngrams[ngram]) for ngram in cand_ngrams)
            total = sum(cand_ngrams.values())
            
            if total > 0:
                precision = matches / total
            else:
                precision = 0.0
            
            precisions.append(precision)
        
        # Geometric mean of precisions
        if all(p > 0 for p in precisions):
            geometric_mean = math.exp(sum(math.log(p) for p in precisions) / len(precisions))
        else:
            geometric_mean = 0.0
        
        # Brevity penalty
        ref_len = len(ref_tokens)
        cand_len = len(cand_tokens)
        
        if cand_len > ref_len:
            bp = 1.0
        else:
            bp = math.exp(1 - ref_len / cand_len) if cand_len > 0 else 0.0
        
        # Final BLEU score
        bleu_score = bp * geometric_mean
        return min(bleu_score, 1.0)  # Cap at 1.0
    
    def evaluate_batch(
        self,
        references: List[str],
        candidates: List[str],
        compute_bleu: bool = True
    ) -> Dict[str, Union[float, Dict[str, float]]]:
        """
        Evaluate a batch of summaries.
        
        Args:
            references: List of reference summaries
            candidates: List of candidate summaries
            compute_bleu: Whether to compute BLEU scores
            
        Returns:
            Dictionary with average ROUGE and BLEU scores
        """
        if len(references) != len(candidates):
            raise ValueError(f"References and candidates must have same length. "
                           f"Got {len(references)} references and {len(candidates)} candidates")
        
        # Aggregate ROUGE scores
        rouge_scores = defaultdict(lambda: {'precision': [], 'recall': [], 'fmeasure': []})
        bleu_scores = []
        
        for ref, cand in zip(references, candidates):
            # Compute ROUGE
            rouge = self.compute_rouge(ref, cand)
            for metric_name, scores in rouge.items():
                rouge_scores[metric_name]['precision'].append(scores['precision'])
                rouge_scores[metric_name]['recall'].append(scores['recall'])
                rouge_scores[metric_name]['fmeasure'].append(scores['fmeasure'])
            
            # Compute BLEU
            if compute_bleu:
                bleu = self.compute_bleu(ref, cand)
                bleu_scores.append(bleu)
        
        # Average ROUGE scores
        avg_rouge = {}
        for metric_name, scores in rouge_scores.items():
            avg_rouge[metric_name] = {
                'precision': sum(scores['precision']) / len(scores['precision']),
                'recall': sum(scores['recall']) / len(scores['recall']),
                'fmeasure': sum(scores['fmeasure']) / len(scores['fmeasure'])
            }
        
        result = {'rouge': avg_rouge}
        
        if compute_bleu and bleu_scores:
            result['bleu'] = sum(bleu_scores) / len(bleu_scores)
        
        return result


class ClassificationEvaluator:
    """Evaluator for classification tasks using accuracy, F1, precision, and recall."""
    
    def __init__(self):
        """Initialize the classification evaluator."""
        if not SKLEARN_AVAILABLE:
            raise ImportError("scikit-learn package is required. Install with: pip install scikit-learn")
    
    def compute_metrics(
        self,
        y_true: List[Union[int, str]],
        y_pred: List[Union[int, str]],
        average: str = 'weighted'
    ) -> Dict[str, float]:
        """
        Compute classification metrics.
        
        Args:
            y_true: True labels
            y_pred: Predicted labels
            average: Averaging strategy for multi-class ('weighted', 'macro', 'micro', None)
            
        Returns:
            Dictionary with accuracy, F1, precision, and recall scores
        """
        if not SKLEARN_AVAILABLE:
            raise ImportError("scikit-learn package is required. Install with: pip install scikit-learn")
        
        accuracy = accuracy_score(y_true, y_pred)
        f1 = f1_score(y_true, y_pred, average=average, zero_division=0)
        precision = precision_score(y_true, y_pred, average=average, zero_division=0)
        recall = recall_score(y_true, y_pred, average=average, zero_division=0)
        
        return {
            'accuracy': float(accuracy),
            'f1': float(f1),
            'precision': float(precision),
            'recall': float(recall)
        }


def load_evaluation_data(data_path: str) -> List[Dict[str, str]]:
    """
    Load evaluation data from a JSON or CSV file.
    
    Expected format (JSON):
    [
        {"text": "input text", "summary": "reference summary"},
        ...
    ]
    
    Or CSV with columns: text, summary (or reference_summary)
    
    Args:
        data_path: Path to data file
        
    Returns:
        List of dictionaries with 'text' and 'summary' keys
    """
    import os
    import csv
    
    if not os.path.exists(data_path):
        raise FileNotFoundError(f"Data file not found: {data_path}")
    
    data = []
    
    if data_path.endswith('.json'):
        with open(data_path, 'r', encoding='utf-8') as f:
            data = json.load(f)
    elif data_path.endswith('.csv'):
        with open(data_path, 'r', encoding='utf-8') as f:
            reader = csv.DictReader(f)
            for row in reader:
                # Handle different column name variations
                summary_key = None
                for key in ['summary', 'reference_summary', 'reference', 'ground_truth']:
                    if key in row:
                        summary_key = key
                        break
                
                if summary_key:
                    data.append({
                        'text': row.get('text', ''),
                        'summary': row[summary_key]
                    })
    else:
        raise ValueError(f"Unsupported file format. Use .json or .csv")
    
    return data


def save_evaluation_results(results: Dict, output_path: str):
    """
    Save evaluation results to a JSON file.
    
    Args:
        results: Dictionary containing evaluation metrics
        output_path: Path to save results
    """
    with open(output_path, 'w', encoding='utf-8') as f:
        json.dump(results, f, indent=2, ensure_ascii=False)
    
    print(f"✅ Evaluation results saved to {output_path}")

