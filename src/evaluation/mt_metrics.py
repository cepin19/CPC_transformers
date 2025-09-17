"""Machine Translation evaluation metrics using sacrebleu and COMET."""

from typing import List, Dict, Any, Optional
import torch

try:
    import sacrebleu
    SACREBLEU_AVAILABLE = True
except ImportError:
    SACREBLEU_AVAILABLE = False

try:
    from comet import download_model, load_from_checkpoint
    COMET_AVAILABLE = True
except ImportError:
    COMET_AVAILABLE = False


class MTMetricsComputer:
    """Computer for machine translation evaluation metrics."""
    
    def __init__(self, metrics: List[str] = None, language: str = "en"):
        """
        Initialize MT metrics computer.
        
        Args:
            metrics: List of metrics to compute
            language: Language for evaluation (not used for sacrebleu)
        """
        if metrics is None:
            metrics = ["bleu", "chrf"]
        
        self.metrics = metrics
        self.language = language
        self.comet_model = None
        
        # Initialize COMET model if needed
        if COMET_AVAILABLE and "comet" in metrics:
            self._init_comet_model()
    
    def _init_comet_model(self):
        """Initialize COMET-XL model."""
        try:
            model_path = download_model("Unbabel/wmt22-comet-xl")
            self.comet_model = load_from_checkpoint(model_path)
        except Exception as e:
            print(f"Warning: Could not initialize COMET-XL model: {e}")                                                                                                                                                                                                                                                                             
            self.comet_model = None
    
    def compute_bleu(self, predictions: List[str], references: List[str]) -> float:
        """Compute BLEU score using sacrebleu."""
        if not SACREBLEU_AVAILABLE:
            raise ImportError("sacrebleu is required for BLEU computation")
        
        # sacrebleu expects references as a list of lists
        refs = [[ref] for ref in references]
        bleu = sacrebleu.corpus_bleu(predictions, refs)
        return bleu.score
    
    def compute_chrf(self, predictions: List[str], references: List[str]) -> float:
        """Compute CHRF score using sacrebleu."""
        if not SACREBLEU_AVAILABLE:
            raise ImportError("sacrebleu is required for CHRF computation")
        
        # sacrebleu expects references as a list of lists
        refs = [[ref] for ref in references]
        chrf = sacrebleu.corpus_chrf(predictions, refs)
        return chrf.score  
    
    def compute_comet(self, predictions: List[str], references: List[str], sources: List[str] = None) -> Dict[str, float]:
        """Compute COMET-XL score."""
        if not COMET_AVAILABLE:
            raise ImportError("COMET is required for COMET computation")
        
        if self.comet_model is None:
            raise ValueError("COMET model not initialized")
        
        # Prepare data for COMET
        data = []
        for i, (pred, ref) in enumerate(zip(predictions, references)):
            if sources is not None and i < len(sources):
                data.append({
                    "src": sources[i],
                    "mt": pred,
                    "ref": ref
                })
            else:
                # If no source provided, use reference as source (for reference-free evaluation)
                data.append({
                    "src": ref,  # Using reference as source for reference-free evaluation
                    "mt": pred,
                    "ref": ref
                })
        
        # Compute COMET scores
        try:
            scores, _ = self.comet_model.predict(data, batch_size=8, gpus=1 if torch.cuda.is_available() else 0)
            return {
                'comet': float(scores.mean())
            }
        except Exception as e:
            print(f"Warning: COMET computation failed: {e}")
            return {
                'comet': 0.0
            }
    
    def compute_length_metrics(self, predictions: List[str], references: List[str]) -> Dict[str, float]:
        """Compute length-related metrics for predictions and references."""
        if not predictions or not references:
            return {}
        
        # Character-level lengths
        pred_char_lengths = [len(pred) for pred in predictions]
        ref_char_lengths = [len(ref) for ref in references]
        
        # Word-level lengths (split by whitespace)
        pred_word_lengths = [len(pred.split()) for pred in predictions]
        ref_word_lengths = [len(ref.split()) for ref in references]
        
        # Token-level lengths (approximate using character count / 4)
        pred_token_lengths = [len(pred) // 4 for pred in predictions]
        ref_token_lengths = [len(ref) // 4 for ref in references]
        
        # Compute statistics
        results = {}
        
        # Prediction length statistics
        results["pred_avg_char_length"] = sum(pred_char_lengths) / len(pred_char_lengths)
        results["pred_avg_word_length"] = sum(pred_word_lengths) / len(pred_word_lengths)
        results["pred_avg_token_length"] = sum(pred_token_lengths) / len(pred_token_lengths)
        
        # Reference length statistics
        results["ref_avg_char_length"] = sum(ref_char_lengths) / len(ref_char_lengths)
        results["ref_avg_word_length"] = sum(ref_word_lengths) / len(ref_word_lengths)
        results["ref_avg_token_length"] = sum(ref_token_lengths) / len(ref_token_lengths)
        
        # Length ratios (prediction / reference)
        char_ratios = [pred / ref if ref > 0 else 0 for pred, ref in zip(pred_char_lengths, ref_char_lengths)]
        word_ratios = [pred / ref if ref > 0 else 0 for pred, ref in zip(pred_word_lengths, ref_word_lengths)]
        token_ratios = [pred / ref if ref > 0 else 0 for pred, ref in zip(pred_token_lengths, ref_token_lengths)]
        
        results["avg_char_ratio"] = sum(char_ratios) / len(char_ratios) if char_ratios else 0
        results["avg_word_ratio"] = sum(word_ratios) / len(word_ratios) if word_ratios else 0
        results["avg_token_ratio"] = sum(token_ratios) / len(token_ratios) if token_ratios else 0
        
        # Length variance (how consistent are the lengths)
        results["pred_char_length_std"] = (sum([(x - results["pred_avg_char_length"])**2 for x in pred_char_lengths]) / len(pred_char_lengths))**0.5
        results["pred_word_length_std"] = (sum([(x - results["pred_avg_word_length"])**2 for x in pred_word_lengths]) / len(pred_word_lengths))**0.5
        
        # Length difference (prediction - reference)
        char_diffs = [pred - ref for pred, ref in zip(pred_char_lengths, ref_char_lengths)]
        word_diffs = [pred - ref for pred, ref in zip(pred_word_lengths, ref_word_lengths)]
        
        results["avg_char_diff"] = sum(char_diffs) / len(char_diffs)
        results["avg_word_diff"] = sum(word_diffs) / len(word_diffs)
        
        return results

    def compute_all(self, predictions: List[str], references: List[str], sources: List[str] = None) -> Dict[str, float]:
        """Compute all requested metrics."""
        results = {}
        
        if "bleu" in self.metrics:
            results["bleu"] = self.compute_bleu(predictions, references)
        
        if "chrf" in self.metrics:
            results["chrf"] = self.compute_chrf(predictions, references)
        
        if "comet" in self.metrics:
            try:
                comet_results = self.compute_comet(predictions, references, sources)
                results.update(comet_results)
            except Exception as e:
                print(f"Warning: COMET computation failed: {e}")
                # Skip COMET if it fails
        
        # Always compute length metrics
        length_results = self.compute_length_metrics(predictions, references)
        results.update(length_results)
        
        return results


def compute_mt_metrics(
    predictions: List[str], 
    references: List[str], 
    metrics: List[str] = None,
    language: str = "en"
) -> Dict[str, float]:
    """
    Compute machine translation evaluation metrics.
    
    Args:
        predictions: List of predicted translations
        references: List of reference translations
        metrics: List of metrics to compute
        language: Language for evaluation (not used for sacrebleu)
    
    Returns:
        Dictionary of metric scores
    """
    computer = MTMetricsComputer(metrics=metrics, language=language)
    return computer.compute_all(predictions, references)


def format_metrics(metrics: Dict[str, float]) -> str:
    """Format metrics for logging."""
    formatted = []
    for metric, score in metrics.items():
        if isinstance(score, float):
            formatted.append(f"{metric}: {score:.4f}")
        else:
            formatted.append(f"{metric}: {score}")
    return " | ".join(formatted)