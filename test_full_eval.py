#!/usr/bin/env python3
"""Test the full evaluation setup to see why eval results are not showing."""

import torch
from transformers import AutoTokenizer, AutoModelForCausalLM, TrainingArguments
from src.models.cpc_wrapper import CPCWrapper
from src.training.trainer_unified import create_trainer
from src.config.config import load_config

def test_full_eval():
    """Test the full evaluation setup."""
    
    # Load config
    config = load_config("configs/test_unified_collator.yaml")
    print(f"Config loaded: MT eval enabled = {config.mt_eval.enabled}")
    print(f"Eval steps: {config.training.eval_steps}")
    
    # Create trainer
    print("Creating trainer...")
    trainer = create_trainer(config)
    
    # Check if MT evaluation is set up
    print(f"Trainer has evaluate_mt method: {hasattr(trainer, 'evaluate_mt')}")
    print(f"Trainer has _mt_config: {hasattr(trainer, '_mt_config')}")
    print(f"Trainer has _mt_metrics_computer: {hasattr(trainer, '_mt_metrics_computer')}")
    
    # Test evaluation directly
    print("Testing evaluation...")
    try:
        eval_results = trainer.evaluate()
        print(f"Evaluation results: {eval_results}")
        
        # Check if MT metrics are in results
        mt_metrics = [k for k in eval_results.keys() if k.startswith('eval_') and any(mt in k.lower() for mt in ['bleu', 'chrf', 'comet'])]
        print(f"MT metrics found: {mt_metrics}")
        
    except Exception as e:
        print(f"Error in evaluation: {e}")
        import traceback
        traceback.print_exc()
    
    print("Test complete!")

if __name__ == "__main__":
    test_full_eval()
