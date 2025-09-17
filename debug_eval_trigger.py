#!/usr/bin/env python3
"""Debug why evaluation is not being triggered during training."""

import torch
from transformers import AutoTokenizer, AutoModelForCausalLM, TrainingArguments
from src.models.cpc_wrapper import CPCWrapper
from src.training.trainer_unified import CPCCompatibleTrainer, _evaluate_mt
from src.config.config import load_config
from src.evaluation.mt_metrics import MTMetricsComputer

def debug_eval_trigger():
    """Debug why evaluation is not being triggered."""
    
    # Load config
    config = load_config("configs/test_mt_eval_frequent.yaml")
    print(f"Config loaded: MT eval enabled = {config.mt_eval.enabled}")
    print(f"Eval steps: {config.training.eval_steps}")
    print(f"Logging steps: {config.training.logging_steps}")
    
    # Create model and tokenizer
    tokenizer = AutoTokenizer.from_pretrained("distilgpt2")
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    
    base_model = AutoModelForCausalLM.from_pretrained("distilgpt2")
    cpc_model = CPCWrapper(
        base_model=base_model,
        cpc_shift=1,
        cpc_alpha=0.1,
        run_cpc=True
    )
    
    # Create dummy datasets
    dummy_train = [
        {"input_ids": [1, 2, 3, 4, 5], "attention_mask": [1, 1, 1, 1, 1]},
        {"input_ids": [6, 7, 8, 9, 10], "attention_mask": [1, 1, 1, 1, 1]},
    ]
    
    dummy_eval = [
        {
            "input_ids": [8291, 17660, 422, 50115, 656, 551, 13, 50115, 25, 17611, 494, 1128, 549, 46965, 6557, 5907, 74, 2634, 965, 1092, 1237, 72, 1835, 321, 709, 84, 1976, 37302, 10277, 85, 8622, 8836],
            "attention_mask": [1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1],
            "source_text": "Strategie republikánské strany proti Obamovu znovuzvolení",
            "target_text": "A Republican strategy to counter the re-election of Obama"
        }
    ]
    
    # Create training arguments
    training_args = TrainingArguments(
        output_dir="./debug_eval_trigger",
        num_train_epochs=1,
        per_device_train_batch_size=1,
        per_device_eval_batch_size=1,
        save_steps=10000,
        eval_steps=2,  # Very frequent evaluation
        logging_steps=1,
        remove_unused_columns=False,
        report_to=None,
    )
    
    # Create trainer
    trainer = CPCCompatibleTrainer(
        model=cpc_model,
        args=training_args,
        train_dataset=dummy_train,
        eval_dataset=dummy_eval,
    )
    
    # Set up MT evaluation
    if config.mt_eval.enabled:
        print("Setting up MT evaluation...")
        
        # Initialize MT metrics computer
        mt_metrics_computer = MTMetricsComputer(
            metrics=config.mt_eval.metrics,
            language=config.mt_eval.target_lang
        )
        
        # Store MT config and metrics computer
        trainer._mt_config = config
        trainer._mt_metrics_computer = mt_metrics_computer
        
        # Override the evaluate method to include MT evaluation
        original_evaluate = trainer.evaluate

        def evaluate_with_mt(eval_dataset=None, ignore_keys=None, metric_key_prefix="eval"):
            print(f"🔍 EVALUATION TRIGGERED! Step: {trainer.state.global_step}")
            
            # Run standard evaluation
            eval_results = original_evaluate(eval_dataset, ignore_keys, metric_key_prefix)
            
            # Run MT evaluation
            print("Running MT evaluation...")
            mt_results = _evaluate_mt(trainer, config, mt_metrics_computer)

            # Add MT metrics to the results
            if isinstance(mt_results, dict) and 'metrics' in mt_results:
                mt_metrics = mt_results['metrics']
                print(f"MT metrics: {mt_metrics}")
                
                # Prefix MT metrics and add to results
                for key, value in mt_metrics.items():
                    eval_results[f"{metric_key_prefix}_{key}"] = value
            else:
                mt_metrics = mt_results
                print(f"MT metrics (direct): {mt_metrics}")
                
                # Prefix MT metrics and add to results
                for key, value in mt_metrics.items():
                    eval_results[f"{metric_key_prefix}_{key}"] = value

            print(f"Final eval results: {eval_results}")
            return eval_results

        trainer.evaluate = evaluate_with_mt
    
    # Test training for a few steps
    print("Starting training...")
    try:
        trainer.train()
    except KeyboardInterrupt:
        print("Training interrupted")
    
    print("Debug complete!")

if __name__ == "__main__":
    debug_eval_trigger()
