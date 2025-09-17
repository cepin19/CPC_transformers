#!/usr/bin/env python3
"""Test that the custom trainer can save CPC models without shared weights error."""

import torch
import os
import tempfile
from transformers import AutoTokenizer, AutoModelForCausalLM, TrainingArguments
from src.models.cpc_wrapper import CPCWrapper
from src.training.trainer_unified import CPCCompatibleTrainer

def test_trainer_save():
    """Test that CPCCompatibleTrainer can save CPC models properly."""
    
    # Create tokenizer and base model
    tokenizer = AutoTokenizer.from_pretrained("distilgpt2")
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    
    base_model = AutoModelForCausalLM.from_pretrained("distilgpt2")
    
    # Create CPC wrapper
    cpc_model = CPCWrapper(
        base_model=base_model,
        cpc_shift=1,
        cpc_alpha=0.1,
        run_cpc=True
    )
    
    # Create dummy training arguments
    training_args = TrainingArguments(
        output_dir="./test_trainer_save",
        num_train_epochs=1,
        per_device_train_batch_size=1,
        per_device_eval_batch_size=1,
        save_steps=1,
        eval_steps=1,
        logging_steps=1,
        remove_unused_columns=False,
        report_to=None,  # Disable wandb for test
    )
    
    # Create dummy datasets
    dummy_data = [
        {"input_ids": [1, 2, 3, 4, 5], "attention_mask": [1, 1, 1, 1, 1]},
        {"input_ids": [6, 7, 8, 9, 10], "attention_mask": [1, 1, 1, 1, 1]},
    ]
    
    # Create trainer
    trainer = CPCCompatibleTrainer(
        model=cpc_model,
        args=training_args,
        train_dataset=dummy_data,
        eval_dataset=dummy_data,
    )
    
    # Test saving
    with tempfile.TemporaryDirectory() as temp_dir:
        print(f"Testing trainer save to: {temp_dir}")
        
        try:
            # This should use our custom _save method
            trainer._save(temp_dir)
            print("✅ Trainer saved successfully!")
            
            # Check that files were created
            files = os.listdir(temp_dir)
            print(f"Created files: {files}")
            
            # Check that pytorch_model.bin exists
            if "pytorch_model.bin" in files:
                print("✅ pytorch_model.bin created")
            else:
                print("❌ pytorch_model.bin not found")
                return False
                
        except Exception as e:
            print(f"❌ Error saving with trainer: {e}")
            return False
    
    print("✅ All trainer save tests passed!")
    return True

if __name__ == "__main__":
    test_trainer_save()
