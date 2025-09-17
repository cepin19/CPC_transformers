#!/usr/bin/env python3
"""Test that the CPC model can be saved without shared weights error."""

import torch
import os
import tempfile
from transformers import AutoTokenizer, AutoModelForCausalLM
from src.models.cpc_wrapper import CPCWrapper

def test_save_fix():
    """Test that CPC wrapper can be saved without shared weights error."""
    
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
    
    # Test saving to a temporary directory
    with tempfile.TemporaryDirectory() as temp_dir:
        print(f"Testing save to: {temp_dir}")
        
        try:
            # This should work without the shared weights error
            cpc_model.save_pretrained(temp_dir)
            print("✅ Model saved successfully!")
            
            # Check that files were created
            files = os.listdir(temp_dir)
            print(f"Created files: {files}")
            
            # Check that pytorch_model.bin exists
            if "pytorch_model.bin" in files:
                print("✅ pytorch_model.bin created")
            else:
                print("❌ pytorch_model.bin not found")
                return False
                
            # Check that config.json exists
            if "config.json" in files:
                print("✅ config.json created")
            else:
                print("❌ config.json not found")
                return False
                
        except Exception as e:
            print(f"❌ Error saving model: {e}")
            return False
    
    print("✅ All save tests passed!")
    return True

if __name__ == "__main__":
    test_save_fix()
