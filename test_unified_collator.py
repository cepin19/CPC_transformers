#!/usr/bin/env python3
"""Test the unified collator directly."""

import torch
from transformers import AutoTokenizer
from src.training.trainer_unified import UnifiedDataCollator

def test_unified_collator():
    """Test the unified collator with MT prompt wrapping."""
    
    # Create tokenizer
    tokenizer = AutoTokenizer.from_pretrained("distilgpt2")
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    
    # Create collator
    collator = UnifiedDataCollator(
        tokenizer=tokenizer,
        mlm=False
    )
    
    # Test MT features (already processed with prompt wrapping)
    mt_features = [
        {
            "input_ids": [1, 2, 3, 4, 5, 6, 7, 8, 9, 10],
            "attention_mask": [1, 1, 1, 1, 1, 1, 1, 1, 1, 1],
            "labels": [-100, -100, -100, -100, -100, 11, 12, 13, 14, 15],
            "source_text": "Ahoj světe",
            "target_text": "Hello world"
        },
        {
            "input_ids": [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12],
            "attention_mask": [1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1],
            "labels": [-100, -100, -100, -100, -100, -100, 13, 14, 15, 16, 17, 18],
            "source_text": "Jak se máš?",
            "target_text": "How are you?"
        }
    ]
    
    print("Testing MT features (already processed with prompt wrapping)...")
    print(f"Input features: {mt_features}")
    
    # Process features
    batch = collator(mt_features)
    
    print(f"Output batch keys: {batch.keys()}")
    print(f"Input IDs shape: {batch['input_ids'].shape}")
    print(f"Labels shape: {batch['labels'].shape}")
    print(f"Attention mask shape: {batch['attention_mask'].shape}")
    
    # Decode to see the prompts
    print("\nDecoded prompts:")
    for i in range(len(mt_features)):
        input_text = tokenizer.decode(batch['input_ids'][i], skip_special_tokens=True)
        labels_text = tokenizer.decode(batch['labels'][i][batch['labels'][i] != -100], skip_special_tokens=True)
        print(f"Sample {i+1}:")
        print(f"  Input: {input_text}")
        print(f"  Labels: {labels_text}")
        print()
    
    # Test normal features (no MT)
    normal_collator = UnifiedDataCollator(
        tokenizer=tokenizer,
        mlm=False
    )
    
    normal_features = [
        {
            "input_ids": [1, 2, 3, 4, 5],
            "attention_mask": [1, 1, 1, 1, 1],
            "labels": [1, 2, 3, 4, 5]
        },
        {
            "input_ids": [1, 2, 3],
            "attention_mask": [1, 1, 1],
            "labels": [1, 2, 3]
        }
    ]
    
    print("Testing normal features (no prompt wrapping)...")
    normal_batch = normal_collator(normal_features)
    print(f"Normal batch input IDs shape: {normal_batch['input_ids'].shape}")
    print(f"Normal batch labels shape: {normal_batch['labels'].shape}")
    
    print("✅ Unified collator test completed successfully!")

if __name__ == "__main__":
    test_unified_collator()
