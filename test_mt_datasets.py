#!/usr/bin/env python3
"""Test script for MT dataset loading."""

import sys
sys.path.insert(0, 'src')

from src.data.mt_dataset import load_mt_dataset, prepare_mt_data, tokenize_mt_data, get_mt_tokenizer
from transformers import AutoTokenizer

def test_dataset_loading():
    """Test loading different MT datasets."""
    print("Testing MT dataset loading...")
    
    # Test datasets with available language pairs
    test_cases = [
        ("opus_books", "de", "en"),  # Available: de-en
        ("opus_books", "en", "fr"),  # Available: en-fr
        ("iwslt2017", "en", "de"),   # Will use dummy data
        ("wmt14", "de", "en")        # Available: de-en
    ]
    
    for dataset_name, source_lang, target_lang in test_cases:
        print(f"\n{'='*50}")
        print(f"Testing: {dataset_name} ({source_lang} -> {target_lang})")
        print(f"{'='*50}")
        
        try:
            # Load dataset
            print("Loading dataset...")
            dataset = load_mt_dataset(
                dataset_name=dataset_name,
                source_lang=source_lang,
                target_lang=target_lang,
                subset=10,  # Small subset for testing
                split="train"
            )
            print(f"✅ Dataset loaded: {len(dataset)} samples")
            print(f"  Columns: {dataset.column_names}")
            
            # Show sample
            if len(dataset) > 0:
                sample = dataset[0]
                print(f"  Sample: {sample}")
            
            # Prepare data
            print("\nPreparing data...")
            prepared_dataset = prepare_mt_data(
                dataset=dataset,
                source_lang=source_lang,
                target_lang=target_lang
            )
            print(f"✅ Data prepared: {len(prepared_dataset)} samples")
            print(f"  Columns: {prepared_dataset.column_names}")
            
            # Show prepared sample
            if len(prepared_dataset) > 0:
                sample = prepared_dataset[0]
                print(f"  Prepared sample: {sample}")
            
            # Test tokenization
            print("\nTesting tokenization...")
            try:
                # Get tokenizer
                tokenizer = get_mt_tokenizer(
                    model_name="gpt2",  # Use a public model for testing
                    source_lang=source_lang,
                    target_lang=target_lang
                )
                print(f"✅ Tokenizer loaded")
                
                # Tokenize a small batch
                batch = prepared_dataset.select(range(min(2, len(prepared_dataset))))
                # Convert to dict format for tokenization
                batch_dict = {
                    "source": [batch[i]["source"] for i in range(len(batch))],
                    "target": [batch[i]["target"] for i in range(len(batch))],
                    "source_lang": [batch[i]["source_lang"] for i in range(len(batch))],
                    "target_lang": [batch[i]["target_lang"] for i in range(len(batch))]
                }
                tokenized = tokenize_mt_data(
                    examples=batch_dict,
                    tokenizer=tokenizer,
                    max_length=64
                )
                print(f"✅ Tokenization successful")
                print(f"  Tokenized keys: {tokenized.keys()}")
                print(f"  Input IDs length: {len(tokenized['input_ids'])}")
                print(f"  Labels length: {len(tokenized['labels'])}")
                print(f"  Sample input: {tokenized['input_ids'][0][:10]}...")
                print(f"  Sample label: {tokenized['labels'][0][:10]}...")
                
            except Exception as e:
                print(f"❌ Tokenization failed: {e}")
                
        except Exception as e:
            print(f"❌ Error loading {dataset_name}: {e}")
            import traceback
            traceback.print_exc()

if __name__ == "__main__":
    test_dataset_loading()
