#!/usr/bin/env python3
"""Test MT data loading and tokenization only."""

import sys
sys.path.insert(0, 'src')

from src.data.mt_dataset import load_mt_dataset, prepare_mt_data, tokenize_mt_data, get_mt_tokenizer

def test_mt_data_loading():
    """Test MT data loading and tokenization."""
    print("Testing MT data loading and tokenization...")
    
    # Test OPUS Books dataset
    print("\n1. Testing OPUS Books dataset...")
    try:
        dataset = load_mt_dataset("opus_books", "de", "en", subset=10, split="train")
        print(f"✅ OPUS Books loaded: {len(dataset)} samples")
        
        prepared = prepare_mt_data(dataset, "de", "en")
        print(f"✅ Data prepared: {len(prepared)} samples")
        
        if len(prepared) > 0:
            sample = prepared[0]
            print(f"  Sample: {sample}")
        
        # Test tokenization
        tokenizer = get_mt_tokenizer("distilgpt2", "de", "en")
        print("✅ Tokenizer loaded")
        
        # Tokenize a small batch
        batch = prepared.select(range(min(2, len(prepared))))
        batch_dict = {
            "source": [batch[i]["source"] for i in range(len(batch))],
            "target": [batch[i]["target"] for i in range(len(batch))],
            "source_lang": [batch[i]["source_lang"] for i in range(len(batch))],
            "target_lang": [batch[i]["target_lang"] for i in range(len(batch))]
        }
        
        tokenized = tokenize_mt_data(batch_dict, tokenizer, max_length=32)
        print("✅ Tokenization successful")
        print(f"  Input IDs: {len(tokenized['input_ids'])} sequences")
        print(f"  Labels: {len(tokenized['labels'])} sequences")
        
    except Exception as e:
        print(f"❌ OPUS Books test failed: {e}")
        import traceback
        traceback.print_exc()
    
    print("\n🎉 MT data loading test completed!")

if __name__ == "__main__":
    test_mt_data_loading()
