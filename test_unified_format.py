#!/usr/bin/env python3
"""Test that MT and normal datasets have the same format."""

from transformers import AutoTokenizer
from src.data.dataset import create_datasets
from src.data.mt_dataset import create_mt_datasets
from src.config.config import Config

def test_unified_format():
    """Test that MT and normal datasets have the same format."""
    
    # Create tokenizer
    tokenizer = AutoTokenizer.from_pretrained("distilgpt2")
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    
    # Create config
    config = Config()
    config.data.train_subset = 5
    config.data.eval_subset = 3
    config.data.max_seq_len = 32
    config.mt_eval.enabled = True
    config.mt_eval.eval_dataset = "wmt14"
    config.mt_eval.eval_subset = 3
    config.data.source_lang = "cs"
    config.data.target_lang = "en"
    config.data.mt_dataset = "wmt14"
    
    print("Testing unified dataset format...")
    
    # Create MT datasets
    print("\n=== MT DATASETS ===")
    mt_train, mt_eval = create_mt_datasets(config.data, config.mt_eval, tokenizer)
    
    print(f"MT Train features: {mt_train.features}")
    print(f"MT Train sample: {mt_train[0]}")
    print(f"MT Eval features: {mt_eval.features}")
    print(f"MT Eval sample: {mt_eval[0]}")
    
    # Create normal datasets
    print("\n=== NORMAL DATASETS ===")
    normal_train, normal_eval, _ = create_datasets(config.data, tokenizer)
    
    print(f"Normal Train features: {normal_train.features}")
    print(f"Normal Train sample: {normal_train[0]}")
    print(f"Normal Eval features: {normal_eval.features}")
    print(f"Normal Eval sample: {normal_eval[0]}")
    
    # Check that both have the same core features
    mt_core_features = set(mt_train.features.keys()) - {'source_text', 'target_text', 'source', 'target'}
    normal_core_features = set(normal_train.features.keys())
    
    print(f"\n=== COMPARISON ===")
    print(f"MT core features: {mt_core_features}")
    print(f"Normal core features: {normal_core_features}")
    print(f"Same core features: {mt_core_features == normal_core_features}")
    
    # Check that both have input_ids and attention_mask
    has_input_ids = 'input_ids' in mt_train.features and 'input_ids' in normal_train.features
    has_attention_mask = 'attention_mask' in mt_train.features and 'attention_mask' in normal_train.features
    no_labels = 'labels' not in mt_train.features and 'labels' not in normal_train.features
    
    print(f"Both have input_ids: {has_input_ids}")
    print(f"Both have attention_mask: {has_attention_mask}")
    print(f"Neither has labels: {no_labels}")
    
    if has_input_ids and has_attention_mask and no_labels:
        print("\n✅ SUCCESS: MT and normal datasets have the same format!")
    else:
        print("\n❌ FAILURE: Datasets have different formats!")
    
    # Decode a sample to see the prompt
    print(f"\n=== SAMPLE DECODING ===")
    mt_sample = mt_train[0]
    mt_text = tokenizer.decode(mt_sample['input_ids'], skip_special_tokens=True)
    print(f"MT sample text: {mt_text}")
    
    normal_sample = normal_train[0]
    normal_text = tokenizer.decode(normal_sample['input_ids'], skip_special_tokens=True)
    print(f"Normal sample text: {normal_text}")

if __name__ == "__main__":
    test_unified_format()
