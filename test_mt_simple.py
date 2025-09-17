#!/usr/bin/env python3
"""Simple test for MT training without full model loading."""

import sys
sys.path.insert(0, 'src')

from src.config.config import load_config
from src.data.mt_dataset import load_mt_dataset, prepare_mt_data, tokenize_mt_data, get_mt_tokenizer
from transformers import AutoTokenizer, AutoModelForCausalLM
import torch

def test_mt_simple():
    """Test MT data loading and basic functionality without full training."""
    print("Testing MT functionality with minimal resources...")
    
    # Load configuration
    config = load_config("configs/example_mt_test.yaml")
    print(f"✅ Config loaded: {config.model.model_name}")
    
    # Test dataset loading
    print("\n1. Testing dataset loading...")
    try:
        dataset = load_mt_dataset(
            dataset_name="opus_books",
            source_lang="de",
            target_lang="en",
            subset=5,  # Very small subset
            split="train"
        )
        print(f"✅ Dataset loaded: {len(dataset)} samples")
        
        # Prepare data
        prepared_dataset = prepare_mt_data(
            dataset=dataset,
            source_lang="de",
            target_lang="en"
        )
        print(f"✅ Data prepared: {len(prepared_dataset)} samples")
        
        # Show sample
        if len(prepared_dataset) > 0:
            sample = prepared_dataset[0]
            print(f"  Sample: {sample}")
            
    except Exception as e:
        print(f"❌ Dataset loading failed: {e}")
        return
    
    # Test tokenization
    print("\n2. Testing tokenization...")
    try:
        tokenizer = get_mt_tokenizer(
            model_name="distilgpt2",
            source_lang="de",
            target_lang="en"
        )
        print(f"✅ Tokenizer loaded")
        
        # Tokenize a small batch
        batch = prepared_dataset.select(range(min(2, len(prepared_dataset))))
        batch_dict = {
            "source": [batch[i]["source"] for i in range(len(batch))],
            "target": [batch[i]["target"] for i in range(len(batch))],
            "source_lang": [batch[i]["source_lang"] for i in range(len(batch))],
            "target_lang": [batch[i]["target_lang"] for i in range(len(batch))]
        }
        
        tokenized = tokenize_mt_data(
            examples=batch_dict,
            tokenizer=tokenizer,
            max_length=32
        )
        print(f"✅ Tokenization successful")
        print(f"  Input IDs: {len(tokenized['input_ids'])} sequences")
        print(f"  Labels: {len(tokenized['labels'])} sequences")
        
    except Exception as e:
        print(f"❌ Tokenization failed: {e}")
        return
    
    # Test model loading (without CPC)
    print("\n3. Testing model loading...")
    try:
        model = AutoModelForCausalLM.from_pretrained("distilgpt2")
        print(f"✅ Model loaded: {model.config.model_type}")
        print(f"  Parameters: {sum(p.numel() for p in model.parameters()):,}")
        print(f"  Model size: ~{sum(p.numel() for p in model.parameters()) / 1e6:.1f}M parameters")
        
    except Exception as e:
        print(f"❌ Model loading failed: {e}")
        return
    
    # Test CPC loss computation
    print("\n4. Testing CPC loss computation...")
    try:
        from src.models.cpc_loss import cpc_loss_improved
        
        # Create dummy representations
        batch_size, seq_len, hidden_dim = 2, 8, 64
        rep_proj = torch.randn(batch_size, seq_len, hidden_dim)
        rep_shifted = torch.randn(batch_size, seq_len, hidden_dim)
        
        loss, correct, accuracy = cpc_loss_improved(
            rep_proj=rep_proj,
            rep_shifted=rep_shifted,
            shift=1,
            max_timestep=4,
            vectorized=True
        )
        
        print(f"✅ CPC loss computation successful")
        print(f"  Loss: {loss.item():.4f}")
        print(f"  Accuracy: {accuracy.item():.4f}")
        
    except Exception as e:
        print(f"❌ CPC loss computation failed: {e}")
        return
    
    print(f"\n🎉 All tests passed! MT functionality is working correctly.")
    print(f"   - Dataset loading: ✅")
    print(f"   - Data preparation: ✅") 
    print(f"   - Tokenization: ✅")
    print(f"   - Model loading: ✅")
    print(f"   - CPC loss: ✅")

if __name__ == "__main__":
    test_mt_simple()
