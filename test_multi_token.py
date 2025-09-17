#!/usr/bin/env python3
"""Test script for multi-token generation."""

import sys
import torch
sys.path.insert(0, 'src')

from config.config import load_config
from models.cpc_llama import LlamaForCausalLMwithCPC

def test_multi_token_generation():
    """Test multi-token generation functionality."""
    print("Testing multi-token generation...")
    
    try:
        # Create model with multi-token generation
        model = LlamaForCausalLMwithCPC.from_pretrained(
            "microsoft/DialoGPT-small",
            cpc_alpha=0.1,
            shift=1,
            max_timestep=5,
            multi_token_generation=True,
            num_tokens_to_generate=3
        )
        
        print(f"   Model created successfully!")
        print(f"   Multi-token generation: {model.multi_token_generation}")
        print(f"   Number of tokens to generate: {model.num_tokens_to_generate}")
        print(f"   Number of multi-token heads: {len(model.multi_token_heads) if model.multi_token_heads else 0}")
        
        # Test forward pass
        input_ids = torch.randint(0, 1000, (2, 10))
        outputs = model(input_ids=input_ids)
        print(f"   Forward pass successful! Loss: {outputs.loss.item():.4f}")
        
        # Test multi-token generation
        print("\n   Testing multi-token generation...")
        generated_tokens = model.generate_multi_tokens(input_ids)
        print(f"   Generated tokens shape: {generated_tokens.shape}")
        print(f"   Expected shape: [seq_len, batch_size, num_tokens_to_generate]")
        print(f"   Actual shape: {list(generated_tokens.shape)}")
        
        # Verify shape
        expected_shape = (10, 2, 3)  # seq_len, batch_size, num_tokens_to_generate
        if generated_tokens.shape == expected_shape:
            print("   ✅ Shape is correct!")
        else:
            print(f"   ❌ Shape mismatch! Expected {expected_shape}, got {generated_tokens.shape}")
            return False
        
        # Show some generated tokens
        print(f"   Sample generated tokens for first sequence:")
        for pos in range(min(3, generated_tokens.shape[0])):
            tokens = generated_tokens[pos, 0, :].tolist()
            print(f"     Position {pos}: {tokens}")
        
        print("\n✅ Multi-token generation test passed!")
        return True
        
    except Exception as e:
        print(f"   ❌ Multi-token generation test failed: {e}")
        import traceback
        traceback.print_exc()
        return False

def test_config_loading():
    """Test configuration loading with multi-token parameters."""
    print("\nTesting configuration loading...")
    
    try:
        # Test loading multi-token config
        config = load_config('configs/example_multi_token.yaml')
        
        print(f"   Config loaded successfully!")
        print(f"   Multi-token generation: {config.model.multi_token_generation}")
        print(f"   Number of tokens to generate: {config.model.num_tokens_to_generate}")
        
        print("\n✅ Configuration loading test passed!")
        return True
        
    except Exception as e:
        print(f"   ❌ Config test failed: {e}")
        return False

def test_single_vs_multi_token():
    """Compare single token vs multi-token generation."""
    print("\nTesting single vs multi-token generation...")
    
    try:
        # Single token model
        model_single = LlamaForCausalLMwithCPC.from_pretrained(
            "microsoft/DialoGPT-small",
            multi_token_generation=False,
            num_tokens_to_generate=1
        )
        
        # Multi-token model
        model_multi = LlamaForCausalLMwithCPC.from_pretrained(
            "microsoft/DialoGPT-small",
            multi_token_generation=True,
            num_tokens_to_generate=3
        )
        
        input_ids = torch.randint(0, 1000, (1, 5))
        
        # Test single token generation
        outputs_single = model_single(input_ids)
        print(f"   Single token model loss: {outputs_single.loss.item():.4f}")
        
        # Test multi-token generation
        outputs_multi = model_multi(input_ids)
        print(f"   Multi-token model loss: {outputs_multi.loss.item():.4f}")
        
        # Test multi-token generation method
        generated_tokens = model_multi.generate_multi_tokens(input_ids)
        print(f"   Generated tokens shape: {generated_tokens.shape}")
        
        print("\n✅ Single vs multi-token comparison test passed!")
        return True
        
    except Exception as e:
        print(f"   ❌ Comparison test failed: {e}")
        return False

if __name__ == "__main__":
    print("🚀 Testing Multi-Token Generation")
    print("=" * 50)
    
    # Run tests
    success = True
    success &= test_multi_token_generation()
    success &= test_config_loading()
    success &= test_single_vs_multi_token()
    
    print("\n" + "=" * 50)
    if success:
        print("🎉 All tests passed! Multi-token generation is working correctly.")
    else:
        print("❌ Some tests failed. Please check the implementation.")
        sys.exit(1)



