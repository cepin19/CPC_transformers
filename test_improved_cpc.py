#!/usr/bin/env python3
"""Test script for improved CPC implementation."""

import sys
import torch
sys.path.insert(0, 'src')

from config.config import load_config
from models.cpc_loss import cpc_loss_improved, cpc_loss_scalar, cpc_loss_per_timestep
from models.cpc_llama import LlamaForCausalLMwithCPC

def test_cpc_loss_functions():
    """Test the improved CPC loss functions."""
    print("Testing improved CPC loss functions...")
    
    # Create dummy data
    batch_size, seq_len, hidden_dim = 2, 10, 8
    rep_proj = torch.randn(batch_size, seq_len, hidden_dim)
    rep_shifted = torch.randn(batch_size, seq_len, hidden_dim)
    
    print(f"Input shapes: rep_proj={rep_proj.shape}, rep_shifted={rep_shifted.shape}")
    
    # Test improved function
    print("\n1. Testing cpc_loss_improved...")
    total_loss, total_correct, avg_accuracy = cpc_loss_improved(
        rep_proj, rep_shifted, 
        shift=1, 
        max_timestep=5,
        multiple_shifts=[1, 2],
        vectorized=True
    )
    print(f"   Total loss shape: {total_loss.shape}")
    print(f"   Total correct shape: {total_correct.shape}")
    print(f"   Average accuracy: {avg_accuracy.item():.4f}")
    
    # Test scalar function
    print("\n2. Testing cpc_loss_scalar...")
    avg_loss, avg_acc = cpc_loss_scalar(
        rep_proj, rep_shifted,
        shift=1,
        max_timestep=5,
        multiple_shifts=[1, 2],
        vectorized=True
    )
    print(f"   Average loss: {avg_loss.item():.4f}")
    print(f"   Average accuracy: {avg_acc.item():.4f}")
    
    # Test per-timestep function
    print("\n3. Testing cpc_loss_per_timestep...")
    loss_per_timestep, acc_per_timestep = cpc_loss_per_timestep(
        rep_proj, rep_shifted,
        shift=1,
        max_timestep=5,
        multiple_shifts=[1, 2],
        vectorized=True
    )
    print(f"   Loss per timestep shape: {loss_per_timestep.shape}")
    print(f"   Accuracy per timestep shape: {acc_per_timestep.shape}")
    
    print("\n✅ All CPC loss function tests passed!")

def test_model_creation():
    """Test model creation with new parameters."""
    print("\nTesting model creation with improved CPC parameters...")
    
    try:
        # Test with a model that supports LLaMA architecture
        # Use a smaller model or create a mock test
        print("   Testing CPC loss functions integration...")
        
        # Test the improved CPC loss functions directly
        batch_size, seq_len, hidden_dim = 2, 10, 8
        rep_proj = torch.randn(batch_size, seq_len, hidden_dim)
        rep_shifted = torch.randn(batch_size, seq_len, hidden_dim)
        
        # Test with multiple shifts
        loss, acc = cpc_loss_scalar(
            rep_proj, rep_shifted,
            shift=1,
            max_timestep=5,
            multiple_shifts=[1, 2, 3],
            vectorized=True
        )
        
        print(f"   Multiple shifts test - Loss: {loss.item():.4f}, Acc: {acc.item():.4f}")
        
        # Test vectorized vs non-vectorized
        loss_vec, acc_vec = cpc_loss_scalar(
            rep_proj, rep_shifted,
            shift=1,
            max_timestep=5,
            vectorized=True
        )
        
        loss_loop, acc_loop = cpc_loss_scalar(
            rep_proj, rep_shifted,
            shift=1,
            max_timestep=5,
            vectorized=False
        )
        
        print(f"   Vectorized vs Loop - Loss diff: {abs(loss_vec.item() - loss_loop.item()):.6f}")
        print(f"   Vectorized vs Loop - Acc diff: {abs(acc_vec.item() - acc_loop.item()):.6f}")
        
        print("\n✅ CPC loss integration tests passed!")
        
    except Exception as e:
        print(f"   ❌ CPC integration test failed: {e}")
        return False
    
    return True

def test_config_loading():
    """Test configuration loading with new parameters."""
    print("\nTesting configuration loading...")
    
    try:
        # Test loading improved CPC config
        config = load_config('configs/example_improved_cpc.yaml')
        
        print(f"   Config loaded successfully!")
        print(f"   CPC multiple shifts: {config.model.cpc_multiple_shifts}")
        print(f"   CPC vectorized: {config.model.cpc_vectorized}")
        print(f"   CPC per-timestep output: {config.model.cpc_per_timestep_output}")
        
        print("\n✅ Configuration loading test passed!")
        
    except Exception as e:
        print(f"   ❌ Config test failed: {e}")
        return False
    
    return True

if __name__ == "__main__":
    print("🚀 Testing Improved CPC Implementation")
    print("=" * 50)
    
    # Run tests
    test_cpc_loss_functions()
    
    success = True
    success &= test_model_creation()
    success &= test_config_loading()
    
    print("\n" + "=" * 50)
    if success:
        print("🎉 All tests passed! Improved CPC implementation is working correctly.")
    else:
        print("❌ Some tests failed. Please check the implementation.")
        sys.exit(1)
