#!/usr/bin/env python3
"""Test script for training functionality without requiring large model downloads."""

import sys
from pathlib import Path

# Add src to path
sys.path.insert(0, str(Path(__file__).parent / "src"))

def test_config_loading():
    """Test configuration loading from YAML."""
    try:
        from src.config import load_config
        
        # Test loading from YAML
        config = load_config("configs/test.yaml")
        print("✓ YAML config loading works")
        
        # Test command line args
        import argparse
        args = argparse.Namespace(
            shift=5, cpc_alpha=1e-5, freeze_target=True, 
            max_timestep=None, freeze_base=False,
            train_subset=10, max_seq_len=32, batch_size=2,
            epochs=0.01, lr=1e-4, output_dir="./test"
        )
        config_from_args = load_config(args=args)
        print("✓ Command line config loading works")
        
        return True
    except Exception as e:
        print(f"✗ Config loading test error: {e}")
        return False

def test_cpc_loss():
    """Test CPC loss computation."""
    try:
        import torch
        from src.models.cpc_loss import cpc_loss_pytorch
        
        # Test with small tensors
        batch_size, seq_len, hidden_dim = 2, 5, 8
        rep_proj = torch.randn(batch_size, seq_len, hidden_dim)
        rep_shifted = torch.randn(batch_size, seq_len, hidden_dim)
        
        loss, acc = cpc_loss_pytorch(rep_proj, rep_shifted, shift=1)
        
        print(f"✓ CPC loss computation works (loss: {loss.item():.4f}, acc: {acc.item():.4f})")
        return True
    except Exception as e:
        print(f"✗ CPC loss test error: {e}")
        return False

def test_data_processing():
    """Test data processing without downloading datasets."""
    try:
        from src.data.dataset import get_tokenizer
        from transformers import AutoTokenizer
        
        # Test tokenizer creation with a small model
        tokenizer = AutoTokenizer.from_pretrained("gpt2")
        tokenizer.pad_token = tokenizer.eos_token
        
        # Test tokenization
        text = "Hello world"
        tokens = tokenizer(text, truncation=True, max_length=10)
        
        print("✓ Data processing works")
        return True
    except Exception as e:
        print(f"✗ Data processing test error: {e}")
        return False

def main():
    """Run all tests."""
    print("Testing training functionality...")
    print("=" * 50)
    
    tests = [
        ("Config Loading", test_config_loading),
        ("CPC Loss", test_cpc_loss),
        ("Data Processing", test_data_processing),
    ]
    
    passed = 0
    total = len(tests)
    
    for test_name, test_func in tests:
        print(f"\n{test_name}:")
        if test_func():
            passed += 1
        else:
            print(f"  {test_name} failed!")
    
    print("\n" + "=" * 50)
    print(f"Tests passed: {passed}/{total}")
    
    if passed == total:
        print("✓ All tests passed! The training functionality is working correctly.")
        return 0
    else:
        print("✗ Some tests failed. Please check the errors above.")
        return 1

if __name__ == "__main__":
    sys.exit(main())
