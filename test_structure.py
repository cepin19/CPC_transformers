#!/usr/bin/env python3
"""Test script to verify the new modular structure works correctly."""

import sys
from pathlib import Path

# Add src to path
sys.path.insert(0, str(Path(__file__).parent / "src"))

def test_imports():
    """Test that all modules can be imported correctly."""
    try:
        from src.config import Config, load_config, create_argument_parser
        print("✓ Config module imports successfully")
        
        from src.models import LlamaForCausalLMwithCPC, cpc_loss_pytorch
        print("✓ Models module imports successfully")
        
        from src.data import create_datasets, tokenize_function, get_tokenizer
        print("✓ Data module imports successfully")
        
        from src.training import create_trainer, create_model, create_training_arguments
        print("✓ Training module imports successfully")
        
        return True
    except ImportError as e:
        print(f"✗ Import error: {e}")
        return False

def test_config_creation():
    """Test configuration creation and YAML handling."""
    try:
        from src.config import Config
        
        # Test default config
        config = Config()
        print("✓ Default config creation works")
        
        # Test config serialization
        config.to_yaml("test_config.yaml")
        print("✓ Config YAML serialization works")
        
        # Test config loading
        loaded_config = Config.from_yaml("test_config.yaml")
        print("✓ Config YAML loading works")
        
        # Clean up
        Path("test_config.yaml").unlink()
        
        return True
    except Exception as e:
        print(f"✗ Config test error: {e}")
        return False

def test_cpc_loss():
    """Test CPC loss function."""
    try:
        import torch
        from src.models.cpc_loss import cpc_loss_pytorch
        
        # Create dummy data
        batch_size, seq_len, hidden_dim = 2, 10, 64
        rep_proj = torch.randn(batch_size, seq_len, hidden_dim)
        rep_shifted = torch.randn(batch_size, seq_len, hidden_dim)
        
        # Test CPC loss
        loss, acc = cpc_loss_pytorch(rep_proj, rep_shifted, shift=1)
        
        print(f"✓ CPC loss computation works (loss: {loss.item():.4f}, acc: {acc.item():.4f})")
        return True
    except Exception as e:
        print(f"✗ CPC loss test error: {e}")
        return False

def main():
    """Run all tests."""
    print("Testing new modular structure...")
    print("=" * 50)
    
    tests = [
        ("Import Tests", test_imports),
        ("Config Tests", test_config_creation),
        ("CPC Loss Tests", test_cpc_loss),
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
        print("✓ All tests passed! The new structure is working correctly.")
        return 0
    else:
        print("✗ Some tests failed. Please check the errors above.")
        return 1

if __name__ == "__main__":
    sys.exit(main())

