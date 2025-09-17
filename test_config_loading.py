#!/usr/bin/env python3
"""Test configuration loading."""

import sys
sys.path.insert(0, 'src')

from src.config.config import load_config

def test_config_loading():
    """Test that configuration loads correctly."""
    print("Testing configuration loading...")
    
    # Test WMT14 config
    print("\n1. Testing WMT14 config...")
    try:
        config = load_config("configs/example_mt_wmt14_public.yaml")
        print(f"✅ Config loaded successfully")
        print(f"  Model: {config.model.model_name}")
        print(f"  Learning rate: {config.training.learning_rate} (type: {type(config.training.learning_rate)})")
        print(f"  Epochs: {config.training.epochs} (type: {type(config.training.epochs)})")
        print(f"  Batch size: {config.data.batch_size} (type: {type(config.data.batch_size)})")
        print(f"  MT dataset: {config.data.mt_dataset}")
        print(f"  Source lang: {config.data.source_lang}")
        print(f"  Target lang: {config.data.target_lang}")
        print(f"  Wandb enabled: {config.wandb.enabled}")
        print(f"  Wandb run name: {config.wandb.run_name}")
        print(f"  MT eval enabled: {config.mt_eval.enabled}")
        print(f"  MT eval metrics: {config.mt_eval.metrics}")
        
    except Exception as e:
        print(f"❌ Config loading failed: {e}")
        import traceback
        traceback.print_exc()
        return
    
    print("\n🎉 Configuration loading test passed!")

if __name__ == "__main__":
    test_config_loading()
