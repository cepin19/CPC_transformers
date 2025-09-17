#!/usr/bin/env python3
"""Test script for MT training with real datasets."""

import sys
sys.path.insert(0, 'src')

from config.config import load_config
from training import create_mt_trainer
import logging

def test_mt_training():
    """Test MT training with different configurations."""
    print("Testing MT training with real datasets...")
    
    # Test configurations
    test_configs = [
        "configs/example_mt_opus_books.yaml",
        "configs/example_mt_en_fr.yaml",
        "configs/example_mt_iwslt17.yaml"
    ]
    
    for config_path in test_configs:
        try:
            print(f"\n{'='*60}")
            print(f"Testing config: {config_path}")
            print(f"{'='*60}")
            
            # Load configuration
            config = load_config(config_path)
            print(f"Config loaded successfully")
            print(f"  Model: {config.model.model_name}")
            print(f"  Dataset: {config.data.mt_dataset}")
            print(f"  Languages: {config.data.source_lang} -> {config.data.target_lang}")
            print(f"  Train subset: {config.data.train_subset}")
            print(f"  Wandb enabled: {config.wandb.enabled}")
            print(f"  Wandb run name: {config.wandb.run_name}")
            
            # Create trainer
            print("\nCreating MT trainer...")
            trainer = create_mt_trainer(config)
            print("✅ MT trainer created successfully")
            
            # Check datasets
            if trainer.train_dataset is not None:
                print(f"✅ Training dataset loaded: {len(trainer.train_dataset)} samples")
                print(f"  Sample keys: {trainer.train_dataset[0].keys()}")
            else:
                print("❌ No training dataset loaded")
            
            if trainer.eval_dataset is not None:
                print(f"✅ Evaluation dataset loaded: {len(trainer.eval_dataset)} samples")
            else:
                print("❌ No evaluation dataset loaded")
            
            # Test a small training step
            print("\nTesting training step...")
            try:
                # Run one training step
                trainer.train(resume_from_checkpoint=False, trial=None)
                print("✅ Training step completed successfully")
            except Exception as e:
                print(f"❌ Training step failed: {e}")
                # Continue with other configs
                continue
                
        except Exception as e:
            print(f"❌ Error with config {config_path}: {e}")
            import traceback
            traceback.print_exc()
    
    print(f"\n{'='*60}")
    print("MT training test completed!")

if __name__ == "__main__":
    # Setup logging
    logging.basicConfig(level=logging.INFO)
    test_mt_training()
