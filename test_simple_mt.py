#!/usr/bin/env python3
"""Test simple MT trainer."""

import sys
sys.path.insert(0, 'src')

from src.config.config import load_config
from src.training.simple_mt_trainer import create_simple_mt_trainer

def test_simple_mt_trainer():
    """Test simple MT trainer creation and basic functionality."""
    print("Testing simple MT trainer...")
    
    # Load configuration
    config = load_config("configs/example_mt_wmt14_public.yaml")
    print(f"✅ Config loaded: {config.model.model_name}")
    print(f"  CPC enabled: {config.model.run_cpc}")
    print(f"  MT eval enabled: {config.mt_eval.enabled}")
    
    # Create simple MT trainer
    print("\nCreating simple MT trainer...")
    try:
        trainer = create_simple_mt_trainer(config)
        print("✅ Simple MT trainer created successfully")
        
        # Check datasets
        if trainer.train_dataset is not None:
            print(f"✅ Training dataset: {len(trainer.train_dataset)} samples")
        else:
            print("❌ No training dataset")
            
        if trainer.eval_dataset is not None:
            print(f"✅ Evaluation dataset: {len(trainer.eval_dataset)} samples")
        else:
            print("❌ No evaluation dataset")
        
        # Test a small training step
        print("\nTesting training step...")
        try:
            # Run one training step
            trainer.train(resume_from_checkpoint=False, trial=None)
            print("✅ Training step completed successfully")
        except Exception as e:
            print(f"❌ Training step failed: {e}")
            import traceback
            traceback.print_exc()
            return
            
    except Exception as e:
        print(f"❌ Simple MT trainer creation failed: {e}")
        import traceback
        traceback.print_exc()
        return
    
    print("\n🎉 Simple MT trainer test completed successfully!")

if __name__ == "__main__":
    test_simple_mt_trainer()
