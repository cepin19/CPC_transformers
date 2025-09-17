#!/usr/bin/env python3
"""Test script for wandb naming based on config file."""

import sys
sys.path.insert(0, 'src')

from config.config import load_config

def test_wandb_naming():
    """Test that wandb run names are set based on config file names."""
    print("Testing wandb naming based on config file...")
    
    # Test with different config files
    test_configs = [
        "configs/default.yaml",
        "configs/example_wandb.yaml", 
        "configs/example_multi_token.yaml",
        "configs/example_mt_eval.yaml"
    ]
    
    for config_path in test_configs:
        try:
            print(f"\nTesting config: {config_path}")
            config = load_config(config_path)
            
            if config.wandb.enabled:
                print(f"  Wandb enabled: {config.wandb.enabled}")
                print(f"  Project name: {config.wandb.project_name}")
                print(f"  Run name: {config.wandb.run_name}")
                
                # Check if run name contains the config file name
                config_name = config_path.split('/')[-1].replace('.yaml', '')
                if config_name in config.wandb.run_name:
                    print(f"  ✅ Run name contains config name: {config_name}")
                else:
                    print(f"  ❌ Run name does not contain config name: {config_name}")
            else:
                print(f"  Wandb disabled")
                
        except Exception as e:
            print(f"  ❌ Error loading config: {e}")
    
    print("\nTesting with command line args...")
    
    # Test with command line args
    import argparse
    args = argparse.Namespace()
    args.config = "configs/example_wandb.yaml"
    args.wandb_enabled = True
    args.wandb_project = "test-project"
    
    try:
        config = load_config(args=args)
        if config.wandb.enabled:
            print(f"  Wandb enabled: {config.wandb.enabled}")
            print(f"  Project name: {config.wandb.project_name}")
            print(f"  Run name: {config.wandb.run_name}")
            
            config_name = args.config.split('/')[-1].replace('.yaml', '')
            if config_name in config.wandb.run_name:
                print(f"  ✅ Run name contains config name: {config_name}")
            else:
                print(f"  ❌ Run name does not contain config name: {config_name}")
    except Exception as e:
        print(f"  ❌ Error with args: {e}")

if __name__ == "__main__":
    test_wandb_naming()

