#!/usr/bin/env python3
"""Generate experiment configuration files."""

import os
from pathlib import Path
from src.config import Config, ModelConfig, DataConfig, TrainingConfig


def generate_alpha_experiments():
    """Generate configuration files for alpha value experiments."""
    base_config = Config()
    base_config.model.cpc_shift = 5
    base_config.training.epochs = 0.5
    base_config.training.output_dir = "./cpc_llama_out_alpha"
    
    alpha_values = [1e-3, 1e-4, 1e-5, 1e-6, 1e-7]
    
    for alpha in alpha_values:
        config = Config()
        config.model = ModelConfig(**base_config.model.__dict__)
        config.data = DataConfig(**base_config.data.__dict__)
        config.training = TrainingConfig(**base_config.training.__dict__)
        
        config.model.cpc_alpha = alpha
        config.training.output_dir = f"./cpc_llama_out_alpha_{alpha}"
        
        config_path = f"configs/alpha_{alpha}.yaml"
        config.to_yaml(config_path)
        print(f"Generated {config_path}")


def generate_freeze_experiments():
    """Generate configuration files for freezing experiments."""
    base_config = Config()
    base_config.model.cpc_shift = 5
    base_config.training.epochs = 0.5
    
    experiments = [
        ("no_freeze", False, False),
        ("freeze_base", True, False),
        ("freeze_target", False, True),
        ("freeze_both", True, True),
    ]
    
    for name, freeze_base, freeze_target in experiments:
        config = Config()
        config.model = ModelConfig(**base_config.model.__dict__)
        config.data = DataConfig(**base_config.data.__dict__)
        config.training = TrainingConfig(**base_config.training.__dict__)
        
        config.model.freeze_base = freeze_base
        config.model.freeze_target = freeze_target
        config.training.output_dir = f"./cpc_llama_out_{name}"
        
        config_path = f"configs/{name}.yaml"
        config.to_yaml(config_path)
        print(f"Generated {config_path}")


def main():
    """Generate all experiment configurations."""
    # Create configs directory if it doesn't exist
    Path("configs").mkdir(exist_ok=True)
    
    print("Generating alpha experiments...")
    generate_alpha_experiments()
    
    print("\nGenerating freeze experiments...")
    generate_freeze_experiments()
    
    print("\nAll experiment configurations generated!")


if __name__ == "__main__":
    main()

