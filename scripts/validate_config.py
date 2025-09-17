#!/usr/bin/env python3
"""Validate YAML configuration files."""

import sys
import yaml
from pathlib import Path

# Add src to path
sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

from config.config import Config


def validate_config_file(config_path: str) -> bool:
    """Validate a single configuration file."""
    try:
        print(f"Validating {config_path}...")
        
        # Load and parse the config
        config = Config.from_yaml(config_path)
        
        # Basic validation
        if config.model.cpc_alpha <= 0:
            print(f"  ✗ Invalid cpc_alpha: {config.model.cpc_alpha} (must be > 0)")
            return False
        
        if config.model.cpc_shift < 0:
            print(f"  ✗ Invalid cpc_shift: {config.model.cpc_shift} (must be >= 0)")
            return False
        
        if config.data.batch_size <= 0:
            print(f"  ✗ Invalid batch_size: {config.data.batch_size} (must be > 0)")
            return False
        
        if config.training.epochs <= 0:
            print(f"  ✗ Invalid epochs: {config.training.epochs} (must be > 0)")
            return False
        
        if config.training.learning_rate <= 0:
            print(f"  ✗ Invalid learning_rate: {config.training.learning_rate} (must be > 0)")
            return False
        
        print(f"  ✓ {config_path} is valid")
        return True
        
    except Exception as e:
        print(f"  ✗ Error validating {config_path}: {e}")
        return False


def main():
    """Validate all configuration files."""
    config_dir = Path(__file__).parent.parent / "configs"
    
    if not config_dir.exists():
        print(f"Config directory not found: {config_dir}")
        return 1
    
    # Find all YAML files
    yaml_files = list(config_dir.glob("*.yaml"))
    
    if not yaml_files:
        print("No YAML configuration files found")
        return 1
    
    print(f"Found {len(yaml_files)} configuration files to validate")
    print("=" * 50)
    
    valid_count = 0
    total_count = len(yaml_files)
    
    for yaml_file in sorted(yaml_files):
        if validate_config_file(str(yaml_file)):
            valid_count += 1
    
    print("=" * 50)
    print(f"Validation complete: {valid_count}/{total_count} files are valid")
    
    if valid_count == total_count:
        print("✓ All configuration files are valid!")
        return 0
    else:
        print("✗ Some configuration files have errors")
        return 1


if __name__ == "__main__":
    sys.exit(main())

