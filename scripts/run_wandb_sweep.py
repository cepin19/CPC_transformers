#!/usr/bin/env python3
"""Run Weights & Biases hyperparameter sweeps."""

import argparse
import subprocess
import sys
from pathlib import Path


def run_sweep(sweep_config_path: str, count: int = 5, project: str = None):
    """
    Run a wandb sweep.
    
    Args:
        sweep_config_path: Path to sweep configuration file
        count: Number of runs to execute
        project: Wandb project name (overrides config)
    """
    # Check if wandb is installed
    try:
        import wandb
    except ImportError:
        print("Error: wandb is not installed. Install it with: pip install wandb")
        return 1
    
    # Check if sweep config exists
    if not Path(sweep_config_path).exists():
        print(f"Error: Sweep config file not found: {sweep_config_path}")
        return 1
    
    # Create sweep
    cmd = ["wandb", "sweep", sweep_config_path]
    if project:
        cmd.extend(["--project", project])
    
    print(f"Creating sweep with config: {sweep_config_path}")
    result = subprocess.run(cmd, capture_output=True, text=True)
    
    if result.returncode != 0:
        print(f"Error creating sweep: {result.stderr}")
        return 1
    
    # Extract sweep ID from output
    sweep_id = None
    for line in result.stdout.split('\n'):
        if 'sweep' in line and 'created' in line:
            # Extract sweep ID from line like "Created sweep: username/project/sweep_id"
            parts = line.split()
            for part in parts:
                if '/' in part and 'sweep' in part:
                    sweep_id = part.split('/')[-1]
                    break
            break
    
    if not sweep_id:
        print("Error: Could not extract sweep ID from wandb output")
        print(f"Wandb output: {result.stdout}")
        return 1
    
    print(f"Sweep created with ID: {sweep_id}")
    
    # Run the sweep
    print(f"Starting {count} runs...")
    cmd = ["wandb", "agent", f"--count={count}"]
    if project:
        cmd.extend(["--project", project])
    cmd.append(sweep_id)
    
    try:
        subprocess.run(cmd, check=True)
        print("Sweep completed successfully!")
        return 0
    except subprocess.CalledProcessError as e:
        print(f"Error running sweep: {e}")
        return 1


def main():
    """Main function."""
    parser = argparse.ArgumentParser(description="Run wandb hyperparameter sweeps")
    parser.add_argument("--sweep_config", type=str, 
                       default="configs/wandb_sweep_config.yaml",
                       help="Path to sweep configuration file")
    parser.add_argument("--count", type=int, default=5,
                       help="Number of runs to execute")
    parser.add_argument("--project", type=str, default=None,
                       help="Wandb project name (overrides config)")
    
    args = parser.parse_args()
    
    return run_sweep(args.sweep_config, args.count, args.project)


if __name__ == "__main__":
    sys.exit(main())

