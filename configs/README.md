# Configuration Examples

This directory contains example YAML configuration files for different use cases and experiments.

## Available Configurations

### 1. `example_comprehensive.yaml`
**Purpose**: Complete reference with all available options
- Shows every configuration parameter with explanations
- Uses a public model for easy testing
- Good starting point for understanding all options

### 2. `example_quick_test.yaml`
**Purpose**: Fast testing and debugging
- Uses small model (GPT-2) and dataset
- Very short training (0.1 epochs)
- CPU-compatible settings
- Perfect for testing code changes

### 3. `example_production.yaml`
**Purpose**: Serious training runs
- Uses LLaMA model (requires authentication)
- Full dataset training
- Optimized for performance
- Mixed precision training

### 4. `example_alpha_sweep.yaml`
**Purpose**: Testing different CPC alpha values
- Template for alpha value experiments
- Medium-sized dataset
- Easy to modify for different alpha values

### 5. `example_freeze_experiments.yaml`
**Purpose**: Testing different freezing strategies
- Template for freezing experiments
- Comments explaining different freezing options
- Easy to modify for different strategies

## Usage Examples

### Quick Testing
```bash
# Test the code with a small model
python train.py --config configs/example_quick_test.yaml
```

### Production Training
```bash
# Run serious training (requires HuggingFace authentication)
python train.py --config configs/example_production.yaml
```

### Alpha Value Experiments
```bash
# Test different alpha values
python train.py --config configs/example_alpha_sweep.yaml --cpc_alpha 1e-4
```

### Freezing Experiments
```bash
# Test different freezing strategies
python train.py --config configs/example_freeze_experiments.yaml --freeze_target
```

## Configuration Parameters

### Model Parameters
- `model_name`: HuggingFace model identifier
- `cpc_alpha`: Weight for CPC loss (0.1 = 10% of total loss)
- `cpc_shift`: Number of positions to shift for prediction
- `cpc_max_timestep`: Maximum timestep for CPC (null = all)
- `freeze_base`: Whether to freeze base model parameters
- `freeze_target`: Whether to freeze target model parameters
- `run_cpc`: Enable/disable CPC loss computation

### Data Parameters
- `dataset_name`: HuggingFace dataset name
- `train_subset`: Training subset size (-1 = full dataset)
- `eval_subset`: Evaluation subset size
- `max_seq_len`: Maximum sequence length
- `batch_size`: Training batch size

### Training Parameters
- `epochs`: Number of training epochs
- `learning_rate`: Learning rate
- `output_dir`: Directory for model checkpoints
- `save_steps`: Steps between model saves
- `eval_steps`: Steps between evaluations
- `logging_steps`: Steps between logging
- `bf16`: Use bfloat16 (requires compatible hardware)
- `tf32`: Use TF32 (requires compatible hardware)
- `gradient_checkpointing`: Enable gradient checkpointing
- `optim`: Optimizer type
- `save_total_limit`: Maximum number of checkpoints to keep

### Additional Parameters
- `seed`: Random seed for reproducibility
- `device`: Device to use ("auto", "cpu", "cuda", "cuda:0")

## Creating Custom Configurations

1. **Copy an existing config**:
   ```bash
   cp configs/example_comprehensive.yaml configs/my_experiment.yaml
   ```

2. **Modify the parameters** you want to change

3. **Run your experiment**:
   ```bash
   python train.py --config configs/my_experiment.yaml
   ```

## Tips for Different Use Cases

### For Testing Code Changes
- Use `example_quick_test.yaml`
- Set `device: "cpu"` for compatibility
- Use small `train_subset` and `batch_size`
- Set short `epochs` (0.1 or less)

### For GPU Training
- Use `device: "auto"` or `device: "cuda"`
- Enable `bf16: true` if your GPU supports it
- Increase `batch_size` based on GPU memory
- Use `gradient_checkpointing: true` to save memory

### For Long Training Runs
- Use `example_production.yaml` as a starting point
- Set `save_steps` and `eval_steps` appropriately
- Use `save_total_limit` to manage disk space
- Consider using `adafactor` optimizer for memory efficiency

### For Experiments
- Use the sweep templates as starting points
- Modify the `output_dir` to avoid conflicts
- Use different `seed` values for multiple runs
- Consider using the experiment generation script

## Troubleshooting

### Common Issues

1. **Model Access Error**: Some models require HuggingFace authentication
   - Solution: Log in with `huggingface-cli login`
   - Alternative: Use public models like "gpt2" or "meta-llama/Llama-3.2-1B"

2. **Out of Memory**: Batch size too large for GPU
   - Solution: Reduce `batch_size` or enable `gradient_checkpointing`

3. **Slow Training**: Using CPU or inefficient settings
   - Solution: Use GPU, enable `bf16`, or use `adafactor` optimizer

4. **Configuration Not Found**: Wrong path to config file
   - Solution: Use relative path from project root: `configs/example_quick_test.yaml`

### Getting Help

- Check the main README.md for general usage
- Look at the example configs for parameter values
- Use the test scripts to verify your setup
- Check the logs for specific error messages

