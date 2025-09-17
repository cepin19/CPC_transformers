"""Configuration management for CPC Transformer training."""

import argparse
import yaml
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional, Dict, Any, List


@dataclass
class ModelConfig:
    """Model configuration parameters."""
    model_name: str = "meta-llama/Llama-3.2-1B"
    cpc_alpha: float = 0.1
    cpc_shift: int = 1
    cpc_max_timestep: Optional[int] = None
    freeze_base: bool = False
    freeze_target: bool = False
    run_cpc: bool = True
    
    # New improved CPC parameters
    cpc_multiple_shifts: Optional[List[int]] = None
    cpc_vectorized: bool = True
    cpc_per_timestep_output: bool = False
    
    # Multi-token generation parameters
    multi_token_generation: bool = False
    num_tokens_to_generate: int = 1


@dataclass
class DataConfig:
    """Data configuration parameters."""
    dataset_name: str = "roneneldan/TinyStories"
    train_subset: int = -1
    eval_subset: int = 400
    max_seq_len: int = 128
    batch_size: int = 24
    
    # Dataset split configuration
    split: str = "train"  # Training split name
    eval_split: str = "validation"  # Evaluation split name
    
    # Machine Translation specific - Training dataset
    source_lang: str = "en"
    target_lang: str = "de"
    mt_dataset: str = None  # e.g., "wmt14", "wmt16", "opus_books"
    mt_source_column: str = "translation"
    mt_target_column: str = None  # Will use source_lang/target_lang if None


@dataclass
class WandbConfig:
    """Weights & Biases configuration parameters."""
    enabled: bool = False
    project_name: str = "cpc-transformer"
    run_name: str = None
    tags: list = None
    notes: str = None
    group: str = None
    job_type: str = None
    
    def __post_init__(self):
        if self.tags is None:
            self.tags = []
        if self.run_name is None:
            self.run_name = f"cpc-run-{self.project_name}"
    
    def set_run_name_from_config(self, config_path: str, suffix: str = "") -> None:
        """Set run name based on config file path and optional suffix."""
        if config_path:
            config_name = Path(config_path).stem  # Get filename without extension
            if suffix:
                self.run_name = f"{config_name}-{suffix}-{self.project_name}"
            else:
                self.run_name = f"{config_name}-{self.project_name}"


@dataclass
class MTEvalConfig:
    """Machine Translation evaluation configuration."""
    enabled: bool = False
    eval_dataset: str = None  # MT dataset for evaluation
    eval_subset: int = 1000
    max_eval_length: int = 128
    num_beams: int = 4
    length_penalty: float = 1.0
    early_stopping: bool = True
    metrics: list = None  # ["bleu", "meteor", "rouge", "bertscore"]
    
    # Evaluation-specific language and column settings
    eval_source_lang: str = None  # If None, uses DataConfig.source_lang
    eval_target_lang: str = None  # If None, uses DataConfig.target_lang
    eval_source_column: str = None  # If None, uses DataConfig.mt_source_column
    eval_target_column: str = None  # If None, uses DataConfig.mt_target_column
    
    def __post_init__(self):
        if self.metrics is None:
            self.metrics = ["bleu", "meteor"]


@dataclass
class TrainingConfig:
    """Training configuration parameters."""
    epochs: float = 1.0
    learning_rate: float = 1e-4
    output_dir: str = "./cpc_llama_out"
    save_steps: int = 10_000
    eval_steps: int = 1000
    logging_steps: int = 500
    warmup_steps: int = 100
    max_grad_norm: float = 1.0
    gradient_accumulation_steps: int = 1
    dataloader_num_workers: int = 4
    remove_unused_columns: bool = True
    load_best_model_at_end: bool = False
    metric_for_best_model: str = "eval_loss"
    greater_is_better: bool = False
    bf16: bool = True
    tf32: bool = True
    gradient_checkpointing: bool = True
    optim: str = "adafactor"
    save_total_limit: int = 1
    report_to: str = "none"  # "wandb", "tensorboard", "none"
    
    def __post_init__(self):
        """Convert string values to appropriate types."""
        # Convert learning_rate to float if it's a string
        if isinstance(self.learning_rate, str):
            self.learning_rate = float(self.learning_rate)


@dataclass
class Config:
    """Main configuration class."""
    model: ModelConfig = field(default_factory=ModelConfig)
    data: DataConfig = field(default_factory=DataConfig)
    training: TrainingConfig = field(default_factory=TrainingConfig)
    wandb: WandbConfig = field(default_factory=WandbConfig)
    mt_eval: MTEvalConfig = field(default_factory=MTEvalConfig)
    
    # Additional parameters
    seed: int = 42
    device: str = "auto"
    
    @classmethod
    def from_yaml(cls, config_path: str) -> 'Config':
        """Load configuration from YAML file."""
        with open(config_path, 'r') as f:
            config_dict = yaml.safe_load(f)
        
        # Convert nested dicts to config objects
        model_config = ModelConfig(**config_dict.get('model', {}))
        data_config = DataConfig(**config_dict.get('data', {}))
        training_config = TrainingConfig(**config_dict.get('training', {}))
        wandb_config = WandbConfig(**config_dict.get('wandb', {}))
        mt_eval_config = MTEvalConfig(**config_dict.get('mt_eval', {}))
        
        # Extract other parameters
        other_params = {k: v for k, v in config_dict.items() 
                       if k not in ['model', 'data', 'training', 'wandb', 'mt_eval']}
        
        return cls(
            model=model_config,
            data=data_config,
            training=training_config,
            wandb=wandb_config,
            mt_eval=mt_eval_config,
            **other_params
        )
    
    def to_yaml(self, config_path: str) -> None:
        """Save configuration to YAML file."""
        config_dict = {
            'model': self.model.__dict__,
            'data': self.data.__dict__,
            'training': self.training.__dict__,
            'wandb': self.wandb.__dict__,
            'mt_eval': self.mt_eval.__dict__,
            'seed': self.seed,
            'device': self.device
        }
        
        with open(config_path, 'w') as f:
            yaml.dump(config_dict, f, default_flow_style=False, indent=2)
    
    @classmethod
    def from_args(cls, args: argparse.Namespace) -> 'Config':
        """Create configuration from command line arguments."""
        model_config = ModelConfig(
            cpc_alpha=args.cpc_alpha,
            cpc_shift=args.shift,
            cpc_max_timestep=args.max_timestep,
            freeze_base=args.freeze_base,
            freeze_target=args.freeze_target,
            # New improved CPC parameters
            cpc_multiple_shifts=getattr(args, 'cpc_multiple_shifts', None),
            cpc_vectorized=getattr(args, 'cpc_vectorized', True),
            cpc_per_timestep_output=getattr(args, 'cpc_per_timestep_output', False),
            # Multi-token generation parameters
            multi_token_generation=getattr(args, 'multi_token_generation', False),
            num_tokens_to_generate=getattr(args, 'num_tokens_to_generate', 1)
        )
        
        data_config = DataConfig(
            train_subset=args.train_subset,
            max_seq_len=args.max_seq_len,
            batch_size=args.batch_size,
            source_lang=getattr(args, 'source_lang', 'en'),
            target_lang=getattr(args, 'target_lang', 'de'),
            mt_dataset=getattr(args, 'mt_dataset', None)
        )
        
        training_config = TrainingConfig(
            epochs=args.epochs,
            learning_rate=args.lr,
            output_dir=args.output_dir,
            report_to=getattr(args, 'report_to', 'none')
        )
        
        wandb_config = WandbConfig(
            enabled=getattr(args, 'wandb_enabled', False),
            project_name=getattr(args, 'wandb_project', 'cpc-transformer'),
            run_name=getattr(args, 'wandb_run_name', None),
            tags=getattr(args, 'wandb_tags', []),
            notes=getattr(args, 'wandb_notes', None),
            group=getattr(args, 'wandb_group', None)
        )
        
        mt_eval_config = MTEvalConfig(
            enabled=getattr(args, 'mt_eval_enabled', False),
            eval_dataset=getattr(args, 'mt_eval_dataset', None),
            eval_subset=getattr(args, 'mt_eval_subset', 1000),
            metrics=getattr(args, 'mt_metrics', ['bleu', 'meteor'])
        )
        
        return cls(
            model=model_config,
            data=data_config,
            training=training_config,
            wandb=wandb_config,
            mt_eval=mt_eval_config
        )


def load_config(config_path: Optional[str] = None, 
                args: Optional[argparse.Namespace] = None) -> Config:
    """Load configuration from YAML file or command line arguments."""
    if config_path and Path(config_path).exists():
        config = Config.from_yaml(config_path)
        # Set wandb run name based on config file path
        if config.wandb.enabled:
            suffix = getattr(args, 'suffix', '') if args else ''
            config.wandb.set_run_name_from_config(config_path, suffix)
        return config
    elif args:
        config = Config.from_args(args)
        # Set wandb run name based on config file path if provided
        if hasattr(args, 'config') and args.config and config.wandb.enabled:
            suffix = getattr(args, 'suffix', '')
            config.wandb.set_run_name_from_config(args.config, suffix)
        return config
    else:
        return Config()


def create_argument_parser() -> argparse.ArgumentParser:
    """Create command line argument parser."""
    parser = argparse.ArgumentParser(description="Train LLaMA with CPC")
    
    # Config file option
    parser.add_argument("--config", type=str, help="Path to YAML config file")
    parser.add_argument("--suffix", type=str, default="", help="Suffix to append to wandb run name")
    
    # Model parameters
    parser.add_argument("--shift", type=int, default=1, help="Shift for CPC prediction")
    parser.add_argument("--max_timestep", type=int, default=None, help="Max timesteps for CPC")
    parser.add_argument("--cpc_alpha", type=float, default=0.1, help="Weight for CPC loss")
    parser.add_argument("--freeze_base", action="store_true", help="Freeze all but new projection layer")
    parser.add_argument("--freeze_target", action="store_true", help="Freeze target model")
    
    # New improved CPC parameters
    parser.add_argument("--cpc_multiple_shifts", type=int, nargs="+", default=None, help="Multiple shifts for CPC")
    parser.add_argument("--cpc_vectorized", action="store_true", default=True, help="Use vectorized CPC computation")
    parser.add_argument("--cpc_per_timestep_output", action="store_true", help="Enable per-timestep CPC output")
    
    # Multi-token generation parameters
    parser.add_argument("--multi_token_generation", action="store_true", help="Enable multi-token generation")
    parser.add_argument("--num_tokens_to_generate", type=int, default=1, help="Number of tokens to generate at each step")
    
    # Data parameters
    parser.add_argument("--train_subset", type=int, default=1, help="Training subset size")
    parser.add_argument("--max_seq_len", type=int, default=32, help="Sequence length")
    parser.add_argument("--batch_size", type=int, default=24, help="Training batch size")
    
    # Training parameters
    parser.add_argument("--epochs", type=float, default=1, help="Number of epochs")
    parser.add_argument("--lr", type=float, default=1e-4, help="Learning rate")
    parser.add_argument("--output_dir", type=str, default="./cpc_llama_out", help="Output directory")
    
    # Wandb parameters
    parser.add_argument("--wandb_enabled", action="store_true", help="Enable Weights & Biases logging")
    parser.add_argument("--wandb_project", type=str, default="cpc-transformer", help="Wandb project name")
    parser.add_argument("--wandb_run_name", type=str, default=None, help="Wandb run name")
    parser.add_argument("--wandb_tags", type=str, nargs="+", default=[], help="Wandb tags")
    parser.add_argument("--wandb_notes", type=str, default=None, help="Wandb run notes")
    parser.add_argument("--wandb_group", type=str, default=None, help="Wandb group name")
    parser.add_argument("--report_to", type=str, default="none", choices=["wandb", "tensorboard", "none"], help="Reporting backend")
    
    # Machine Translation parameters
    parser.add_argument("--source_lang", type=str, default="en", help="Source language for MT")
    parser.add_argument("--target_lang", type=str, default="de", help="Target language for MT")
    parser.add_argument("--mt_dataset", type=str, default=None, help="MT dataset name")
    parser.add_argument("--mt_eval_enabled", action="store_true", help="Enable MT evaluation")
    parser.add_argument("--mt_eval_dataset", type=str, default=None, help="MT evaluation dataset")
    parser.add_argument("--mt_eval_subset", type=int, default=1000, help="MT evaluation subset size")
    parser.add_argument("--mt_metrics", type=str, nargs="+", default=["bleu", "meteor"], help="MT evaluation metrics")
    
    return parser
