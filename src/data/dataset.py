"""Dataset creation and tokenization functions."""

from datasets import load_dataset
from transformers import AutoTokenizer, DataCollatorForLanguageModeling
from typing import Dict, Any, Tuple

from ..config.config import DataConfig


def tokenize_function(examples: Dict[str, Any], tokenizer: AutoTokenizer, max_length: int) -> Dict[str, Any]:
    """
    Tokenize text examples for language modeling.
    
    Args:
        examples: Dictionary containing text examples
        tokenizer: Tokenizer to use
        max_length: Maximum sequence length
    
    Returns:
        Tokenized examples
    """
    return tokenizer(
        examples["text"],
        truncation=True,
        max_length=max_length,
    )


def create_datasets(config: DataConfig, tokenizer: AutoTokenizer) -> Tuple[Any, Any, DataCollatorForLanguageModeling]:
    """
    Create training and evaluation datasets.
    
    Args:
        config: Data configuration
        tokenizer: Tokenizer to use
    
    Returns:
        Tuple of (train_dataset, eval_dataset, data_collator)
    """
    # Load datasets
    train_dataset = load_dataset(
        config.dataset_name, 
        split=f'train[:{config.train_subset}]' if config.train_subset > 0 else 'train'
    )
    
    eval_dataset = load_dataset(
        config.dataset_name, 
        split=f'validation[:{config.eval_subset}]'
    )
    
    # Create tokenization function with config
    tokenize_fn = lambda examples: tokenize_function(examples, tokenizer, config.max_seq_len)
    
    # Tokenize datasets
    train_dataset = train_dataset.map(
        tokenize_fn,
        batched=True,
        remove_columns=["text"]
    )
    
    eval_dataset = eval_dataset.map(
        tokenize_fn,
        batched=True,
        remove_columns=["text"]
    )
    
    # Create data collator
    data_collator = DataCollatorForLanguageModeling(
        tokenizer=tokenizer,
        mlm=False,  # for causal LM, not masked LM
    )
    
    return train_dataset, eval_dataset, data_collator


def get_tokenizer(model_name: str) -> AutoTokenizer:
    """
    Get tokenizer for the specified model.
    
    Args:
        model_name: Name of the model to get tokenizer for
    
    Returns:
        Tokenizer instance
    """
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    tokenizer.pad_token = tokenizer.eos_token
    return tokenizer
