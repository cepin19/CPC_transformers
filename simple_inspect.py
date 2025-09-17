#!/usr/bin/env python3
"""Simple inspection of training examples without full trainer setup."""

from src.config.config import load_config
from src.data.mt_dataset import create_mt_datasets, get_mt_tokenizer

def simple_inspect():
    """Print out first few training examples in both tokenized and detokenized form."""
    
    # Load config
    config = load_config("configs/test_mt_eval_logging_longer.yaml")
    print(f"Config loaded: MT eval enabled = {config.mt_eval.enabled}")
    print(f"Dataset: {config.data.mt_dataset}")
    print(f"Source lang: {config.data.source_lang}, Target lang: {config.data.target_lang}")
    print("=" * 80)
    
    # Get tokenizer
    tokenizer = get_mt_tokenizer(config.model.model_name, config.data.source_lang, config.data.target_lang)
    print(f"Tokenizer: {tokenizer.__class__.__name__}")
    print(f"Vocab size: {tokenizer.vocab_size}")
    print("=" * 80)
    
    # Create datasets
    train_dataset, eval_dataset = create_mt_datasets(
        config=config,
        tokenizer=tokenizer
    )
    
    print(f"Training dataset size: {len(train_dataset)}")
    print(f"Evaluation dataset size: {len(eval_dataset)}")
    print("=" * 80)
    
    # Print first few training examples
    print("FIRST 3 TRAINING EXAMPLES:")
    print("=" * 80)
    
    for i in range(min(3, len(train_dataset))):
        example = train_dataset[i]
        print(f"\n--- EXAMPLE {i+1} ---")
        
        # Show raw example data
        print("Raw example keys:", list(example.keys()))
        
        # Get input_ids and attention_mask
        input_ids = example['input_ids']
        attention_mask = example['attention_mask']
        
        print(f"Input IDs length: {len(input_ids)}")
        print(f"Attention mask length: {len(attention_mask)}")
        
        # Detokenize the full sequence
        full_text = tokenizer.decode(input_ids, skip_special_tokens=False)
        print(f"Full detokenized text:\n{repr(full_text)}")
        
        # Detokenize without special tokens
        clean_text = tokenizer.decode(input_ids, skip_special_tokens=True)
        print(f"Clean detokenized text:\n{clean_text}")
        
        # Show token IDs
        print(f"Token IDs: {input_ids[:20]}{'...' if len(input_ids) > 20 else ''}")
        
        # Show special tokens
        print(f"Special tokens:")
        print(f"  BOS token: {tokenizer.bos_token} (ID: {tokenizer.bos_token_id})")
        print(f"  EOS token: {tokenizer.eos_token} (ID: {tokenizer.eos_token_id})")
        print(f"  PAD token: {tokenizer.pad_token} (ID: {tokenizer.pad_token_id})")
        
        # Show source and target text if available
        if 'source_text' in example:
            print(f"Source text: {example['source_text']}")
        if 'target_text' in example:
            print(f"Target text: {example['target_text']}")
        
        print("-" * 40)
    
    # Also show evaluation examples
    print("\nFIRST 3 EVALUATION EXAMPLES:")
    print("=" * 80)
    
    for i in range(min(3, len(eval_dataset))):
        example = eval_dataset[i]
        print(f"\n--- EVAL EXAMPLE {i+1} ---")
        
        # Show raw example data
        print("Raw example keys:", list(example.keys()))
        
        # Get input_ids and attention_mask
        input_ids = example['input_ids']
        attention_mask = example['attention_mask']
        
        print(f"Input IDs length: {len(input_ids)}")
        print(f"Attention mask length: {len(attention_mask)}")
        
        # Detokenize the full sequence
        full_text = tokenizer.decode(input_ids, skip_special_tokens=False)
        print(f"Full detokenized text:\n{repr(full_text)}")
        
        # Detokenize without special tokens
        clean_text = tokenizer.decode(input_ids, skip_special_tokens=True)
        print(f"Clean detokenized text:\n{clean_text}")
        
        # Show source and target text if available
        if 'source_text' in example:
            print(f"Source text: {example['source_text']}")
        if 'target_text' in example:
            print(f"Target text: {example['target_text']}")
        
        print("-" * 40)
    
    print("\n" + "=" * 80)
    print("INSPECTION COMPLETE")

if __name__ == "__main__":
    simple_inspect()
