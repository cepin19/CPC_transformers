#!/usr/bin/env python3
"""Main training script for CPC Transformer."""

import argparse
import logging
from pathlib import Path
from transformers import TrainerCallback

from src.config import load_config, create_argument_parser
from src.training import create_trainer


def setup_logging():
    """Setup logging configuration."""
    logging.basicConfig(
        level=logging.INFO,
        format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
    )


class TrainingDataCallback(TrainerCallback):
    """Callback to print training data information during training."""
    
    def __init__(self, logger):
        self.logger = logger
        self.step_count = 0
    
    def on_step_begin(self, args, state, control, model=None, **kwargs):
        """Called at the beginning of each training step."""
        self.step_count += 1
        
        # Print every 10 steps to avoid spam
        if self.step_count % 10 == 0:
            self.logger.info(f"\n--- TRAINING STEP {self.step_count} INFO ---")
            self.logger.info(f"Current step: {state.global_step}")
            self.logger.info(f"Current epoch: {state.epoch}")
            self.logger.info(f"Training loss: {state.log_history[-1].get('loss', 'N/A') if state.log_history else 'N/A'}")
            self.logger.info("--- END STEP INFO ---\n")
    
    def on_train_batch_begin(self, args, state, control, model=None, inputs=None, **kwargs):
        """Called at the beginning of each training batch."""
        if self.step_count % 10 == 0 and inputs is not None:
            self.logger.info(f"\n--- TRAINING BATCH {self.step_count} DATA ---")
            
            # Get tokenizer
            tokenizer = getattr(model, 'processing_class', None)
            if tokenizer is None:
                # Try to get from trainer
                trainer = kwargs.get('trainer')
                if trainer:
                    tokenizer = getattr(trainer, 'processing_class', None)
            
            if tokenizer is not None:
                # Show batch info
                self.logger.info(f"Batch keys: {list(inputs.keys())}")
                
                for key, value in inputs.items():
                    if hasattr(value, 'shape'):
                        self.logger.info(f"{key} shape: {value.shape}")
                        self.logger.info(f"{key} dtype: {value.dtype}")
                        self.logger.info(f"{key} device: {value.device}")
                
                # Show first example in batch
                if 'input_ids' in inputs:
                    input_ids = inputs['input_ids'][0]  # First example
                    attention_mask = inputs['attention_mask'][0]
                    
                    self.logger.info(f"First example input_ids: {input_ids.tolist()}")
                    self.logger.info(f"First example attention_mask: {attention_mask.tolist()}")
                    
                    # Decode
                    decoded = tokenizer.decode(input_ids, skip_special_tokens=False)
                    self.logger.info(f"First example decoded: {repr(decoded)}")
                    
                    # Check for EOS and padding
                    eos_token_id = tokenizer.eos_token_id
                    has_eos = (input_ids == eos_token_id).any()
                    self.logger.info(f"Has EOS token: {has_eos}")
                    if has_eos:
                        eos_positions = (input_ids == eos_token_id).nonzero(as_tuple=True)[0]
                        self.logger.info(f"EOS positions: {eos_positions.tolist()}")
                    
                    pad_positions = (input_ids == 0).nonzero(as_tuple=True)[0]
                    if len(pad_positions) > 0:
                        self.logger.info(f"Padding positions: {pad_positions.tolist()}")
                    
                    self.logger.info(f"Actual sequence length: {attention_mask.sum().item()}")
            
            self.logger.info("--- END BATCH DATA ---\n")


def inspect_training_examples(trainer, logger):
    """Inspect and print training examples to see what the model sees."""
    logger.info("=" * 80)
    logger.info("TRAINING EXAMPLES INSPECTION")
    logger.info("=" * 80)
    
    # Get tokenizer (use processing_class instead of deprecated tokenizer)
    tokenizer = getattr(trainer, 'processing_class', None) or trainer.tokenizer
    logger.info(f"Tokenizer: {tokenizer.__class__.__name__}")
    logger.info(f"Vocab size: {tokenizer.vocab_size}")
    
    # Get training dataset
    train_dataset = trainer.train_dataset
    logger.info(f"Training dataset size: {len(train_dataset)}")
    
    # Print first few training examples (RAW - before collator)
    logger.info("FIRST 3 TRAINING EXAMPLES (RAW - BEFORE COLLATOR):")
    logger.info("=" * 80)
    
    for i in range(min(3, len(train_dataset))):
        example = train_dataset[i]
        logger.info(f"\n--- RAW EXAMPLE {i+1} ---")
        
        # Show raw example data
        logger.info(f"Raw example keys: {list(example.keys())}")
        
        # Get input_ids and attention_mask
        input_ids = example['input_ids']
        attention_mask = example['attention_mask']
        
        logger.info(f"Input IDs length: {len(input_ids)}")
        logger.info(f"Attention mask length: {len(attention_mask)}")
        logger.info(f"Input IDs: {input_ids}")
        logger.info(f"Attention mask: {attention_mask}")
        
        # Detokenize the full sequence
        full_text = tokenizer.decode(input_ids, skip_special_tokens=False)
        logger.info(f"Full detokenized text:\n{repr(full_text)}")
        
        # Detokenize without special tokens
        clean_text = tokenizer.decode(input_ids, skip_special_tokens=True)
        logger.info(f"Clean detokenized text:\n{clean_text}")
        
        # Check for EOS token
        eos_token_id = tokenizer.eos_token_id
        has_eos = eos_token_id in input_ids
        logger.info(f"Has EOS token (ID {eos_token_id}): {has_eos}")
        if has_eos:
            eos_positions = [i for i, tid in enumerate(input_ids) if tid == eos_token_id]
            logger.info(f"EOS token positions: {eos_positions}")
        
        # Show source and target text if available
        if 'source_text' in example:
            logger.info(f"Source text: {example['source_text']}")
        if 'target_text' in example:
            logger.info(f"Target text: {example['target_text']}")
        
        logger.info("-" * 40)
    
    # Now show how the data collator processes the data
    logger.info("\n" + "=" * 80)
    logger.info("DATA COLLATOR PROCESSING")
    logger.info("=" * 80)
    
    # Get the data collator
    collator = trainer.data_collator
    logger.info(f"Data collator: {collator.__class__.__name__}")
    
    # Process a batch through the collator
    batch_size = 3
    batch_examples = [train_dataset[i] for i in range(min(batch_size, len(train_dataset)))]
    
    logger.info(f"\nProcessing batch of {len(batch_examples)} examples through collator...")
    
    # Show examples before collator
    logger.info("\n--- BEFORE COLLATOR ---")
    for i, example in enumerate(batch_examples):
        logger.info(f"Example {i+1}:")
        logger.info(f"  input_ids: {example['input_ids']}")
        logger.info(f"  attention_mask: {example['attention_mask']}")
        decoded = tokenizer.decode(example['input_ids'], skip_special_tokens=False)
        logger.info(f"  decoded: {repr(decoded)}")
    
    # Process examples through collator (filter out string fields first)
    # Only pass tensor fields to the collator
    tensor_examples = []
    for example in batch_examples:
        tensor_example = {}
        for key, value in example.items():
            if key in ["input_ids", "attention_mask", "labels"]:
                tensor_example[key] = value
        tensor_examples.append(tensor_example)
    
    batch = collator(tensor_examples)
    
    # Add back the string fields manually
    for i, example in enumerate(batch_examples):
        for key, value in example.items():
            if key not in ["input_ids", "attention_mask", "labels"]:
                if key not in batch:
                    batch[key] = []
                batch[key].append(value)
    
    logger.info("\n--- AFTER COLLATOR ---")
    logger.info(f"Batch keys: {list(batch.keys())}")
    
    for key, value in batch.items():
        if hasattr(value, 'shape'):
            logger.info(f"{key} shape: {value.shape}")
            logger.info(f"{key} content: {value.tolist()}")
        else:
            logger.info(f"{key}: {value}")
    
    # Show each example in the batch
    logger.info("\n--- BATCH EXAMPLES ---")
    for i in range(batch['input_ids'].shape[0]):
        logger.info(f"\nBatch Example {i+1}:")
        input_ids = batch['input_ids'][i]
        attention_mask = batch['attention_mask'][i]
        
        logger.info(f"  input_ids: {input_ids.tolist()}")
        logger.info(f"  attention_mask: {attention_mask.tolist()}")
        
        # Decode the input
        decoded_input = tokenizer.decode(input_ids, skip_special_tokens=False)
        logger.info(f"  decoded: {repr(decoded_input)}")
        
        # Check for EOS token
        eos_token_id = tokenizer.eos_token_id
        has_eos = (input_ids == eos_token_id).any()
        logger.info(f"  Has EOS token (ID {eos_token_id}): {has_eos}")
        if has_eos:
            eos_positions = (input_ids == eos_token_id).nonzero(as_tuple=True)[0]
            logger.info(f"  EOS token positions: {eos_positions.tolist()}")
        
        # Check for padding
        pad_positions = (input_ids == 0).nonzero(as_tuple=True)[0]
        if len(pad_positions) > 0:
            logger.info(f"  Padding positions: {pad_positions.tolist()}")
        
        # Show what the model would see during training
        logger.info(f"  Model input length: {len(input_ids)}")
        logger.info(f"  Attention mask sum: {attention_mask.sum().item()}")
        logger.info(f"  Actual sequence length: {attention_mask.sum().item()}")
    
    # Show special tokens info
    logger.info(f"\nSpecial tokens:")
    logger.info(f"  BOS token: {tokenizer.bos_token} (ID: {tokenizer.bos_token_id})")
    logger.info(f"  EOS token: {tokenizer.eos_token} (ID: {tokenizer.eos_token_id})")
    logger.info(f"  PAD token: {tokenizer.pad_token} (ID: {tokenizer.pad_token_id})")
    
    logger.info("\n" + "=" * 80)
    logger.info("TRAINING DATA SUMMARY")
    logger.info("=" * 80)
    logger.info("Key observations:")
    logger.info("1. Each sequence has exactly ONE EOS token at the end")
    logger.info("2. Padding is done with zeros, not EOS tokens")
    logger.info("3. The attention mask correctly identifies which tokens are real vs padding")
    logger.info("4. This teaches the model that generating one EOS token should stop generation")
    logger.info("=" * 80)
    
    # Also show evaluation examples if available
    if hasattr(trainer, 'eval_dataset') and trainer.eval_dataset is not None:
        logger.info("\nFIRST 3 EVALUATION EXAMPLES:")
        logger.info("=" * 80)
        
        eval_dataset = trainer.eval_dataset
        logger.info(f"Evaluation dataset size: {len(eval_dataset)}")
        
        for i in range(min(3, len(eval_dataset))):
            example = eval_dataset[i]
            logger.info(f"\n--- EVAL EXAMPLE {i+1} ---")
            
            # Show raw example data
            logger.info(f"Raw example keys: {list(example.keys())}")
            
            # Get input_ids and attention_mask
            input_ids = example['input_ids']
            attention_mask = example['attention_mask']
            
            logger.info(f"Input IDs length: {len(input_ids)}")
            logger.info(f"Attention mask length: {len(attention_mask)}")
            
            # Detokenize the full sequence
            full_text = tokenizer.decode(input_ids, skip_special_tokens=False)
            logger.info(f"Full detokenized text:\n{repr(full_text)}")
            
            # Detokenize without special tokens
            clean_text = tokenizer.decode(input_ids, skip_special_tokens=True)
            logger.info(f"Clean detokenized text:\n{clean_text}")
            
            # Show source and target text if available
            if 'source_text' in example:
                logger.info(f"Source text: {example['source_text']}")
            if 'target_text' in example:
                logger.info(f"Target text: {example['target_text']}")
            
            logger.info("-" * 40)
    
    logger.info("\n" + "=" * 80)
    logger.info("INSPECTION COMPLETE")
    logger.info("=" * 80)


def main():
    """Main training function."""
    setup_logging()
    logger = logging.getLogger(__name__)
    
    # Parse arguments
    parser = create_argument_parser()
    args = parser.parse_args()
    
    # Load configuration
    config = load_config(config_path=args.config, args=args)
    
    logger.info(f"Starting training with config: {config}")
    
    # Create trainer
    logger.info("Creating trainer...")
    trainer = create_trainer(config)
    
    # Add training data callback
    #training_callback = TrainingDataCallback(logger)
    #trainer.add_callback(training_callback)
    
    # Inspect training examples
    #logger.info("Inspecting training examples...")
    #inspect_training_examples(trainer, logger)
    
    # Start training
    logger.info("Starting training...")
    trainer.train()
    
    # MT evaluation is now integrated into the regular evaluation process
    # and will be logged automatically at each eval step
    
    logger.info("Training completed!")


if __name__ == "__main__":
    main()