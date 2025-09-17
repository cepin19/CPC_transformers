#!/usr/bin/env python3
"""Basic MT test without CPC model architecture."""

import sys
sys.path.insert(0, 'src')

from transformers import AutoTokenizer, AutoModelForCausalLM, TrainingArguments, Trainer, DataCollatorForSeq2Seq
from src.data.mt_dataset import load_mt_dataset, prepare_mt_data, tokenize_mt_data, get_mt_tokenizer
import torch

def test_basic_mt_training():
    """Test basic MT training without CPC."""
    print("Testing basic MT training...")
    
    # Load dataset
    print("1. Loading dataset...")
    dataset = load_mt_dataset("opus_books", "de", "en", subset=5, split="train")
    prepared_dataset = prepare_mt_data(dataset, "de", "en")
    print(f"✅ Dataset loaded: {len(prepared_dataset)} samples")
    
    # Get tokenizer
    print("2. Loading tokenizer...")
    tokenizer = get_mt_tokenizer("distilgpt2", "de", "en")
    print("✅ Tokenizer loaded")
    
    # Tokenize data
    print("3. Tokenizing data...")
    def tokenize_function(examples):
        tokenized = tokenize_mt_data(examples, tokenizer, max_length=16)
        # Remove text columns that cause issues with data collator
        return {
            "input_ids": tokenized["input_ids"],
            "attention_mask": tokenized["attention_mask"],
            "labels": tokenized["labels"]
        }
    
    tokenized_dataset = prepared_dataset.map(
        tokenize_function,
        batched=True,
        remove_columns=prepared_dataset.column_names
    )
    print("✅ Data tokenized")
    
    # Load model
    print("4. Loading model...")
    model = AutoModelForCausalLM.from_pretrained("distilgpt2")
    print(f"✅ Model loaded: {sum(p.numel() for p in model.parameters()):,} parameters")
    
    # Create data collator
    data_collator = DataCollatorForSeq2Seq(
        tokenizer=tokenizer,
        padding=True,
        return_tensors="pt"
    )
    
    # Create training arguments
    training_args = TrainingArguments(
        output_dir="./test_mt_basic",
        num_train_epochs=0.01,
        per_device_train_batch_size=1,
        per_device_eval_batch_size=1,
        warmup_steps=0,
        logging_steps=1,
        save_steps=2,
        eval_steps=1,
        eval_strategy="steps",
        save_strategy="steps",
        load_best_model_at_end=False,
        report_to="none",
        remove_unused_columns=False,
        dataloader_num_workers=0,
        bf16=False,
        gradient_checkpointing=False,
        optim="adamw_torch"
    )
    
    # Create trainer
    print("5. Creating trainer...")
    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=tokenized_dataset,
        eval_dataset=tokenized_dataset,
        data_collator=data_collator,
        tokenizer=tokenizer
    )
    print("✅ Trainer created")
    
    # Test training
    print("6. Testing training...")
    try:
        trainer.train()
        print("✅ Training completed successfully!")
    except Exception as e:
        print(f"❌ Training failed: {e}")
        return
    
    print("\n🎉 Basic MT training test passed!")

if __name__ == "__main__":
    test_basic_mt_training()
