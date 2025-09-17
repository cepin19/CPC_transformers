#!/usr/bin/env python3
"""Working MT training example."""

import sys
sys.path.insert(0, 'src')

from transformers import AutoTokenizer, AutoModelForCausalLM, TrainingArguments, Trainer, DataCollatorForSeq2Seq
from src.data.mt_dataset import load_mt_dataset, prepare_mt_data, tokenize_mt_data, get_mt_tokenizer
from src.config.config import load_config
import torch

def create_simple_mt_trainer(config):
    """Create a simple MT trainer without CPC."""
    print("Creating simple MT trainer...")
    
    # Load dataset
    print("1. Loading dataset...")
    dataset = load_mt_dataset(
        config.data.mt_dataset,
        config.data.source_lang,
        config.data.target_lang,
        subset=config.data.train_subset,
        split="train"
    )
    prepared_dataset = prepare_mt_data(
        dataset,
        config.data.source_lang,
        config.data.target_lang
    )
    print(f"✅ Dataset loaded: {len(prepared_dataset)} samples")
    
    # Get tokenizer
    print("2. Loading tokenizer...")
    tokenizer = get_mt_tokenizer(
        config.model.model_name,
        config.data.source_lang,
        config.data.target_lang
    )
    print("✅ Tokenizer loaded")
    
    # Tokenize data for causal language modeling
    print("3. Tokenizing data...")
    def tokenize_function(examples):
        # Concatenate source and target for causal language modeling
        texts = []
        for i in range(len(examples["source"])):
            source = examples["source"][i]
            target = examples["target"][i]
            # Create a simple format: source -> target
            text = f"{source} -> {target}"
            texts.append(text)
        
        # Tokenize the concatenated texts
        tokenized = tokenizer(
            texts,
            max_length=config.data.max_seq_len,
            truncation=True,
            padding=False
        )
        
        # For causal LM, labels are the same as input_ids
        tokenized["labels"] = tokenized["input_ids"].copy()
        
        return tokenized
    
    tokenized_dataset = prepared_dataset.map(
        tokenize_function,
        batched=True,
        remove_columns=prepared_dataset.column_names
    )
    print("✅ Data tokenized")
    
    # Load model
    print("4. Loading model...")
    model = AutoModelForCausalLM.from_pretrained(config.model.model_name)
    print(f"✅ Model loaded: {sum(p.numel() for p in model.parameters()):,} parameters")
    
    # Create data collator for language modeling (not seq2seq)
    from transformers import DataCollatorForLanguageModeling
    data_collator = DataCollatorForLanguageModeling(
        tokenizer=tokenizer,
        mlm=False,
        pad_to_multiple_of=8
    )
    
    # Create training arguments
    training_args = TrainingArguments(
        output_dir=config.training.output_dir,
        num_train_epochs=config.training.epochs,
        per_device_train_batch_size=config.data.batch_size,
        per_device_eval_batch_size=config.data.batch_size,
        warmup_steps=config.training.warmup_steps,
        logging_steps=config.training.logging_steps,
        save_steps=config.training.save_steps,
        eval_steps=config.training.eval_steps,
        eval_strategy="steps",
        save_strategy="steps",
        load_best_model_at_end=False,
        report_to=config.training.report_to,
        remove_unused_columns=config.training.remove_unused_columns,
        dataloader_num_workers=config.training.dataloader_num_workers,
        bf16=config.training.bf16,
        gradient_checkpointing=config.training.gradient_checkpointing,
        optim=config.training.optim,
        max_grad_norm=config.training.max_grad_norm,
        gradient_accumulation_steps=config.training.gradient_accumulation_steps
    )
    
    # Create trainer
    print("5. Creating trainer...")
    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=tokenized_dataset,
        eval_dataset=tokenized_dataset,
        data_collator=data_collator,
        processing_class=tokenizer
    )
    print("✅ Trainer created")
    
    return trainer

def main():
    """Main function."""
    print("Starting working MT training...")
    
    # Load configuration
    config = load_config("configs/example_mt_working.yaml")
    print(f"✅ Config loaded: {config.model.model_name}")
    
    # Create trainer
    trainer = create_simple_mt_trainer(config)
    
    # Test training
    print("6. Testing training...")
    try:
        trainer.train()
        print("✅ Training completed successfully!")
        
        # Test generation
        print("7. Testing generation...")
        sample_text = "<de> Hallo Welt"
        inputs = trainer.tokenizer(sample_text, return_tensors="pt")
        
        with torch.no_grad():
            outputs = trainer.model.generate(
                inputs.input_ids,
                max_length=32,
                num_beams=1,
                do_sample=False,
                pad_token_id=trainer.tokenizer.pad_token_id
            )
        
        generated_text = trainer.tokenizer.decode(outputs[0], skip_special_tokens=True)
        print(f"✅ Generation successful!")
        print(f"  Input: {sample_text}")
        print(f"  Output: {generated_text}")
        
    except Exception as e:
        print(f"❌ Training failed: {e}")
        import traceback
        traceback.print_exc()
        return
    
    print("\n🎉 Working MT training test completed successfully!")

if __name__ == "__main__":
    main()
