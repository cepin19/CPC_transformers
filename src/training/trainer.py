"""Training utilities and trainer creation."""

import os
import torch
import wandb
from transformers import TrainingArguments
from hf_mtask_trainer import HfMultiTaskTrainer

from ..config.config import Config
from ..models import LlamaForCausalLMwithCPC
from ..data import create_datasets, get_tokenizer, create_mt_datasets, get_mt_tokenizer
from ..evaluation.mt_metrics import MTMetricsComputer


def init_wandb(config: Config) -> None:
    """
    Initialize Weights & Biases logging.
    
    Args:
        config: Configuration object
    """
    if not config.wandb.enabled:
        return
    
    # Set environment variables for wandb
    os.environ["WANDB_PROJECT"] = config.wandb.project_name
    if config.wandb.run_name:
        os.environ["WANDB_NAME"] = config.wandb.run_name
    if config.wandb.group:
        os.environ["WANDB_GROUP"] = config.wandb.group
    if config.wandb.job_type:
        os.environ["WANDB_JOB_TYPE"] = config.wandb.job_type
    
    # Initialize wandb
    wandb.init(
        project=config.wandb.project_name,
        name=config.wandb.run_name,
        tags=config.wandb.tags,
        notes=config.wandb.notes,
        group=config.wandb.group,
        job_type=config.wandb.job_type,
        config={
            "model": config.model.__dict__,
            "data": config.data.__dict__,
            "training": config.training.__dict__,
            "seed": config.seed,
            "device": config.device
        }
    )


def create_model(config: Config) -> LlamaForCausalLMwithCPC:
    """
    Create the CPC LLaMA model.
    
    Args:
        config: Configuration object
    
    Returns:
        Configured model
    """
    # Create frozen model if needed
    frozen_model = None
    if config.model.freeze_target:
        from transformers import LlamaForCausalLM
        frozen_model = LlamaForCausalLM.from_pretrained(config.model.model_name)
        for name, param in frozen_model.named_parameters():
            param.requires_grad = False
    
    # Create main model
    model = LlamaForCausalLMwithCPC.from_pretrained(
        config.model.model_name,
        cpc_alpha=config.model.cpc_alpha,
        shift=config.model.cpc_shift,
        max_timestep=config.model.cpc_max_timestep,
        frozen_model=frozen_model,
        freeze_base=config.model.freeze_base,
        # New improved CPC parameters
        cpc_multiple_shifts=config.model.cpc_multiple_shifts,
        cpc_vectorized=config.model.cpc_vectorized,
        cpc_per_timestep_output=config.model.cpc_per_timestep_output,
        # Multi-token generation parameters
        multi_token_generation=config.model.multi_token_generation,
        num_tokens_to_generate=config.model.num_tokens_to_generate
    )
    
    # Apply freezing if needed
    if config.model.freeze_base:
        for name, param in model.named_parameters():
            if name != "cpc_projection.weight":
                param.requires_grad = False
            else:
                param.requires_grad = True
    
    return model


def create_training_arguments(config: Config) -> TrainingArguments:
    """
    Create training arguments from config.
    
    Args:
        config: Configuration object
    
    Returns:
        TrainingArguments object
    """
    # Determine reporting backend
    report_to = []
    if config.wandb.enabled:
        report_to.append("wandb")
    if config.training.report_to == "tensorboard":
        report_to.append("tensorboard")
    
    # Check if tf32 is supported
    tf32_enabled = False
    if config.training.tf32:
        try:
            import torch
            if torch.cuda.is_available():
                # Check if GPU supports tf32 (Ampere or newer)
                gpu_name = torch.cuda.get_device_name(0)
                if "RTX 30" in gpu_name or "RTX 40" in gpu_name or "A100" in gpu_name or "H100" in gpu_name:
                    tf32_enabled = True
        except:
            pass
    
    return TrainingArguments(
        output_dir=config.training.output_dir,
        overwrite_output_dir=True,
        per_device_train_batch_size=config.data.batch_size,
        num_train_epochs=config.training.epochs,
        save_steps=config.training.save_steps,
        eval_strategy="steps",
        eval_steps=config.training.eval_steps,
        bf16=config.training.bf16,
        tf32=tf32_enabled,
        learning_rate=config.training.learning_rate,
        gradient_checkpointing=config.training.gradient_checkpointing,
        optim=config.training.optim,
        save_total_limit=config.training.save_total_limit,
        logging_steps=config.training.logging_steps,
        report_to=report_to if report_to else "none",
        run_name=config.wandb.run_name if config.wandb.enabled else None,
    )


def create_trainer(config: Config) -> HfMultiTaskTrainer:
    """
    Create the trainer with all components.
    
    Args:
        config: Configuration object
    
    Returns:
        Configured trainer
    """
    # Initialize wandb if enabled
    init_wandb(config)
    
    # Get tokenizer
    tokenizer = get_tokenizer(config.model.model_name)
    tokenizer.add_special_tokens({"pad_token": "<|reserved_special_token_0|>"})
    tokenizer.padding_side = 'right' 
    # Create datasets - use MT datasets if MT evaluation is enabled
    if config.mt_eval.enabled:
        train_dataset, eval_dataset, data_collator = create_mt_datasets(config.data, config.mt_eval, tokenizer)
       
    else:
        train_dataset, eval_dataset, data_collator = create_datasets(config.data, tokenizer)
    
    # Create model - use CPC wrapper for non-LLaMA models or standard model for MT without CPC
    if config.mt_eval.enabled and not config.model.run_cpc:
        from transformers import AutoModelForCausalLM
        model = AutoModelForCausalLM.from_pretrained(config.model.model_name)
    elif config.model.model_name in ['distilgpt2', 'gpt2', 'gpt2-medium', 'gpt2-large']:
        # Use CPC wrapper for non-LLaMA models to enable CPC metrics
        from transformers import AutoModelForCausalLM
        from ..models.cpc_wrapper import CPCWrapper
        
        base_model = AutoModelForCausalLM.from_pretrained(config.model.model_name)
        model = CPCWrapper(
            base_model=base_model,
            cpc_shift=config.model.cpc_shift,
            cpc_max_timestep=config.model.cpc_max_timestep,
            cpc_alpha=config.model.cpc_alpha,
            run_cpc=config.model.run_cpc,
            cpc_multiple_shifts=config.model.cpc_multiple_shifts,
            cpc_vectorized=config.model.cpc_vectorized,
            cpc_per_timestep_output=config.model.cpc_per_timestep_output,
        )
    else:
        model = create_model(config)
    model.config.pad_token_id = tokenizer.pad_token_id
    model.config.eos_token_id = tokenizer.eos_token_id
    # Create training arguments
    training_args = create_training_arguments(config)
    
    # Create trainer
    trainer = HfMultiTaskTrainer(
        model=model,
        args=training_args,
        train_dataset=train_dataset,
        eval_dataset=eval_dataset,
        data_collator=data_collator
    )
    
    # Add MT evaluation method if MT evaluation is enabled
    if config.mt_eval.enabled:
        # Use evaluation-specific language settings or fall back to training settings
        eval_source_lang = config.mt_eval.eval_source_lang or config.data.source_lang
        eval_target_lang = config.mt_eval.eval_target_lang or config.data.target_lang
        
        # Get MT tokenizer
        mt_tokenizer = get_mt_tokenizer(config.model.model_name, eval_source_lang, eval_target_lang)
        trainer.processing_class = mt_tokenizer
        
        # Initialize MT metrics computer
        mt_metrics_computer = MTMetricsComputer(
            metrics=config.mt_eval.metrics,
            language=eval_target_lang
        )
        
        # Store MT config and metrics computer for use in evaluation
        trainer._mt_config = config
        trainer._mt_metrics_computer = mt_metrics_computer
        
        # Bind MT evaluation method to trainer
        def evaluate_mt():
            return _evaluate_mt(trainer, config, mt_metrics_computer)
        
        trainer.evaluate_mt = evaluate_mt
        
        # Override the evaluate method to include MT evaluation
        original_evaluate = trainer.evaluate
        
        def evaluate_with_mt(eval_dataset=None, ignore_keys=None, metric_key_prefix="eval"):
            # Run standard evaluation
            eval_results = original_evaluate(eval_dataset, ignore_keys, metric_key_prefix)
            
            
            # Run MT evaluation
            mt_results = _evaluate_mt(trainer, config, mt_metrics_computer)
            
            # Add MT metrics to the results
            if isinstance(mt_results, dict) and 'metrics' in mt_results:
                mt_metrics = mt_results['metrics']
                # Store predictions and references for potential logging
                trainer._last_mt_predictions = mt_results.get('predictions', [])
                trainer._last_mt_references = mt_results.get('references', [])
            else:
                mt_metrics = mt_results
                trainer._last_mt_predictions = []
                trainer._last_mt_references = []
                
            # Prefix MT metrics and add to results
            for key, value in mt_metrics.items():
                eval_results[f"{metric_key_prefix}_{key}"] = value
            
            # Display MT metrics and predictions in console
        #    print(f"\n🔍 MT Evaluation Results (Step {trainer.state.global_step}):")
         #   for key, value in mt_metrics.items():
          #      print(f"  {key.upper()}: {value:.4f}")
            
            # Display sample predictions
           # if trainer._last_mt_predictions and trainer._last_mt_references:
            #    print(f"\n📝 Sample Predictions ({len(trainer._last_mt_predictions)} samples):")
            #    for i, (pred, ref) in enumerate(zip(trainer._last_mt_predictions[:3], trainer._last_mt_references[:3])):
             #       print(f"  Sample {i+1}:")
              #      print(f"    Reference: {ref}")
               #     print(f"    Prediction: {pred}")
                #    print()
            
            # Directly log MT metrics to wandb if enabled
            if "wandb" in trainer.args.report_to:
                import wandb
                
                # Log MT metrics directly
                mt_metrics_to_log = {}
                for key, value in mt_metrics.items():
                    mt_metrics_to_log[f"{metric_key_prefix}_{key}"] = value
                
                if mt_metrics_to_log:
                    wandb.log(mt_metrics_to_log, step=trainer.state.global_step)
                 #   print(f"✅ Logged MT metrics to wandb: {mt_metrics_to_log}")
                
                # Log MT predictions table if available
                if trainer._last_mt_predictions and trainer._last_mt_references:
                    table_data = []
                    for i, (pred, ref) in enumerate(zip(trainer._last_mt_predictions[:20], trainer._last_mt_references[:20])):
                        table_data.append([
                            i + 1,
                            ref[:100] + "..." if len(ref) > 100 else ref,
                            pred[:100] + "..." if len(pred) > 100 else pred
                        ])
                    
                    mt_table = wandb.Table(
                        columns=["Index", "Reference", "Prediction"],
                        data=table_data
                    )
                    
                    wandb.log({"mt_evaluation_samples": mt_table}, step=trainer.state.global_step)
                 #   print(f"✅ Logged MT evaluation samples table to wandb with {len(table_data)} samples")
                
            return eval_results
        
        trainer.evaluate = evaluate_with_mt
        
        # Override the log method to log MT predictions to wandb
        original_log = trainer.log
        
        def log_with_mt_predictions(logs, start_time=None):
            # Call the original log method
            original_log(logs, start_time)
        
        trainer.log = log_with_mt_predictions
    
    return trainer

def _evaluate_mt(trainer, config, mt_metrics_computer):
    """
    Evaluate the model on machine translation metrics.
    
    Args:
        trainer: The trainer instance
        config: Configuration object
        mt_metrics_computer: MT metrics computer instance
    
    Returns:
        Dictionary of MT metrics
    """
    # Get evaluation dataset
    eval_dataset = trainer.eval_dataset
    
    # Ensure tokenizer is available
    if not hasattr(trainer, 'processing_class') or trainer.processing_class is None:
        from ..data.mt_dataset import get_mt_tokenizer
        # Use evaluation-specific language settings or fall back to training settings
        eval_source_lang = config.mt_eval.eval_source_lang or config.data.source_lang
        eval_target_lang = config.mt_eval.eval_target_lang or config.data.target_lang
        trainer.processing_class = get_mt_tokenizer(config.model.model_name, eval_source_lang, eval_target_lang)
    
    # Generate translations
    predictions = []
    predictions_raw = []
    references = []
    
    for i in range(min(len(eval_dataset), config.mt_eval.eval_subset)):
        example = eval_dataset[i]
        
        # For evaluation, create input without target text
        # Use source_text to create evaluation prompt
        source_text = example['source_text']
        # Use evaluation-specific language settings or fall back to training settings
        source_lang = config.mt_eval.eval_source_lang or config.data.source_lang
        target_lang = config.mt_eval.eval_target_lang or config.data.target_lang
        
        # Create evaluation prompt (without target text)
        eval_prompt = f"Translate from {source_lang} into {target_lang}. {source_lang}: {source_text} {target_lang}:"
        
        # Tokenize the evaluation prompt
        eval_inputs = trainer.processing_class(
            eval_prompt,
            max_length=config.mt_eval.max_eval_length,
            truncation=True,
            padding=False,
            return_tensors="pt"
        )
        print(eval_inputs)
        print(trainer.processing_class.decode(eval_inputs['input_ids'][0], skip_special_tokens=False))
        input_ids = eval_inputs['input_ids']
        attention_mask = eval_inputs['attention_mask']
        
        # Generate translation
        with torch.no_grad():
            # Calculate max_new_tokens, ensuring it's at least 1
            max_new_tokens = max(1, config.mt_eval.max_eval_length - input_ids.shape[1])
            trainer.model.config.use_cache = True
            trainer.model.generation_config.pad_token_id = trainer.processing_class.pad_token_id
            trainer.model.generation_config.eos_token_id = trainer.processing_class.eos_token_id
            generated = trainer.model.generate(
                input_ids=input_ids.to(trainer.model.device),
                attention_mask=attention_mask.to(trainer.model.device),
                max_new_tokens=max_new_tokens,
                num_beams=config.mt_eval.num_beams,
                length_penalty=config.mt_eval.length_penalty,
                early_stopping=config.mt_eval.early_stopping,
                do_sample=True,  # Enable sampling for more natural stopping
                temperature=0.1,  # Higher temperature for more diverse generation
                
                pad_token_id=trainer.processing_class.pad_token_id,
                eos_token_id=trainer.processing_class.eos_token_id,
                
            )
        
        # Extract only the newly generated tokens (exclude the input prompt)
        input_length = input_ids.shape[1]
        generated_tokens = generated[0][input_length:]  # Only the newly generated tokens
        generated_text = trainer.processing_class.decode(generated_tokens, skip_special_tokens=True)
        # Decode only the newly generated text
        # Don't skip special tokens to preserve EOS tokens for debugging
        generated_text_raw = trainer.processing_class.decode(generated_tokens, skip_special_tokens=False)       

        predictions.append(generated_text)
        predictions_raw.append(generated_text_raw)
        #print(f"Generated tokens: {generated_tokens.tolist()}")
        #print(f"Raw generated: '{generated_text_raw}'")
        #print(f"Cleaned generated: '{generated_text}'")

        # Get reference
        if 'target_text' in example:
            # Use target_text directly
            reference_text = example['target_text']
            references.append(reference_text)
        elif 'labels' in example:
            labels = example['labels']
            if isinstance(labels, list):
                labels = torch.tensor(labels)
            # Remove padding tokens
            labels = labels[labels != -100]
            reference_text = trainer.processing_class.decode(labels, skip_special_tokens=True)
            references.append(reference_text)
    
    # Compute metrics
    metrics = mt_metrics_computer.compute_all(predictions, references)
    
    # Return both metrics and the actual predictions/references for logging
    return {
        'metrics': metrics,
        'predictions': predictions,
        'references': references,
        'predictions_raw': predictions_raw
    }