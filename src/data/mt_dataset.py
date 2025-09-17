"""Machine Translation dataset handling."""

from typing import Dict, Any, List, Tuple, Optional
from datasets import load_dataset, Dataset
from transformers import AutoTokenizer, PreTrainedTokenizerBase
from transformers import AutoTokenizer, DataCollatorForLanguageModeling

from ..config.config import DataConfig, MTEvalConfig


def load_mt_dataset(
    dataset_name: str,
    source_lang: str,
    target_lang: str,
    subset: int = -1,
    split: str = "train"
) -> Dataset:
    """
    Load machine translation dataset.
    
    Args:
        dataset_name: Name of the dataset
        source_lang: Source language code
        target_lang: Target language code
        subset: Number of samples (-1 for all)
        split: Dataset split
    
    Returns:
        Loaded dataset
    """
    try:
        if dataset_name == "opus_books":
            # Load OPUS Books dataset
            dataset = load_dataset("opus_books", f"{source_lang}-{target_lang}", split=split)
        elif dataset_name == "wmt14":
            # Load WMT14 dataset
            dataset = load_dataset("wmt14", f"{source_lang}-{target_lang}", split=split)
        elif dataset_name == "iwslt2017":
            # Load IWSLT 2017 dataset
            dataset = load_dataset("iwslt2017", f"iwslt2017-{source_lang}-{target_lang}", split=split)
        elif dataset_name == "wmt16":
            # Load WMT16 dataset
            dataset = load_dataset("wmt16", f"{source_lang}-{target_lang}", split=split)
        elif dataset_name == "wmt17":
            # Load WMT17 dataset
            dataset = load_dataset("wmt17", f"{source_lang}-{target_lang}", split=split)
        else:
            # Try to load as generic dataset
            dataset = load_dataset(dataset_name, split=split)
        
        if subset > 0:
            dataset = dataset.select(range(min(subset, len(dataset))))
        
        return dataset
    except Exception as e:
        print(f"Error loading dataset {dataset_name}: {e}")
        # Fallback to a simple dummy dataset for testing
        from datasets import Dataset
        dummy_data = {
            "translation": [
                {"en": f"Hello world {i}", source_lang: f"Hello world {i}", target_lang: f"Hallo Welt {i}"}
                for i in range(100)
            ]
        }
        return Dataset.from_dict(dummy_data)


def prepare_mt_data(
    dataset: Dataset,
    source_lang: str,
    target_lang: str,
    source_column: str = "translation",
    target_column: str = None
) -> Dataset:
    """
    Prepare MT dataset with proper column names.
    
    Args:
        dataset: Raw dataset
        source_lang: Source language code
        target_lang: Target language code
        source_column: Column containing translations
        target_column: Target column name (auto-generated if None)
    
    Returns:
        Prepared dataset
    """
    if target_column is None:
        target_column = f"{source_lang}_{target_lang}"
    
    # Check if this is a Flores-style dataset (has source_lang and target_lang columns)
    if "source_lang" in dataset.column_names and "target_lang" in dataset.column_names:
        # Flores format: pre-filter by language codes for efficiency
        print(f"Pre-filtering Flores dataset for {source_lang} -> {target_lang}")
        filtered_dataset = dataset.filter(
            lambda x: x["source_lang"] == source_lang and x["target_lang"] == target_lang
        )
        print(f"Filtered from {len(dataset)} to {len(filtered_dataset)} examples")
        
        # Now process the filtered dataset
        def process_flores_example(example):
            source_text = example.get("source", "")
            target_text = example.get("target", "")
            
            # Skip if texts are empty
            if not source_text.strip() or not target_text.strip():
                return {"skip": True}
            
            return {
                "source": source_text,
                "target": target_text,
                "source_lang": source_lang,
                "target_lang": target_lang
            }
        
        processed_dataset = filtered_dataset.map(process_flores_example, remove_columns=filtered_dataset.column_names)
        
        # Filter out any examples marked for skipping (empty texts)
        final_dataset = processed_dataset.filter(lambda x: isinstance(x, dict) and "skip" not in x)
        
        return final_dataset
    
    else:
        # WMT14 format or other formats: use the original approach
        def process_example(example):
            if source_column is not None and source_column in example:
                # WMT14 format: nested translation structure
                if isinstance(example[source_column], dict):
                    source_text = example[source_column].get(source_lang, "")
                    target_text = example[source_column].get(target_lang, "")
                else:
                    # Flat structure with source_column as the main column
                    source_text = example.get(source_lang, "")
                    target_text = example.get(target_lang, "")
            else:
                # Direct language columns (fallback)
                source_text = example.get(source_lang, "")
                target_text = example.get(target_lang, "")
            
            # Skip if texts are empty
            if not source_text.strip() or not target_text.strip():
                return {"skip": True}
            
            return {
                "source": source_text,
                "target": target_text,
                "source_lang": source_lang,
                "target_lang": target_lang
            }

        # Process examples and filter out None values (non-matching languages)
        processed_dataset = dataset.map(process_example, remove_columns=dataset.column_names)
        
        # Filter out examples marked for skipping
        filtered_dataset = processed_dataset.filter(lambda x: isinstance(x, dict) and "skip" not in x)
        
        return filtered_dataset


def tokenize_mt_data(
    examples: Dict[str, Any],
    tokenizer: PreTrainedTokenizerBase,
    max_length: int = 128,
    source_column: str = "source",
    target_column: str = "target",
    source_lang: str = "en",
    target_lang: str = "de",
    use_prompt_wrapping: bool = True
) -> Dict[str, Any]:
    """
    Tokenize machine translation data with optional prompt wrapping.
    Uses the same format as normal datasets (input_ids, attention_mask only).
    
    Args:
        examples: Batch of examples
        tokenizer: Tokenizer to use
        max_length: Maximum sequence length
        source_column: Source text column name
        target_column: Target text column name
        source_lang: Source language code
        target_lang: Target language code
        use_prompt_wrapping: Whether to wrap data in translation prompts
    
    Returns:
        Tokenized examples (same format as normal datasets)
    """
    # Prepare source and target texts
    sources = examples[source_column]
    targets = examples[target_column]
    tokenizer.add_special_tokens({"pad_token": "<|reserved_special_token_0|>"})
    tokenizer.padding_side = 'right' 
    tokenizer.add_eos_token=True
    if use_prompt_wrapping:
        # Create translation prompts
        prompts = []
        for source, target in zip(sources, targets):
            prompt = f"Translate from {source_lang} into {target_lang}. {source_lang}: {source} {target_lang}: {target} {tokenizer.eos_token}"
            prompts.append(prompt)
        
        # Tokenize the prompts (same as normal datasets)
        model_inputs = tokenizer(
            prompts,
            max_length=max_length, 
            padding=True,
            truncation=True)        
        
    else:
        # Original behavior without prompt wrapping
        # Tokenize source texts (same as normal datasets)
        model_inputs = tokenizer(
            [s+tokenizer.eos_token for s in sources],
            max_length=max_length,
            padding=True,
            truncation=True)
        
    # Keep original texts for evaluation
    model_inputs["source_text"] = sources
    model_inputs["target_text"] = targets
    
    return model_inputs


def create_mt_datasets(
    data_config: DataConfig,
    eval_config: MTEvalConfig,
    tokenizer: PreTrainedTokenizerBase
) -> Tuple[Optional[Dataset], Optional[Dataset]]:
    """
    Create machine translation datasets.
    
    Args:
        data_config: Data configuration
        eval_config: MT evaluation configuration
        tokenizer: Tokenizer to use
    
    Returns:
        Tuple of (train_dataset, eval_dataset)
    """
    train_dataset = None
    eval_dataset = None
    
    # Load training dataset if specified
    if data_config.mt_dataset:
        train_dataset = load_mt_dataset(
            data_config.mt_dataset,
            data_config.source_lang,
            data_config.target_lang,
            subset=0,  # Don't subset before language filtering
            split=data_config.split
        )
        print(f"✅ Train dataset loaded: {len(train_dataset)} examples")
        train_dataset = prepare_mt_data(
            train_dataset,
            data_config.source_lang,
            data_config.target_lang,
            source_column=data_config.mt_source_column,
            target_column=data_config.mt_target_column
        )
        print(f"✅ Train dataset prepared: {len(train_dataset)} examples after language filtering")
        
        # Apply subset after language filtering
        if data_config.train_subset > 0:
            train_dataset = train_dataset.select(range(min(data_config.train_subset, len(train_dataset))))
            print(f"✅ Train dataset subset: {len(train_dataset)} examples")
        
        # Tokenize training data with prompt wrapping
        train_dataset = train_dataset.map(
            lambda examples: tokenize_mt_data(
                examples, tokenizer, data_config.max_seq_len,
                source_lang=data_config.source_lang,
                target_lang=data_config.target_lang,
                use_prompt_wrapping=True
            ),
            batched=True,
            remove_columns=train_dataset.column_names
        )
        print(f"✅ Train dataset tokenized: {len(train_dataset)} examples")
    
    # Load evaluation dataset if specified
    if eval_config.enabled and eval_config.eval_dataset:
        # Use evaluation-specific language settings or fall back to training settings
        eval_source_lang = eval_config.eval_source_lang or data_config.source_lang
        eval_target_lang = eval_config.eval_target_lang or data_config.target_lang
        
        try:
            # Try validation split first
            eval_dataset = load_mt_dataset(
                eval_config.eval_dataset,
                eval_source_lang,
                eval_target_lang,
                subset=0,  # Don't subset before language filtering
                split=data_config.eval_split
            )
        except Exception:
            # Fallback to train split if eval_split doesn't exist
            print(f"Warning: {data_config.eval_split} split not available for {eval_config.eval_dataset}, using train split for evaluation")
            eval_dataset = load_mt_dataset(
                eval_config.eval_dataset,
                eval_source_lang,
                eval_target_lang,
                subset=0,  # Don't subset before language filtering
                split="train"
            )
        # Use evaluation-specific column settings or fall back to training settings
        eval_source_column = eval_config.eval_source_column or data_config.mt_source_column
        eval_target_column = eval_config.eval_target_column or data_config.mt_target_column
        
        eval_dataset = prepare_mt_data(
            eval_dataset,
            eval_source_lang,
            eval_target_lang,
            source_column=eval_source_column,
            target_column=eval_target_column
        )
        print(f"✅ Eval dataset prepared: {len(eval_dataset)} examples after language filtering")
        
        # Apply subset after language filtering
        if eval_config.eval_subset > 0:
            eval_dataset = eval_dataset.select(range(min(eval_config.eval_subset, len(eval_dataset))))
            print(f"✅ Eval dataset subset: {len(eval_dataset)} examples")
        
        # For evaluation, we keep the text for metrics computation
        eval_dataset = eval_dataset.map(
            lambda examples: tokenize_mt_data(
                examples, tokenizer, eval_config.max_eval_length,
                source_lang=eval_source_lang,
                target_lang=eval_target_lang,
                use_prompt_wrapping=True
            ),
            batched=True,
            remove_columns=["source_lang", "target_lang"]
        )
        print(f"✅ Eval dataset tokenized: {len(eval_dataset)} examples")
        
        # Create data collator
        data_collator = DataCollatorForLanguageModeling(
        tokenizer=tokenizer,
        mlm=False,  # for causal LM, not masked LM
        )
    
    return train_dataset, eval_dataset, data_collator


def get_mt_tokenizer(model_name: str, source_lang: str, target_lang: str) -> PreTrainedTokenizerBase:
    """
    Get tokenizer for machine translation.
    
    Args:
        model_name: Model name
        source_lang: Source language
        target_lang: Target language
    
    Returns:
        Tokenizer
    """
    tokenizer = AutoTokenizer.from_pretrained(model_name, padding_side='right')
    tokenizer.add_special_tokens({"pad_token": "<|reserved_special_token_0|>"})
    tokenizer.padding_side = 'right' 
    # Don't add language tokens to avoid vocabulary issues
    # The model vocabulary should not be modified
    
    return tokenizer
