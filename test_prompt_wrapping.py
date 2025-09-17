#!/usr/bin/env python3
"""Test prompt wrapping in dataset creation."""

from transformers import AutoTokenizer
from src.data.mt_dataset import tokenize_mt_data

def test_prompt_wrapping():
    """Test prompt wrapping in dataset creation."""
    
    # Create tokenizer
    tokenizer = AutoTokenizer.from_pretrained("distilgpt2")
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    
    # Test data
    examples = {
        "source": ["Ahoj světe", "Jak se máš?"],
        "target": ["Hello world", "How are you?"]
    }
    
    print("Testing prompt wrapping in dataset creation...")
    print(f"Source: {examples['source']}")
    print(f"Target: {examples['target']}")
    
    # Test with prompt wrapping
    print("\n=== WITH PROMPT WRAPPING ===")
    wrapped_result = tokenize_mt_data(
        examples, tokenizer, max_length=128,
        source_lang="cs", target_lang="en",
        use_prompt_wrapping=True
    )
    
    print(f"Input IDs shape: {len(wrapped_result['input_ids'][0])}")
    print(f"Attention mask shape: {len(wrapped_result['attention_mask'][0])}")
    
    # Decode to see the prompts
    for i in range(len(examples['source'])):
        input_text = tokenizer.decode(wrapped_result['input_ids'][i], skip_special_tokens=True)
        print(f"\nSample {i+1}:")
        print(f"  Input: {input_text}")
        print(f"  Source: {wrapped_result['source_text'][i]}")
        print(f"  Target: {wrapped_result['target_text'][i]}")
    
    # Test without prompt wrapping
    print("\n=== WITHOUT PROMPT WRAPPING ===")
    unwrapped_result = tokenize_mt_data(
        examples, tokenizer, max_length=128,
        source_lang="cs", target_lang="en",
        use_prompt_wrapping=False
    )
    
    print(f"Input IDs shape: {len(unwrapped_result['input_ids'][0])}")
    print(f"Attention mask shape: {len(unwrapped_result['attention_mask'][0])}")
    
    # Decode to see the original behavior
    for i in range(len(examples['source'])):
        input_text = tokenizer.decode(unwrapped_result['input_ids'][i], skip_special_tokens=True)
        print(f"\nSample {i+1}:")
        print(f"  Input: {input_text}")
        print(f"  Source: {unwrapped_result['source_text'][i]}")
        print(f"  Target: {unwrapped_result['target_text'][i]}")
    
    print("\n✅ Prompt wrapping test completed successfully!")

if __name__ == "__main__":
    test_prompt_wrapping()
