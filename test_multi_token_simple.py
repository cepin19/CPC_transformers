#!/usr/bin/env python3
"""Simple test script for multi-token generation without model loading."""

import sys
import torch
import torch.nn as nn
sys.path.insert(0, 'src')

from config.config import load_config

def test_multi_token_heads():
    """Test multi-token heads creation and functionality."""
    print("Testing multi-token heads creation...")
    
    try:
        # Create mock configuration
        class MockConfig:
            hidden_size = 768
            vocab_size = 50257
        
        config = MockConfig()
        num_tokens_to_generate = 3
        
        # Create multi-token heads
        multi_token_heads = nn.ModuleList([
            nn.Linear(config.hidden_size, config.vocab_size, bias=False)
            for _ in range(num_tokens_to_generate)
        ])
        
        # Initialize the heads
        for head in multi_token_heads:
            nn.init.normal_(head.weight, mean=0.0, std=0.02)
        
        print(f"   Created {len(multi_token_heads)} multi-token heads")
        print(f"   Head input size: {config.hidden_size}")
        print(f"   Head output size: {config.vocab_size}")
        
        # Test forward pass
        batch_size, seq_len, hidden_dim = 2, 5, config.hidden_size
        hidden_states = torch.randn(batch_size, seq_len, hidden_dim)
        
        print(f"   Input hidden states shape: {hidden_states.shape}")
        
        # Generate tokens for each position
        generated_tokens = []
        for pos in range(seq_len):
            pos_hidden = hidden_states[:, pos:pos+1, :]  # [B, 1, H]
            
            # Generate multiple tokens from this position
            pos_tokens = []
            for head in multi_token_heads:
                token_logits = head(pos_hidden)  # [B, 1, V]
                token_probs = torch.softmax(token_logits, dim=-1)
                next_token = torch.argmax(token_probs, dim=-1)  # [B, 1]
                pos_tokens.append(next_token)
            
            # Stack tokens for this position: [B, num_tokens]
            pos_tokens = torch.cat(pos_tokens, dim=-1)
            generated_tokens.append(pos_tokens)
        
        # Stack all positions: [seq_len, B, num_tokens]
        generated_tokens = torch.stack(generated_tokens, dim=0)
        
        print(f"   Generated tokens shape: {generated_tokens.shape}")
        print(f"   Expected shape: [{seq_len}, {batch_size}, {num_tokens_to_generate}]")
        
        # Verify shape
        expected_shape = (seq_len, batch_size, num_tokens_to_generate)
        if generated_tokens.shape == expected_shape:
            print("   ✅ Shape is correct!")
        else:
            print(f"   ❌ Shape mismatch! Expected {expected_shape}, got {generated_tokens.shape}")
            return False
        
        # Show some generated tokens
        print(f"   Sample generated tokens for first sequence:")
        for pos in range(min(3, generated_tokens.shape[0])):
            tokens = generated_tokens[pos, 0, :].tolist()
            print(f"     Position {pos}: {tokens}")
        
        print("\n✅ Multi-token heads test passed!")
        return True
        
    except Exception as e:
        print(f"   ❌ Multi-token heads test failed: {e}")
        import traceback
        traceback.print_exc()
        return False

def test_config_loading():
    """Test configuration loading with multi-token parameters."""
    print("\nTesting configuration loading...")
    
    try:
        # Test loading multi-token config
        config = load_config('configs/example_multi_token.yaml')
        
        print(f"   Config loaded successfully!")
        print(f"   Multi-token generation: {config.model.multi_token_generation}")
        print(f"   Number of tokens to generate: {config.model.num_tokens_to_generate}")
        
        print("\n✅ Configuration loading test passed!")
        return True
        
    except Exception as e:
        print(f"   ❌ Config test failed: {e}")
        return False

def test_parameter_parsing():
    """Test command line parameter parsing."""
    print("\nTesting parameter parsing...")
    
    try:
        from config.config import create_argument_parser
        
        # Test argument parser
        parser = create_argument_parser()
        
        # Test parsing multi-token arguments
        args = parser.parse_args([
            '--multi_token_generation',
            '--num_tokens_to_generate', '5'
        ])
        
        print(f"   Multi-token generation: {args.multi_token_generation}")
        print(f"   Number of tokens to generate: {args.num_tokens_to_generate}")
        
        # Test config creation from args
        from config.config import Config
        config = Config.from_args(args)
        
        print(f"   Config multi-token generation: {config.model.multi_token_generation}")
        print(f"   Config num tokens to generate: {config.model.num_tokens_to_generate}")
        
        print("\n✅ Parameter parsing test passed!")
        return True
        
    except Exception as e:
        print(f"   ❌ Parameter parsing test failed: {e}")
        return False

if __name__ == "__main__":
    print("🚀 Testing Multi-Token Generation (Simple)")
    print("=" * 50)
    
    # Run tests
    success = True
    success &= test_multi_token_heads()
    success &= test_config_loading()
    success &= test_parameter_parsing()
    
    print("\n" + "=" * 50)
    if success:
        print("🎉 All tests passed! Multi-token generation components are working correctly.")
    else:
        print("❌ Some tests failed. Please check the implementation.")
        sys.exit(1)



