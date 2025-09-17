#!/usr/bin/env python3
"""Test script to verify CPC loss functions behave the same as original."""

import sys
import torch
sys.path.insert(0, 'src')

from models.cpc_loss import cpc_loss_pytorch, cpc_loss_improved, _cpc_loss_loop, _cpc_loss_vectorized

def test_cpc_behavior_consistency():
    """Test that all CPC loss functions behave consistently."""
    print("Testing CPC loss behavior consistency...")
    
    # Create test data
    batch_size, seq_len, hidden_dim = 4, 8, 16
    rep_proj = torch.randn(batch_size, seq_len, hidden_dim)
    rep_shifted = torch.randn(batch_size, seq_len, hidden_dim)
    shift = 1
    max_timestep = 6
    
    print(f"   Test data shape: {rep_proj.shape}")
    print(f"   Shift: {shift}, Max timestep: {max_timestep}")
    
    try:
        # Test original implementation
        print("\n   Testing original cpc_loss_pytorch...")
        loss_orig, correct_orig, acc_orig = cpc_loss_pytorch(rep_proj, rep_shifted, shift, max_timestep)
        print(f"     Loss: {loss_orig.item():.6f} (shape: {loss_orig.shape})")
        print(f"     Correct: {correct_orig} (type: {type(correct_orig)})")
        print(f"     Accuracy: {acc_orig.item():.6f} (shape: {acc_orig.shape})")
        
        # Test improved implementation (vectorized=False)
        print("\n   Testing improved cpc_loss_improved (vectorized=False)...")
        loss_imp_loop, correct_imp_loop, acc_imp_loop = cpc_loss_improved(
            rep_proj, rep_shifted, shift, max_timestep, vectorized=False
        )
        print(f"     Loss: {loss_imp_loop.item():.6f} (shape: {loss_imp_loop.shape})")
        print(f"     Correct: {correct_imp_loop} (type: {type(correct_imp_loop)})")
        print(f"     Accuracy: {acc_imp_loop.item():.6f} (shape: {acc_imp_loop.shape})")
        
        # Test improved implementation (vectorized=True)
        print("\n   Testing improved cpc_loss_improved (vectorized=True)...")
        loss_imp_vec, correct_imp_vec, acc_imp_vec = cpc_loss_improved(
            rep_proj, rep_shifted, shift, max_timestep, vectorized=True
        )
        print(f"     Loss: {loss_imp_vec.item():.6f} (shape: {loss_imp_vec.shape})")
        print(f"     Correct: {correct_imp_vec} (type: {type(correct_imp_vec)})")
        print(f"     Accuracy: {acc_imp_vec.item():.6f} (shape: {acc_imp_vec.shape})")
        
        # Test individual functions
        print("\n   Testing _cpc_loss_loop...")
        loss_loop, correct_loop, acc_loop = _cpc_loss_loop(
            rep_proj, rep_shifted, [shift], max_timestep
        )
        print(f"     Loss: {loss_loop.item():.6f} (shape: {loss_loop.shape})")
        print(f"     Correct: {correct_loop} (type: {type(correct_loop)})")
        print(f"     Accuracy: {acc_loop.item():.6f} (shape: {acc_loop.shape})")
        
        print("\n   Testing _cpc_loss_vectorized...")
        loss_vec, correct_vec, acc_vec = _cpc_loss_vectorized(
            rep_proj, rep_shifted, [shift], max_timestep
        )
        print(f"     Loss: {loss_vec.item():.6f} (shape: {loss_vec.shape})")
        print(f"     Correct: {correct_vec} (type: {type(correct_vec)})")
        print(f"     Accuracy: {acc_vec.item():.6f} (shape: {acc_vec.shape})")
        
        # Check consistency
        print("\n   Checking consistency...")
        
        # Check loss values (should be very close)
        loss_diff_loop = abs(loss_orig.item() - loss_imp_loop.item())
        loss_diff_vec = abs(loss_orig.item() - loss_imp_vec.item())
        loss_diff_loop_direct = abs(loss_orig.item() - loss_loop.item())
        loss_diff_vec_direct = abs(loss_orig.item() - loss_vec.item())
        
        print(f"     Loss difference (orig vs improved loop): {loss_diff_loop:.8f}")
        print(f"     Loss difference (orig vs improved vec): {loss_diff_vec:.8f}")
        print(f"     Loss difference (orig vs direct loop): {loss_diff_loop_direct:.8f}")
        print(f"     Loss difference (orig vs direct vec): {loss_diff_vec_direct:.8f}")
        
        # Check accuracy values
        acc_diff_loop = abs(acc_orig.item() - acc_imp_loop.item())
        acc_diff_vec = abs(acc_orig.item() - acc_imp_vec.item())
        
        print(f"     Accuracy difference (orig vs improved loop): {acc_diff_loop:.8f}")
        print(f"     Accuracy difference (orig vs improved vec): {acc_diff_vec:.8f}")
        
        # Check correct counts
        correct_diff_loop = abs(correct_orig - correct_imp_loop)
        correct_diff_vec = abs(correct_orig - correct_imp_vec)
        
        print(f"     Correct difference (orig vs improved loop): {correct_diff_loop}")
        print(f"     Correct difference (orig vs improved vec): {correct_diff_vec}")
        
        # Check shapes
        print(f"     Loss shapes - orig: {loss_orig.shape}, loop: {loss_imp_loop.shape}, vec: {loss_imp_vec.shape}")
        print(f"     Accuracy shapes - orig: {acc_orig.shape}, loop: {acc_imp_loop.shape}, vec: {acc_imp_vec.shape}")
        
        # Determine if tests passed
        tolerance = 1e-6
        loss_consistent = (loss_diff_loop < tolerance and loss_diff_vec < tolerance and 
                          loss_diff_loop_direct < tolerance and loss_diff_vec_direct < tolerance)
        acc_consistent = (acc_diff_loop < tolerance and acc_diff_vec < tolerance)
        correct_consistent = (correct_diff_loop == 0 and correct_diff_vec == 0)
        
        if loss_consistent and acc_consistent and correct_consistent:
            print("\n   ✅ All functions behave consistently!")
            return True
        else:
            print("\n   ❌ Functions show inconsistencies!")
            return False
            
    except Exception as e:
        print(f"   ❌ Test failed with error: {e}")
        import traceback
        traceback.print_exc()
        return False

def test_multiple_shifts():
    """Test multiple shifts functionality."""
    print("\nTesting multiple shifts functionality...")
    
    # Create test data
    batch_size, seq_len, hidden_dim = 3, 6, 12
    rep_proj = torch.randn(batch_size, seq_len, hidden_dim)
    rep_shifted = torch.randn(batch_size, seq_len, hidden_dim)
    multiple_shifts = [1, 2]
    max_timestep = 4
    
    print(f"   Test data shape: {rep_proj.shape}")
    print(f"   Multiple shifts: {multiple_shifts}, Max timestep: {max_timestep}")
    
    try:
        # Test loop version
        print("\n   Testing _cpc_loss_loop with multiple shifts...")
        loss_loop, correct_loop, acc_loop = _cpc_loss_loop(
            rep_proj, rep_shifted, multiple_shifts, max_timestep
        )
        print(f"     Loss: {loss_loop.item():.6f}")
        print(f"     Correct: {correct_loop}")
        print(f"     Accuracy: {acc_loop.item():.6f}")
        
        # Test vectorized version
        print("\n   Testing _cpc_loss_vectorized with multiple shifts...")
        loss_vec, correct_vec, acc_vec = _cpc_loss_vectorized(
            rep_proj, rep_shifted, multiple_shifts, max_timestep
        )
        print(f"     Loss: {loss_vec.item():.6f}")
        print(f"     Correct: {correct_vec}")
        print(f"     Accuracy: {acc_vec.item():.6f}")
        
        # Check consistency
        loss_diff = abs(loss_loop.item() - loss_vec.item())
        acc_diff = abs(acc_loop.item() - acc_vec.item())
        correct_diff = abs(correct_loop - correct_vec)
        
        print(f"     Loss difference: {loss_diff:.8f}")
        print(f"     Accuracy difference: {acc_diff:.8f}")
        print(f"     Correct difference: {correct_diff}")
        
        if loss_diff < 1e-6 and acc_diff < 1e-6 and correct_diff == 0:
            print("   ✅ Multiple shifts work consistently!")
            return True
        else:
            print("   ❌ Multiple shifts show inconsistencies!")
            return False
            
    except Exception as e:
        print(f"   ❌ Multiple shifts test failed: {e}")
        return False

if __name__ == "__main__":
    print("🚀 Testing CPC Loss Behavior Consistency")
    print("=" * 60)
    
    # Run tests
    success = True
    success &= test_cpc_behavior_consistency()
    success &= test_multiple_shifts()
    
    print("\n" + "=" * 60)
    if success:
        print("🎉 All tests passed! CPC loss functions behave consistently.")
    else:
        print("❌ Some tests failed. Please check the implementation.")
        sys.exit(1)

