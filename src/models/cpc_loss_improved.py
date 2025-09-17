"""Improved Contrastive Predictive Coding loss implementation with JAX-inspired features."""

import torch
import torch.nn.functional as F
from typing import List, Tuple, Optional, Union


def cpc_loss_improved(
    rep_proj: torch.Tensor,
    rep_shifted: torch.Tensor,
    shift: int = 1,
    max_timestep: Optional[int] = None,
    multiple_shifts: Optional[List[int]] = None,
    vectorized: bool = True
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    Improved CPC loss function with JAX-inspired features.
    
    Args:
        rep_proj: Projected representations [batch_size, seq_len, hidden_dim]
        rep_shifted: Shifted representations [batch_size, seq_len, hidden_dim]
        shift: Number of positions to shift (used if multiple_shifts is None)
        max_timestep: Maximum timestep to consider (None for all available)
        multiple_shifts: List of shifts to use simultaneously
        vectorized: Whether to use vectorized computation
    
    Returns:
        total_loss: Total CPC loss [batch_size, seq_len] or scalar if vectorized
        total_correct: Total correct predictions [batch_size, seq_len] or scalar if vectorized
        avg_accuracy: Average accuracy across all timesteps
    """
    batch_size, seq_len, hidden_dim = rep_proj.shape
    
    if max_timestep is None:
        max_timestep = seq_len
    else:
        max_timestep = min(max_timestep, seq_len)
    
    if multiple_shifts is None:
        multiple_shifts = [shift]
    
    if vectorized:
        return _cpc_loss_vectorized(rep_proj, rep_shifted, multiple_shifts, max_timestep)
    else:
        return _cpc_loss_loop(rep_proj, rep_shifted, multiple_shifts, max_timestep)


def _cpc_loss_vectorized(
    rep_proj: torch.Tensor,
    rep_shifted: torch.Tensor,
    shifts: List[int],
    max_timestep: int
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Vectorized CPC loss computation."""
    batch_size, seq_len, hidden_dim = rep_proj.shape
    device = rep_proj.device
    
    # Initialize outputs
    total_loss = torch.zeros(batch_size, max_timestep, device=device)
    total_correct = torch.zeros(batch_size, max_timestep, device=device, dtype=torch.int32)
    
    # Process each shift
    for shift in shifts:
        if shift >= max_timestep:
            continue
            
        # Get valid timesteps for this shift
        valid_timesteps = max_timestep - shift
        
        # Extract representations for valid timesteps
        rep_proj_shifted = rep_shifted[:, :valid_timesteps, :]  # [B, T-shift, H]
        rep_proj_current = rep_proj[:, shift:shift+valid_timesteps, :]  # [B, T-shift, H]
        
        # Vectorized similarity computation
        # rep_proj_shifted: [B, T-shift, H], rep_proj_current: [B, T-shift, H]
        # We want to compute similarity between each timestep's shifted and current representations
        logits = torch.bmm(
            rep_proj_shifted,  # [B, T-shift, H]
            rep_proj_current.transpose(1, 2)  # [B, H, T-shift]
        )  # [B, T-shift, T-shift]
        
        # For each timestep, we want the diagonal (same batch element)
        # Extract diagonal elements: [B, T-shift]
        diag_indices = torch.arange(valid_timesteps, device=device)
        logits_diag = logits[:, diag_indices, diag_indices]  # [B, T-shift]
        
        # Compute log_softmax for each timestep
        log_softmax = F.log_softmax(logits, dim=-1)  # [B, T-shift, T-shift]
        log_softmax_diag = log_softmax[:, diag_indices, diag_indices]  # [B, T-shift]
        
        # Compute accuracy
        pred = torch.argmax(logits, dim=-1)  # [B, T-shift]
        correct = (pred == diag_indices.unsqueeze(0)).int()  # [B, T-shift]
        
        # Accumulate losses and correct predictions
        total_loss[:, shift:shift+valid_timesteps] += log_softmax_diag
        total_correct[:, shift:shift+valid_timesteps] += correct
    
    # Average over shifts
    num_shifts = len([s for s in shifts if s < max_timestep])
    if num_shifts > 0:
        total_loss = total_loss / num_shifts
        total_correct = total_correct / num_shifts
    
    # Compute average accuracy
    avg_accuracy = total_correct.mean()
    
    return total_loss, total_correct, avg_accuracy


def _cpc_loss_loop(
    rep_proj: torch.Tensor,
    rep_shifted: torch.Tensor,
    shifts: List[int],
    max_timestep: int
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Loop-based CPC loss computation (similar to JAX implementation)."""
    batch_size, seq_len, hidden_dim = rep_proj.shape
    device = rep_proj.device
    
    # Initialize outputs
    total_loss = torch.zeros(batch_size, max_timestep, device=device)
    total_correct = torch.zeros(batch_size, max_timestep, device=device, dtype=torch.int32)
    
    # Process each timestep
    for t in range(max_timestep):
        timestep_loss = torch.zeros(batch_size, device=device)
        timestep_correct = torch.zeros(batch_size, device=device, dtype=torch.int32)
        
        # Process each shift for this timestep
        valid_shifts = [s for s in shifts if t + s < seq_len]
        
        for shift in valid_shifts:
            # Get representations for this timestep and shift
            w_c = rep_proj[:, t, :]  # [B, H]
            z_t_shift = rep_shifted[:, t + shift, :]  # [B, H]
            
            # Compute similarity matrix
            z_w_c = torch.mm(z_t_shift, w_c.T)  # [B, B]
            
            # Compute log_softmax (like JAX implementation)
            log_softmax = F.log_softmax(z_w_c, dim=0)  # [B, B]
            
            # Extract diagonal elements (positive examples)
            diag_log_softmax = torch.diag(log_softmax)  # [B]
            
            # Compute accuracy
            pred = torch.argmax(z_w_c, dim=0)  # [B]
            correct = (pred == torch.arange(batch_size, device=device)).int()  # [B]
            
            # Accumulate
            timestep_loss += diag_log_softmax
            timestep_correct += correct
        
        # Average over shifts for this timestep
        if valid_shifts:
            timestep_loss = timestep_loss / len(valid_shifts)
            timestep_correct = timestep_correct / len(valid_shifts)
        
        total_loss[:, t] = timestep_loss
        total_correct[:, t] = timestep_correct
    
    # Compute average accuracy
    avg_accuracy = total_correct.mean()
    
    return total_loss, total_correct, avg_accuracy


def cpc_loss_scalar(
    rep_proj: torch.Tensor,
    rep_shifted: torch.Tensor,
    shift: int = 1,
    max_timestep: Optional[int] = None,
    multiple_shifts: Optional[List[int]] = None,
    vectorized: bool = True
) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    CPC loss that returns scalar values (compatible with existing code).
    
    Returns:
        avg_loss: Average CPC loss across all timesteps
        avg_accuracy: Average accuracy across all timesteps
    """
    total_loss, total_correct, avg_accuracy = cpc_loss_improved(
        rep_proj, rep_shifted, shift, max_timestep, multiple_shifts, vectorized
    )
    
    # Compute average loss
    avg_loss = total_loss.mean()
    
    return avg_loss, avg_accuracy


def cpc_loss_per_timestep(
    rep_proj: torch.Tensor,
    rep_shifted: torch.Tensor,
    shift: int = 1,
    max_timestep: Optional[int] = None,
    multiple_shifts: Optional[List[int]] = None,
    vectorized: bool = True
) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    CPC loss that returns per-timestep values (like JAX implementation).
    
    Returns:
        total_loss: CPC loss per timestep [batch_size, max_timestep]
        total_correct: Correct predictions per timestep [batch_size, max_timestep]
    """
    total_loss, total_correct, _ = cpc_loss_improved(
        rep_proj, rep_shifted, shift, max_timestep, multiple_shifts, vectorized
    )
    
    return total_loss, total_correct


# Backward compatibility
def cpc_loss_pytorch(rep_proj, rep_shifted, shift=0, max_timestep=None):
    """Backward compatible wrapper for existing code."""
    return cpc_loss_scalar(rep_proj, rep_shifted, shift, max_timestep, vectorized=True)
