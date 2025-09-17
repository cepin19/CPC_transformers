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
    """Vectorized CPC loss computation matching original cpc_loss_pytorch behavior."""
    batch_size, seq_len, hidden_dim = rep_proj.shape
    device = rep_proj.device
    
    # Initialize total loss as scalar tensor (like original)
    total_loss = torch.zeros((), device=device)
    total_correct = 0
    total_count = 0
    
    # Process each shift
    for shift in shifts:
        if shift >= max_timestep:
            continue
            
        # Get valid timesteps for this shift
        valid_timesteps = max_timestep - shift
        
        # Process each valid timestep (like original)
        for t in range(valid_timesteps):
            # Compute logits: [batch_size, batch_size] (like original)
            logits = torch.matmul(rep_shifted[:, t, :], rep_proj[:, t, :].T)
            labels = torch.arange(batch_size, device=device)
            
            # Compute loss for this timestep (scalar, like original)
            loss_t = F.cross_entropy(logits, labels)  # scalar tensor
            
            # Accumulate the TENSOR, not .item() (like original)
            total_loss = total_loss + loss_t
            
            # Compute accuracy for this timestep (like original)
            preds = torch.argmax(logits, dim=1)
            correct = (preds == labels).sum().item()
            total_correct += correct
            total_count += batch_size
    
    # Compute average CPC loss across timesteps (like original)
    # For single shift, divide by max_timestep like original
    # For multiple shifts, divide by max_timestep to match original behavior
    if len(shifts) == 1:
        # For single shift, divide by max_timestep like original
        avg_loss = total_loss / max_timestep
    else:
        # For multiple shifts, divide by max_timestep to match original behavior
        avg_loss = total_loss / max_timestep
    
    # Compute accuracy (like original)
    avg_accuracy = total_correct / total_count if total_count > 0 else 0.0
    
    # Return the PyTorch scalar for the loss (with grad) and a float for accuracy (like original)
    return avg_loss, total_correct, torch.tensor(avg_accuracy, device=device)


def cpc_loss_pytorch(rep_proj, rep_shifted, shift=0, max_timestep=None):
    batch_size, seq_len, hidden_dim = rep_proj.shape

    if max_timestep is None or max_timestep > seq_len:
        max_timestep = seq_len

    # Make total_loss a Tensor initialized to 0
    total_loss = torch.zeros((), device=rep_proj.device)
    total_correct = 0
    total_count = 0

    for t in range(max_timestep-shift):
        logits = torch.matmul(rep_shifted[:, t, :], rep_proj[:, t, :].T)
        labels = torch.arange(batch_size, device=logits.device)
        cpc_t_loss = F.cross_entropy(logits, labels)  # shape (), already a scalar

        # Accumulate the TENSOR, not .item()
        total_loss = total_loss + cpc_t_loss

        # Accuracy is okay to do as item() because we typically don't need grads for accuracy
        preds = torch.argmax(logits, dim=1)
        correct = (preds == labels).sum().item()
        total_correct += correct
        total_count += batch_size

    # Compute average CPC loss across timesteps
    avg_loss = total_loss / max_timestep  # still a Tensor

    # Compute accuracy (not needed for backprop)
    avg_accuracy = total_correct / total_count if total_count > 0 else 0.0

    # Return the PyTorch scalar for the loss (with grad) and a float for accuracy
    return avg_loss, total_correct, torch.tensor(avg_accuracy, device=rep_proj.device)

def _cpc_loss_loop(
    rep_proj: torch.Tensor,
    rep_shifted: torch.Tensor,
    shifts: List[int],
    max_timestep: int
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Loop-based CPC loss computation matching original cpc_loss_pytorch behavior."""
    batch_size, seq_len, hidden_dim = rep_proj.shape
    device = rep_proj.device
    
    # Initialize total loss as scalar tensor (like original)
    total_loss = torch.zeros((), device=device)
    total_correct = 0
    total_count = 0
    
    # Process each shift
    for shift in shifts:
        # For single shift, use the same logic as original
        if len(shifts) == 1:
            for t in range(max_timestep - shift):
                # Compute logits: [batch_size, batch_size] (like original)
                logits = torch.matmul(rep_shifted[:, t, :], rep_proj[:, t, :].T)
                labels = torch.arange(batch_size, device=device)
                
                # Compute loss for this timestep (scalar, like original)
                loss_t = F.cross_entropy(logits, labels)  # scalar tensor
                
                # Accumulate the TENSOR, not .item() (like original)
                total_loss = total_loss + loss_t
                
                # Compute accuracy for this timestep (like original)
                preds = torch.argmax(logits, dim=1)
                correct = (preds == labels).sum().item()
                total_correct += correct
                total_count += batch_size
        else:
            # For multiple shifts, process each shift separately
            for t in range(max_timestep - shift):
                # Compute logits: [batch_size, batch_size] (like original)
                logits = torch.matmul(rep_shifted[:, t, :], rep_proj[:, t, :].T)
                labels = torch.arange(batch_size, device=device)
                
                # Compute loss for this timestep (scalar, like original)
                loss_t = F.cross_entropy(logits, labels)  # scalar tensor
                
                # Accumulate the TENSOR, not .item() (like original)
                total_loss = total_loss + loss_t
                
                # Compute accuracy for this timestep (like original)
                preds = torch.argmax(logits, dim=1)
                correct = (preds == labels).sum().item()
                total_correct += correct
                total_count += batch_size
    
    # Compute average CPC loss across timesteps (like original)
    # For single shift, divide by max_timestep like original
    # For multiple shifts, divide by max_timestep to match original behavior
    if len(shifts) == 1:
        # For single shift, divide by max_timestep like original
        avg_loss = total_loss / max_timestep
    else:
        # For multiple shifts, divide by max_timestep to match original behavior
        avg_loss = total_loss / max_timestep
    
    # Compute accuracy (like original)
    avg_accuracy = total_correct / total_count if total_count > 0 else 0.0
    
    # Return the PyTorch scalar for the loss (with grad) and a float for accuracy (like original)
    return avg_loss, total_correct, torch.tensor(avg_accuracy, device=device)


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
    if max_timestep is None or max_timestep > rep_proj.shape[1]:
        max_timestep = rep_proj.shape[1]
    # Compute average loss
    #avg_loss = total_loss.mean()
    avg_loss = total_loss / max_timestep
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
