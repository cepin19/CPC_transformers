"""Contrastive Predictive Coding loss implementation."""

import torch
import torch.nn.functional as F


def cpc_loss_pytorch(rep_proj, rep_shifted, shift=0, max_timestep=None):
    """
    Compute Contrastive Predictive Coding loss.
    
    Args:
        rep_proj: Projected representations [batch_size, seq_len, hidden_dim]
        rep_shifted: Shifted representations [batch_size, seq_len, hidden_dim]
        shift: Number of positions to shift
        max_timestep: Maximum timestep to consider (None for all)
    
    Returns:
        avg_loss: Average CPC loss across timesteps
        avg_accuracy: Average accuracy across timesteps
    """
    batch_size, seq_len, hidden_dim = rep_proj.shape

    if max_timestep is None or max_timestep > seq_len:
        max_timestep = seq_len

    # Make total_loss a Tensor initialized to 0
    total_loss = torch.zeros((), device=rep_proj.device)
    total_correct = 0
    total_count = 0

    for t in range(max_timestep - shift):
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
    if max_timestep > 0:
        avg_loss = total_loss / max_timestep  # still a Tensor
    else:
        avg_loss = torch.tensor(0.0, device=rep_proj.device, requires_grad=True)

    # Compute accuracy (not needed for backprop)
    avg_accuracy = total_correct / total_count if total_count > 0 else 0.0

    # Return the PyTorch scalar for the loss (with grad) and a float for accuracy
    return avg_loss, torch.tensor(avg_accuracy, device=rep_proj.device)

