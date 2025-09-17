#!/usr/bin/env python3
"""Test that metrics are properly handled when ce_loss is None."""

import torch
from transformers import AutoTokenizer, AutoModelForCausalLM
from src.models.cpc_wrapper import CPCWrapper

def test_metrics_none():
    """Test that CPC wrapper handles None ce_loss correctly."""
    
    # Create tokenizer and base model
    tokenizer = AutoTokenizer.from_pretrained("distilgpt2")
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    
    base_model = AutoModelForCausalLM.from_pretrained("distilgpt2")
    
    # Create CPC wrapper
    cpc_model = CPCWrapper(
        base_model=base_model,
        cpc_shift=1,
        cpc_alpha=0.1,
        run_cpc=True
    )
    
    # Mock the report_metrics method to capture what's being reported
    reported_metrics = []
    
    def mock_report_metrics(**kwargs):
        reported_metrics.append(kwargs)
        print(f"Reported metrics: {kwargs}")
    
    cpc_model.report_metrics = mock_report_metrics
    
    # Test without labels (ce_loss will be None)
    print("Testing without labels (ce_loss should be None)...")
    input_ids = torch.tensor([[1, 2, 3, 4, 5]])
    attention_mask = torch.tensor([[1, 1, 1, 1, 1]])
    # No labels provided
    
    with torch.no_grad():
        outputs = cpc_model(
            input_ids=input_ids,
            attention_mask=attention_mask
            # No labels
        )
    
    print(f"Output loss: {outputs.loss}")
    print(f"Number of metric reports: {len(reported_metrics)}")
    
    # Check that all reported metrics are valid and no loss_ce is reported
    for i, metrics in enumerate(reported_metrics):
        print(f"Report {i+1}: {metrics}")
        if 'loss_ce' in metrics:
            print(f"❌ ERROR: loss_ce should not be reported when ce_loss is None!")
            return False
        for key, value in metrics.items():
            if value is None:
                print(f"❌ ERROR: {key} is None!")
                return False
            if not isinstance(value, (int, float, torch.Tensor)):
                print(f"❌ ERROR: {key} is not numeric: {type(value)}")
                return False
    
    print("✅ All metrics are valid and no loss_ce reported when ce_loss is None!")
    return True

if __name__ == "__main__":
    test_metrics_none()
