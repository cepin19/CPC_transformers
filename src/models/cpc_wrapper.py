"""CPC wrapper for any causal LM model."""

import torch
from torch import nn
from transformers import AutoModelForCausalLM
from transformers.modeling_outputs import CausalLMOutputWithPast
from .cpc_loss import cpc_loss_scalar


class CPCWrapper(nn.Module):
    """
    A wrapper that adds CPC capabilities to any causal LM model.
    """
    
    supports_report_metrics: bool = True
    
    def __init__(
        self,
        base_model,
        cpc_shift: int = 1,
        cpc_max_timestep: int = None,
        cpc_alpha: float = 0.1,
        run_cpc: bool = True,
        cpc_multiple_shifts: list = None,
        cpc_vectorized: bool = True,
        cpc_per_timestep_output: bool = False,
    ):
        super().__init__()
        
        self.base_model = base_model
        self.cpc_shift = cpc_shift
        self.cpc_max_timestep = cpc_max_timestep
        self.cpc_alpha = cpc_alpha
        self.run_cpc = run_cpc
        self.cpc_multiple_shifts = cpc_multiple_shifts if cpc_multiple_shifts is not None else [cpc_shift]
        self.cpc_vectorized = cpc_vectorized
        self.cpc_per_timestep_output = cpc_per_timestep_output
        
        # Get hidden size from the base model
        if hasattr(base_model.config, 'hidden_size'):
            hidden_size = base_model.config.hidden_size
        elif hasattr(base_model.config, 'd_model'):
            hidden_size = base_model.config.d_model
        else:
            # Fallback: try to get it from the first layer
            hidden_size = base_model.config.n_embd if hasattr(base_model.config, 'n_embd') else 768
        
        # Create CPC projection layer
        self.cpc_projection = nn.Linear(hidden_size, hidden_size)
        
        # Create frozen model for CPC (copy of base model)
        self.frozen_model = None
        if run_cpc:
            # Create a frozen copy of the base model
            self.frozen_model = AutoModelForCausalLM.from_pretrained(
                base_model.config.name_or_path if hasattr(base_model.config, 'name_or_path') else 'gpt2'
            )
            for param in self.frozen_model.parameters():
                param.requires_grad = False
            self.frozen_model.eval()
    
    def forward(
        self,
        input_ids=None,
        attention_mask=None,
        position_ids=None,
        past_key_values=None,
        inputs_embeds=None,
        labels=None,
        use_cache=None,
        output_attentions=None,
        output_hidden_states=None,
        return_dict=None,
        **kwargs
    ) -> CausalLMOutputWithPast:
        """Forward pass with CPC loss computation."""
        
        # Set return_dict to True to get hidden states
        if return_dict is None:
            return_dict = True
        
        # Forward pass through base model
        outputs = self.base_model(
            input_ids=input_ids,
            attention_mask=attention_mask,
            position_ids=position_ids,
            past_key_values=past_key_values,
            inputs_embeds=inputs_embeds,
            labels=labels,
            use_cache=use_cache,
            output_attentions=output_attentions,
            output_hidden_states=True,  # Always get hidden states for CPC
            return_dict=return_dict,
            **kwargs,
        )
        
        # Get frozen model outputs if available
        if self.frozen_model:
            with torch.no_grad():
                outputs_frozen = self.frozen_model(
                    input_ids=input_ids,
                    attention_mask=attention_mask,
                    position_ids=position_ids,
                    past_key_values=past_key_values,
                    inputs_embeds=inputs_embeds,
                    labels=labels,
                    use_cache=use_cache,
                    output_attentions=output_attentions,
                    output_hidden_states=True,
                    return_dict=True,
                    **kwargs,
                )
        else:
            outputs_frozen = outputs
        
        # Get cross-entropy loss
        ce_loss = outputs.loss
        
        # Get final hidden states
        hidden_states = None
        if outputs.hidden_states is not None:
            hidden_states = outputs.hidden_states[-1]  # final layer's hidden states
        
        hidden_states_frozen = outputs_frozen.hidden_states[-1]
        
        # Initialize CPC loss and accuracy
        cpc_loss_val = torch.tensor(0.0, device=ce_loss.device if ce_loss is not None else "cpu", requires_grad=True)
        cpc_acc = torch.tensor(0.0, device=cpc_loss_val.device)
        
        # Compute CPC loss if enabled
        if self.run_cpc and hidden_states is not None and hidden_states.size(1) > 1:
            # Project final hidden states for CPC
            rep_proj = self.cpc_projection(hidden_states)  # [B, T, H]
            
            # Create rep_shifted = shift the original hidden states by e.g. 1 position
            rep_shifted = torch.roll(hidden_states_frozen, shifts=-self.cpc_shift, dims=1)
            
            # Compute CPC using scalar output
            cpc_loss_val, cpc_acc = cpc_loss_scalar(
                rep_proj, rep_shifted,
                shift=self.cpc_shift,
                max_timestep=self.cpc_max_timestep,
                multiple_shifts=self.cpc_multiple_shifts,
                vectorized=self.cpc_vectorized
            )
        
        # Combine the CE loss and the CPC loss
        if ce_loss is not None:
            total_loss = ce_loss + self.cpc_alpha * cpc_loss_val
        else:
            total_loss = self.cpc_alpha * cpc_loss_val
        
        # Report metrics (this will be handled by the MultiTaskModuleMixin)
        if hasattr(self, 'report_metrics'):
            # Only report valid numeric values
            metrics = {}
            if ce_loss is not None:
                metrics['loss_ce'] = ce_loss
            metrics['loss_cpc'] = cpc_loss_val
            metrics['acc_cpc'] = cpc_acc
            self.report_metrics(**metrics)
        
        # Return final combined loss in a standard output
        return CausalLMOutputWithPast(
            loss=total_loss,
            logits=outputs.logits,
            past_key_values=outputs.past_key_values,
            hidden_states=outputs.hidden_states,
            attentions=outputs.attentions,
        )
    
    def generate(self, *args, **kwargs):
        """Delegate generation to base model."""
        return self.base_model.generate(*args, **kwargs)
    
    def get_input_embeddings(self):
        """Delegate to base model."""
        return self.base_model.get_input_embeddings()
    
    def set_input_embeddings(self, value):
        """Delegate to base model."""
        self.base_model.set_input_embeddings(value)
    
    def get_output_embeddings(self):
        """Delegate to base model."""
        return self.base_model.get_output_embeddings()
    
    def set_output_embeddings(self, value):
        """Delegate to base model."""
        self.base_model.set_output_embeddings(value)
    
    def tie_weights(self):
        """Delegate to base model."""
        self.base_model.tie_weights()
    
    def resize_token_embeddings(self, new_num_tokens):
        """Delegate to base model."""
        return self.base_model.resize_token_embeddings(new_num_tokens)
    
    def prepare_inputs_for_generation(self, *args, **kwargs):
        """Delegate to base model."""
        return self.base_model.prepare_inputs_for_generation(*args, **kwargs)
    
    def _reorder_cache(self, *args, **kwargs):
        """Delegate to base model."""
        return self.base_model._reorder_cache(*args, **kwargs)
    
    @property
    def config(self):
        """Delegate to base model."""
        return self.base_model.config
    
    @property
    def device(self):
        """Delegate to base model."""
        return self.base_model.device
    
    def to(self, *args, **kwargs):
        """Move both base model and wrapper to device."""
        self.base_model = self.base_model.to(*args, **kwargs)
        if self.frozen_model:
            self.frozen_model = self.frozen_model.to(*args, **kwargs)
        return super().to(*args, **kwargs)
    
    def train(self, mode=True):
        """Set training mode for both base model and wrapper."""
        self.base_model.train(mode)
        if self.frozen_model:
            self.frozen_model.eval()  # Keep frozen model in eval mode
        return super().train(mode)
    
    def save_pretrained(self, save_directory, **kwargs):
        """Save the model, handling shared weights properly."""
        import os
        import torch
        from transformers import PreTrainedModel
        
        # Create directory if it doesn't exist
        os.makedirs(save_directory, exist_ok=True)
        
        # Get state dict
        state_dict = self.state_dict()
        
        # Remove frozen model weights to avoid duplication
        # Keep only the base model weights and CPC-specific weights
        filtered_state_dict = {}
        for key, value in state_dict.items():
            if not key.startswith('frozen_model.'):
                filtered_state_dict[key] = value
        
        # Save the filtered state dict
        torch.save(filtered_state_dict, os.path.join(save_directory, "pytorch_model.bin"))
        
        # Save config
        self.config.save_pretrained(save_directory)
        
        # Save tokenizer if available
        if hasattr(self, 'tokenizer') and self.tokenizer is not None:
            self.tokenizer.save_pretrained(save_directory)
        
        print(f"Model saved to {save_directory}")
    
    def eval(self):
        """Set evaluation mode for both base model and wrapper."""
        self.base_model.eval()
        if self.frozen_model:
            self.frozen_model.eval()
        return super().eval()
