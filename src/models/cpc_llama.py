"""LLaMA model with Contrastive Predictive Coding."""

import torch
from torch import nn
from transformers import LlamaForCausalLM, LlamaConfig
from transformers.modeling_outputs import CausalLMOutputWithPast

from .cpc_loss import cpc_loss_pytorch, cpc_loss_improved, cpc_loss_scalar, cpc_loss_per_timestep
#from .cpc_loss_orig import cpc_loss_scalar
class LlamaForCausalLMwithCPC(LlamaForCausalLM):
    """
    A modification of LlamaForCausalLM that adds CPC loss on the final hidden states
    to the standard CE (causal LM) loss. We combine them as:
       total_loss = ce_loss + cpc_alpha * cpc_loss
    """
    supports_report_metrics: bool = True

    def __init__(
        self,
        config: LlamaConfig,
        cpc_shift: int = 1,
        cpc_max_timestep: int = None,
        cpc_alpha: float = 0.1,
        run_cpc: bool = True,
        freeze_base: bool = False,
        frozen_model=None,
        # New improved CPC parameters
        cpc_multiple_shifts: list = None,
        cpc_vectorized: bool = True,
        cpc_per_timestep_output: bool = False,
        # Multi-token generation parameters
        multi_token_generation: bool = False,
        num_tokens_to_generate: int = 1
    ):
        super().__init__(config)
        self.cpc_projection = nn.Linear(config.hidden_size, config.hidden_size, bias=False)
        self.cpc_shift = cpc_shift
        self.cpc_max_timestep = cpc_max_timestep
        self.cpc_alpha = cpc_alpha
        self.run_cpc = run_cpc
        self.frozen_model = frozen_model
        
        # New improved CPC parameters
        self.cpc_multiple_shifts = cpc_multiple_shifts if cpc_multiple_shifts is not None else [cpc_shift]
        self.cpc_vectorized = cpc_vectorized
        self.cpc_per_timestep_output = cpc_per_timestep_output
        
        # Multi-token generation parameters
        self.multi_token_generation = multi_token_generation
        self.num_tokens_to_generate = num_tokens_to_generate
        
        # Create multiple output heads for multi-token generation
        if self.multi_token_generation and self.num_tokens_to_generate > 1:
            self.multi_token_heads = nn.ModuleList([
                nn.Linear(config.hidden_size, config.vocab_size, bias=False)
                for _ in range(self.num_tokens_to_generate)
            ])
            # Initialize the additional heads
            for head in self.multi_token_heads:
                nn.init.normal_(head.weight, mean=0.0, std=0.02)
        else:
            self.multi_token_heads = None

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
        """
        Forward pass with CPC loss computation.
        """
        outputs = super().forward(
            input_ids=input_ids,
            attention_mask=attention_mask,
            position_ids=position_ids,
            past_key_values=past_key_values,
            inputs_embeds=inputs_embeds,
            labels=labels,  # passing labels triggers the normal CE loss
            use_cache=use_cache,
            output_attentions=output_attentions,
            output_hidden_states=True,  # We need final hidden states for CPC
            return_dict=True,
            **kwargs,
        )

        # Get frozen model outputs if available
        if self.frozen_model:
            with torch.no_grad():
                outputs_frozen = self.frozen_model.forward(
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
        
        # Multi-token generation: generate additional tokens using separate heads
        multi_token_logits = None
        if self.multi_token_generation and self.multi_token_heads is not None and hidden_states is not None:
            # Generate logits for multiple future tokens
            multi_token_logits = []
            for i, head in enumerate(self.multi_token_heads):
                # Each head predicts the token at position i+1
                token_logits = head(hidden_states)  # [B, T, V]
                multi_token_logits.append(token_logits)
            
            # Stack all token predictions: [num_tokens, B, T, V]
            multi_token_logits = torch.stack(multi_token_logits, dim=0)

        # Initialize CPC loss and accuracy
        cpc_loss_val = torch.tensor(0.0, device=ce_loss.device if ce_loss is not None else "cpu", requires_grad=True)
        cpc_acc = torch.tensor(0.0, device=cpc_loss_val.device)

        # Compute CPC loss if enabled
        if self.run_cpc and hidden_states is not None and hidden_states.size(1) > 1:
            # Project final hidden states for CPC
            rep_proj = self.cpc_projection(hidden_states)  # [B, T, H]

            # Create rep_shifted = shift the original hidden states by e.g. 1 position
            rep_shifted = torch.roll(hidden_states_frozen, shifts=-self.cpc_shift, dims=1)

            # Compute CPC using improved functions
            if self.cpc_per_timestep_output:
                # Use per-timestep output for detailed analysis
                cpc_loss_per_timestep, cpc_acc_per_timestep = cpc_loss_per_timestep(
                    rep_proj, rep_shifted,
                    shift=self.cpc_shift,
                    max_timestep=self.cpc_max_timestep,
                    multiple_shifts=self.cpc_multiple_shifts,
                    vectorized=self.cpc_vectorized
                )
                # Convert to scalars for backward compatibility
                cpc_loss_val = cpc_loss_per_timestep.mean()
                cpc_acc = cpc_acc_per_timestep.float().mean()
            else:
                # Use scalar output (backward compatible)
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

        # Report metrics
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
    
    def generate_multi_tokens(self, input_ids, attention_mask=None, max_new_tokens=5, **kwargs):
        """
        Generate multiple tokens at each step using the multi-token heads.
        
        Args:
            input_ids: Input token IDs [batch_size, seq_len]
            attention_mask: Attention mask [batch_size, seq_len]
            max_new_tokens: Maximum number of new tokens to generate
            **kwargs: Additional generation parameters
        
        Returns:
            generated_tokens: List of generated token sequences for each position
        """
        if not self.multi_token_generation or self.multi_token_heads is None:
            raise ValueError("Multi-token generation not enabled or heads not initialized")
        
        self.eval()
        with torch.no_grad():
            # Get hidden states for the input
            outputs = self.forward(
                input_ids=input_ids,
                attention_mask=attention_mask,
                output_hidden_states=True,
                return_dict=True
            )
            
            hidden_states = outputs.hidden_states[-1]  # [B, T, H]
            batch_size, seq_len, hidden_dim = hidden_states.shape
            
            # Generate tokens for each position
            generated_tokens = []
            for pos in range(seq_len):
                pos_hidden = hidden_states[:, pos:pos+1, :]  # [B, 1, H]
                
                # Generate multiple tokens from this position
                pos_tokens = []
                for head in self.multi_token_heads:
                    token_logits = head(pos_hidden)  # [B, 1, V]
                    token_probs = torch.softmax(token_logits, dim=-1)
                    next_token = torch.argmax(token_probs, dim=-1)  # [B, 1]
                    pos_tokens.append(next_token)
                
                # Stack tokens for this position: [B, num_tokens]
                pos_tokens = torch.cat(pos_tokens, dim=-1)
                generated_tokens.append(pos_tokens)
            
            # Stack all positions: [seq_len, B, num_tokens]
            generated_tokens = torch.stack(generated_tokens, dim=0)
            
        return generated_tokens

    def compute_metrics(self):
        """Compute metrics for evaluation."""
        return 1

    def save_pretrained(self, save_directory, **kwargs):
        """Save the model, handling shared weights properly."""
        import os
        import torch
        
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

    @classmethod
    def from_pretrained(
        cls,
        pretrained_model_name_or_path: str,
        *model_args,
        cpc_alpha: float = 0.1,
        shift: int = 1,
        max_timestep: int = None,
        freeze_base: bool = False,
        frozen_model=None,
        # New improved CPC parameters
        cpc_multiple_shifts: list = None,
        cpc_vectorized: bool = True,
        cpc_per_timestep_output: bool = False,
        # Multi-token generation parameters
        multi_token_generation: bool = False,
        num_tokens_to_generate: int = 1,
        **kwargs
    ):
        """
        Custom from_pretrained that:
        1. Loads the base LLaMA weights from HF checkpoint or local dir
        2. Creates the cpc_projection layer (randomly init)
        3. Freezes base if requested
        4. Returns the CPC-augmented model
        """
        # Load base LLaMA from pre-trained
        model = super(LlamaForCausalLMwithCPC, cls).from_pretrained(
            pretrained_model_name_or_path,
            *model_args,
            **kwargs
        )

        # Attach CPC extras
        config = model.config
        config.cpc_alpha = cpc_alpha
        config.shift = shift
        config.max_timestep = max_timestep

        # Create cpc_projection layer
        model.cpc_projection = nn.Linear(config.hidden_size, config.hidden_size, bias=False)
        nn.init.normal_(model.cpc_projection.weight, mean=0.0, std=0.02)

        # Store arguments
        model.cpc_alpha = cpc_alpha
        model.cpc_shift = shift  # Use consistent naming
        model.cpc_max_timestep = max_timestep  # Use consistent naming
        model.frozen_model = frozen_model
        
        # Store new improved CPC parameters
        model.cpc_multiple_shifts = cpc_multiple_shifts if cpc_multiple_shifts is not None else [shift]
        model.cpc_vectorized = cpc_vectorized
        model.cpc_per_timestep_output = cpc_per_timestep_output
        
        # Store multi-token generation parameters
        model.multi_token_generation = multi_token_generation
        model.num_tokens_to_generate = num_tokens_to_generate
        
        # Create multi-token heads if enabled
        if multi_token_generation and num_tokens_to_generate > 1:
            model.multi_token_heads = nn.ModuleList([
                nn.Linear(config.hidden_size, config.vocab_size, bias=False)
                for _ in range(num_tokens_to_generate)
            ])
            # Initialize the additional heads
            for head in model.multi_token_heads:
                nn.init.normal_(head.weight, mean=0.0, std=0.02)
        else:
            model.multi_token_heads = None

        return model

