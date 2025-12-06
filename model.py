import torch
import torch.nn as nn
from transformers import GPT2Config, GPT2LMHeadModel

class CetaceanGPT(nn.Module):
    def __init__(self, vocab_size=1024, max_seq_len=512, n_layer: int = 12, n_head: int = 12, n_embd: int = 768):
        super().__init__()
        # We leverage HuggingFace's robust implementation
        config = GPT2Config(
            vocab_size=vocab_size,
            n_positions=max_seq_len,
            n_embd=n_embd,
            n_layer=n_layer,
            n_head=n_head,
            pad_token_id=0,
        )
        self.transformer = GPT2LMHeadModel(config)
        self.max_seq_len = max_seq_len

    def forward(self, input_ids, attention_mask=None, labels=None):
        # Standard causal language modeling. If labels omitted, use input_ids.
        if labels is None:
            labels = input_ids
        return self.transformer(input_ids=input_ids, attention_mask=attention_mask, labels=labels)

    def generate_call(self, start_tokens, max_new_tokens=50):
        # Generate new acoustic tokens based on context
        return self.transformer.generate(
            start_tokens, 
            max_new_tokens=max_new_tokens, 
            do_sample=True, 
            temperature=0.8
        )
