import math
import torch
import torch.nn as nn


class TinyGPTLM(nn.Module):
    def __init__(
        self,
        vocab_size: int = 1024,
        max_seq_len: int = 512,
        d_model: int = 256,
        nhead: int = 4,
        num_layers: int = 4,
        dim_feedforward: int = 1024,
        dropout: float = 0.1,
        pad_token_id: int = 0,
    ) -> None:
        super().__init__()
        self.vocab_size = vocab_size
        self.max_seq_len = max_seq_len
        self.pad_token_id = pad_token_id

        self.tok_emb = nn.Embedding(vocab_size, d_model, padding_idx=pad_token_id)
        self.pos_emb = nn.Embedding(max_seq_len, d_model)

        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=nhead,
            dim_feedforward=dim_feedforward,
            dropout=dropout,
            batch_first=False,
            activation="gelu",
        )
        self.encoder = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)
        self.lm_head = nn.Linear(d_model, vocab_size)

    def _causal_mask(self, T: int, device: torch.device):
        # True values are masked
        return torch.triu(torch.ones(T, T, dtype=torch.bool, device=device), diagonal=1)

    def forward(self, input_ids: torch.Tensor, attention_mask: torch.Tensor | None = None, labels: torch.Tensor | None = None):
        # input_ids: [B, T]
        B, T = input_ids.shape
        device = input_ids.device
        pos = torch.arange(T, device=device).unsqueeze(0)  # [1, T]
        x = self.tok_emb(input_ids) + self.pos_emb(pos).expand(B, T, -1)  # [B, T, C]

        src = x.transpose(0, 1)  # [T, B, C]
        attn_mask = self._causal_mask(T, device)
        key_padding_mask = None
        if attention_mask is not None:
            key_padding_mask = attention_mask == 0  # True to mask

        h = self.encoder(src, mask=attn_mask, src_key_padding_mask=key_padding_mask)
        logits = self.lm_head(h.transpose(0, 1))  # [B, T, V]

        loss = None
        if labels is not None:
            loss = nn.functional.cross_entropy(
                logits.reshape(-1, logits.size(-1)),
                labels.reshape(-1),
                ignore_index=-100,
            )

        return type("LMOutput", (), {"loss": loss, "logits": logits})

    @torch.no_grad()
    def generate(self, start_tokens: torch.Tensor, max_new_tokens: int = 50, temperature: float = 1.0):
        # start_tokens: [B, T]
        device = start_tokens.device
        B = start_tokens.size(0)
        seq = start_tokens.clone()
        for _ in range(max_new_tokens):
            cur = seq[:, -self.max_seq_len :]
            attn = (cur != self.pad_token_id).long()
            out = self.forward(cur, attention_mask=attn)
            logits = out.logits[:, -1, :] / max(temperature, 1e-5)
            probs = torch.softmax(logits, dim=-1)
            next_tok = torch.multinomial(probs, num_samples=1)
            seq = torch.cat([seq, next_tok], dim=1)
        return seq
