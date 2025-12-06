import os
import math
import argparse
import torch
from contextlib import nullcontext
from train import MarineTokenDataset, make_token_collate


def evaluate_perplexity(
    tokens_dir: str = "processed/tokens",
    checkpoint: str = "checkpoints/cetacean_gpt_v1.pt",
    batch_size: int = 8,
    seq_len: int = 512,
    device: str | None = None,
    backend: str = "hf",
    n_layer: int = 12,
    n_head: int = 12,
    n_embd: int = 768,
    precision: str = "fp32",
):
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")

    dataset = MarineTokenDataset(tokens_dir)
    collate = make_token_collate(seq_len)
    loader = torch.utils.data.DataLoader(dataset, batch_size=batch_size, shuffle=False, collate_fn=collate)

    if backend == "hf":
        from model import CetaceanGPT
        model = CetaceanGPT(vocab_size=dataset.vocab_size, max_seq_len=seq_len, n_layer=n_layer, n_head=n_head, n_embd=n_embd).to(device)
    elif backend == "torch":
        from tiny_model import TinyGPTLM
        model = TinyGPTLM(vocab_size=dataset.vocab_size, max_seq_len=seq_len, d_model=n_embd, nhead=n_head, num_layers=n_layer).to(device)
    else:
        raise ValueError("backend must be 'hf' or 'torch'")
    if not os.path.exists(checkpoint):
        raise FileNotFoundError(f"Checkpoint not found: {checkpoint}")
    model.load_state_dict(torch.load(checkpoint, map_location=device))
    model.eval()
    amp_dtype = None
    if device == "cuda":
        if precision == "bf16":
            amp_dtype = torch.bfloat16
        elif precision == "fp16":
            amp_dtype = torch.float16

    total_nll = 0.0
    total_tokens = 0

    with torch.no_grad():
        for input_ids, attention_mask, labels in loader:
            input_ids = input_ids.to(device)
            attention_mask = attention_mask.to(device)
            labels = labels.to(device)

            ctx = torch.cuda.amp.autocast(dtype=amp_dtype) if amp_dtype is not None else nullcontext()
            with ctx:
                outputs = model(input_ids=input_ids, attention_mask=attention_mask, labels=labels)
            loss = outputs.loss  # mean over non-ignored tokens

            valid = (labels != -100).sum().item()
            total_nll += loss.item() * max(valid, 1)
            total_tokens += valid

    if total_tokens == 0:
        print("No valid tokens to evaluate.")
        return float("nan")

    avg_nll = total_nll / total_tokens
    ppl = math.exp(avg_nll)
    print(f"Tokens: {total_tokens} | NLL: {avg_nll:.4f} | Perplexity: {ppl:.4f}")
    return ppl


def main():
    parser = argparse.ArgumentParser(description="Evaluate model perplexity on tokenized dataset")
    parser.add_argument("--tokens-dir", default=None)
    parser.add_argument("--tokens-train", default=None)
    parser.add_argument("--tokens-val", default=None)
    parser.add_argument("--checkpoint", default="checkpoints/cetacean_gpt_v1.pt")
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--seq-len", type=int, default=512)
    parser.add_argument("--device", default=None)
    parser.add_argument("--backend", choices=["hf", "torch"], default="hf")
    parser.add_argument("--n-layer", type=int, default=12)
    parser.add_argument("--n-head", type=int, default=12)
    parser.add_argument("--n-embd", type=int, default=768)
    parser.add_argument("--precision", choices=["fp32", "bf16", "fp16"], default="fp32")
    args = parser.parse_args()

    if args.tokens_train and args.tokens_val:
        print("Evaluating train split...")
        evaluate_perplexity(
            tokens_dir=args.tokens_train,
            checkpoint=args.checkpoint,
            batch_size=args.batch_size,
            seq_len=args.seq_len,
            device=args.device,
            backend=args.backend,
            n_layer=args.n_layer,
            n_head=args.n_head,
            n_embd=args.n_embd,
            precision=args.precision,
        )
        try:
            if (args.device or (torch.cuda.is_available() and (args.device is None))) and (args.device == "cuda" or args.device is None):
                torch.cuda.synchronize()
                torch.cuda.empty_cache()
        except Exception:
            pass
        print("Evaluating val split...")
        evaluate_perplexity(
            tokens_dir=args.tokens_val,
            checkpoint=args.checkpoint,
            batch_size=args.batch_size,
            seq_len=args.seq_len,
            device=args.device,
            backend=args.backend,
            n_layer=args.n_layer,
            n_head=args.n_head,
            n_embd=args.n_embd,
            precision=args.precision,
        )
    else:
        tokens_dir = args.tokens_dir or "processed/tokens"
        evaluate_perplexity(
            tokens_dir=tokens_dir,
            checkpoint=args.checkpoint,
            batch_size=args.batch_size,
            seq_len=args.seq_len,
            device=args.device,
            backend=args.backend,
            n_layer=args.n_layer,
            n_head=args.n_head,
            n_embd=args.n_embd,
            precision=args.precision,
        )


if __name__ == "__main__":
    main()
