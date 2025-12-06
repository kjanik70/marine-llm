import os
import glob
import random
import argparse
import math
import json
import csv
from contextlib import nullcontext
import torch
import soundfile as sf
from torch.utils.data import DataLoader, Dataset

class MarineAudioDataset(Dataset):
    def __init__(self, folder_path: str, sample_rate: int = 16000, n_mels: int = 80):
        self.files = sorted(glob.glob(os.path.join(folder_path, "*.wav")))
        self.sample_rate = sample_rate
        # Lazy import torchaudio to avoid loading it in tokens-only mode
        import torchaudio  # type: ignore
        self._ta = torchaudio
        self.mel = self._ta.transforms.MelSpectrogram(
            sample_rate=sample_rate, n_fft=1024, hop_length=256, win_length=1024, n_mels=n_mels
        )
        self.to_db = self._ta.transforms.AmplitudeToDB(stype="power")

    def __len__(self):
        return len(self.files)

    def _to_mono_resample(self, waveform: torch.Tensor, sr: int) -> torch.Tensor:
        if waveform.dim() != 2:
            raise ValueError("Expected waveform [channels, samples]")
        if waveform.size(0) > 1:
            waveform = waveform.mean(dim=0, keepdim=True)
        if sr != self.sample_rate:
            resampler = self._ta.transforms.Resample(orig_freq=sr, new_freq=self.sample_rate)
            waveform = resampler(waveform)
        return waveform

    def __getitem__(self, idx):
        # Prefer soundfile to avoid TorchCodec dependency
        data, sr = sf.read(self.files[idx], dtype="float32")
        if data.ndim == 1:
            waveform = torch.from_numpy(data).unsqueeze(0)  # [1, samples]
        else:
            waveform = torch.from_numpy(data).permute(1, 0).contiguous()  # [channels, samples]
        waveform = self._to_mono_resample(waveform, sr)
        mel = self.mel(waveform)
        mel = self.to_db(mel)
        mel = mel.clamp(min=mel.max().item() - 80.0)
        mel = (mel - mel.mean()) / (mel.std() + 1e-6)
        mel = mel.squeeze(0).to(torch.float32)  # [80, T]
        return mel


def collate_mels(batch):
    # batch: list of [80, T_i]
    max_t = max(x.shape[1] for x in batch)
    bsz = len(batch)
    out = torch.zeros(bsz, 80, max_t, dtype=torch.float32)
    lengths = torch.tensor([x.shape[1] for x in batch], dtype=torch.long)
    for i, x in enumerate(batch):
        out[i, :, : x.shape[1]] = x
    return out, lengths


class MarineTokenDataset(Dataset):
    def __init__(self, tokens_dir: str):
        self.files = sorted(glob.glob(os.path.join(tokens_dir, "*.pt")))
        if not self.files:
            raise FileNotFoundError(f"No token .pt files in {tokens_dir}")
        meta = torch.load(self.files[0], map_location="cpu")
        self.vocab_size = int(meta.get("vocab_size", 1024))

    def __len__(self):
        return len(self.files)

    def __getitem__(self, idx):
        obj = torch.load(self.files[idx], map_location="cpu")
        tokens = obj["tokens"].to(torch.long)  # [T]
        return tokens


def make_token_collate(seq_len: int):
    def _collate(batch):
        B = len(batch)
        input_ids = torch.zeros(B, seq_len, dtype=torch.long)
        labels = torch.full((B, seq_len), fill_value=-100, dtype=torch.long)
        attention_mask = torch.zeros(B, seq_len, dtype=torch.long)
        for i, seq in enumerate(batch):
            L = int(seq.numel())
            if L >= seq_len:
                start = 0 if L == seq_len else random.randint(0, L - seq_len)
                sl = seq[start : start + seq_len]
                input_ids[i, :] = sl
                labels[i, :] = sl
                attention_mask[i, :] = 1
            else:
                input_ids[i, :L] = seq
                labels[i, :L] = seq
                attention_mask[i, :L] = 1
        return input_ids, attention_mask, labels
    return _collate

def train_pipeline(
    data_dir: str = "raw",
    tokenizer_ckpt: str = "checkpoints/tokenizer.pt",
    save_dir: str = "checkpoints",
    batch_size: int = 4,
    epochs: int = 5,
    seq_len: int = 512,
    lr: float = 3e-4,
    sample_rate: int = 16000,
    use_tokens: bool = False,
    tokens_dir: str = "processed/tokens",
    val_tokens_dir: str | None = None,
    val_data_dir: str | None = None,
    patience: int = 3,
    device: str | None = None,
    n_layer: int = 12,
    n_head: int = 12,
    n_embd: int = 768,
    cpu_threads: int | None = None,
    disable_mkldnn: bool = False,
    backend: str = "hf",
    precision: str = "fp32",
):
    if device is None:
        device = "cuda" if torch.cuda.is_available() else "cpu"
    os.makedirs(save_dir, exist_ok=True)

    if device == "cpu":
        if disable_mkldnn:
            try:
                torch.backends.mkldnn.enabled = False
            except Exception:
                pass
        if cpu_threads is not None and cpu_threads > 0:
            try:
                torch.set_num_threads(cpu_threads)
                torch.set_num_interop_threads(1)
            except Exception:
                pass
    else:
        # Prefer safe, deterministic matmul
        try:
            torch.set_float32_matmul_precision("high")
        except Exception:
            pass

    if use_tokens:
        dataset = MarineTokenDataset(tokens_dir)
        loader = DataLoader(dataset, batch_size=batch_size, shuffle=True, collate_fn=make_token_collate(seq_len))
        vocab_size = dataset.vocab_size
        tokenizer = None
        val_loader = None
        if val_tokens_dir and os.path.isdir(val_tokens_dir):
            val_dataset = MarineTokenDataset(val_tokens_dir)
            val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False, collate_fn=make_token_collate(seq_len))
    else:
        dataset = MarineAudioDataset(data_dir, sample_rate=sample_rate)
        loader = DataLoader(dataset, batch_size=batch_size, shuffle=True, collate_fn=collate_mels)
        # Lazy import to avoid bringing torchaudio deps in tokens-only runs
        from generate_tokens import BioacousticTokenizer  # local import
        tokenizer = BioacousticTokenizer().to(device)
        if os.path.exists(tokenizer_ckpt):
            tokenizer.load_state_dict(torch.load(tokenizer_ckpt, map_location=device))
        vocab_size = tokenizer.vocab_size
        val_loader = None
        if val_data_dir and os.path.isdir(val_data_dir):
            val_dataset = MarineAudioDataset(val_data_dir, sample_rate=sample_rate)
            val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False, collate_fn=collate_mels)

    if backend == "hf":
        # Lazy import to avoid initializing transformers unless requested
        from model import CetaceanGPT  # local import
        # Force math SDPA to avoid potential fused-kernel issues
        if device == "cuda":
            try:
                torch.backends.cuda.enable_flash_sdp(False)
                torch.backends.cuda.enable_mem_efficient_sdp(False)
                torch.backends.cuda.enable_math_sdp(True)
            except Exception:
                pass
        model = CetaceanGPT(vocab_size=vocab_size, max_seq_len=seq_len, n_layer=n_layer, n_head=n_head, n_embd=n_embd).to(device)
    elif backend == "torch":
        from tiny_model import TinyGPTLM  # local import
        model = TinyGPTLM(vocab_size=vocab_size, max_seq_len=seq_len, d_model=n_embd, nhead=n_head, num_layers=n_layer).to(device)
    else:
        raise ValueError("backend must be 'hf' or 'torch'")
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr)

    print(f"Training on {device} with batch_size={batch_size}, seq_len={seq_len}, use_tokens={use_tokens}")

    # Persist a config snapshot for reproducibility
    cfg = {
        "use_tokens": use_tokens,
        "data_dir": data_dir,
        "tokens_dir": tokens_dir,
        "val_data_dir": val_data_dir,
        "val_tokens_dir": val_tokens_dir,
        "save_dir": save_dir,
        "batch_size": batch_size,
        "epochs": epochs,
        "seq_len": seq_len,
        "lr": lr,
        "sample_rate": sample_rate,
        "tokenizer_ckpt": tokenizer_ckpt,
        "backend": backend,
        "device": device,
        "precision": precision,
        "n_layer": n_layer,
        "n_head": n_head,
        "n_embd": n_embd,
        "vocab_size": int(vocab_size),
    }
    try:
        with open(os.path.join(save_dir, "config.json"), "w") as f:
            json.dump(cfg, f, indent=2)
    except Exception:
        pass

    metrics_path = os.path.join(save_dir, "metrics.csv")
    if not os.path.exists(metrics_path):
        try:
            with open(metrics_path, "w", newline="") as f:
                writer = csv.writer(f)
                writer.writerow(["epoch", "train_loss_avg", "val_tokens", "val_nll", "val_ppl", "checkpoint"])
        except Exception:
            pass

    torch.manual_seed(42)
    model.train()
    if tokenizer is not None:
        tokenizer.eval()

    best_val_ppl = float("inf")
    bad_epochs = 0

    amp_dtype = None
    if device == "cuda":
        if precision == "bf16":
            amp_dtype = torch.bfloat16
        elif precision == "fp16":
            amp_dtype = torch.float16

    for epoch in range(1, epochs + 1):
        train_loss_sum = 0.0
        train_steps = 0
        if use_tokens:
            for step, batch in enumerate(loader, start=1):
                input_ids, attention_mask, labels = batch
                input_ids = input_ids.to(device)
                attention_mask = attention_mask.to(device)
                labels = labels.to(device)

                ctx = torch.cuda.amp.autocast(dtype=amp_dtype) if amp_dtype is not None else nullcontext()
                with ctx:
                    outputs = model(input_ids=input_ids, attention_mask=attention_mask, labels=labels)
                loss = outputs.loss

                loss.backward()
                optimizer.step()
                optimizer.zero_grad(set_to_none=True)

                if step % 10 == 0:
                    print(f"Epoch {epoch} Step {step}: loss={loss.item():.4f}")
                train_loss_sum += float(loss.item())
                train_steps += 1
        else:
            for step, (batch_mels, lengths) in enumerate(loader, start=1):
                batch_mels = batch_mels.to(device)  # [B, 80, T_max]
                lengths = lengths.to(device)

                with torch.no_grad():
                    tokens = tokenizer.encode(batch_mels)  # [B, T_max]

                # Build fixed-length slices + masks
                B, T_max = tokens.shape
                target_len = min(seq_len, int(lengths.max().item()))
                input_ids = torch.full((B, target_len), fill_value=0, dtype=torch.long, device=device)
                labels = torch.full_like(input_ids, fill_value=-100)
                attention_mask = torch.zeros_like(input_ids, dtype=torch.long)

                for i in range(B):
                    L = int(lengths[i].item())
                    if L >= target_len:
                        start = 0 if L == target_len else random.randint(0, L - target_len)
                        sl = tokens[i, start : start + target_len]
                        input_ids[i, :] = sl
                        labels[i, :] = sl
                        attention_mask[i, :] = 1
                    else:
                        sl = tokens[i, :L]
                        input_ids[i, :L] = sl
                        labels[i, :L] = sl
                        attention_mask[i, :L] = 1

                ctx = torch.cuda.amp.autocast(dtype=amp_dtype) if amp_dtype is not None else nullcontext()
                with ctx:
                    outputs = model(input_ids=input_ids, attention_mask=attention_mask, labels=labels)
                loss = outputs.loss

                loss.backward()
                optimizer.step()
                optimizer.zero_grad(set_to_none=True)

                if step % 10 == 0:
                    print(f"Epoch {epoch} Step {step}: loss={loss.item():.4f}")
                train_loss_sum += float(loss.item())
                train_steps += 1

        # Save checkpoint each epoch
        ckpt_path = os.path.join(save_dir, f"cetacean_gpt_epoch{epoch}.pt")
        torch.save(model.state_dict(), ckpt_path)
        print(f"Saved checkpoint: {ckpt_path}")

        # Validation at epoch end
        val_tokens = 0
        val_nll = float("nan")
        val_ppl = float("nan")
        if val_loader is not None:
            model.eval()
            with torch.no_grad():
                total_nll = 0.0
                total_tokens = 0
                if use_tokens:
                    for batch in val_loader:
                        input_ids, attention_mask, labels = batch
                        input_ids = input_ids.to(device)
                        attention_mask = attention_mask.to(device)
                        labels = labels.to(device)
                        ctx = torch.cuda.amp.autocast(dtype=amp_dtype) if amp_dtype is not None else nullcontext()
                        with ctx:
                            outputs = model(input_ids=input_ids, attention_mask=attention_mask, labels=labels)
                        loss = outputs.loss
                        valid = (labels != -100).sum().item()
                        total_nll += loss.item() * max(valid, 1)
                        total_tokens += valid
                else:
                    for batch_mels, lengths in val_loader:
                        batch_mels = batch_mels.to(device)
                        lengths = lengths.to(device)
                        tokens = tokenizer.encode(batch_mels)
                        B, T_max = tokens.shape
                        target_len = min(seq_len, int(lengths.max().item()))
                        input_ids = torch.full((B, target_len), fill_value=0, dtype=torch.long, device=device)
                        labels = torch.full_like(input_ids, fill_value=-100)
                        attention_mask = torch.zeros_like(input_ids, dtype=torch.long)
                        for i in range(B):
                            L = int(lengths[i].item())
                            if L >= target_len:
                                start = 0 if L == target_len else random.randint(0, L - target_len)
                                sl = tokens[i, start : start + target_len]
                                input_ids[i, :] = sl
                                labels[i, :] = sl
                                attention_mask[i, :] = 1
                            else:
                                sl = tokens[i, :L]
                                input_ids[i, :L] = sl
                                labels[i, :L] = sl
                                attention_mask[i, :L] = 1
                        ctx = torch.cuda.amp.autocast(dtype=amp_dtype) if amp_dtype is not None else nullcontext()
                        with ctx:
                            outputs = model(input_ids=input_ids, attention_mask=attention_mask, labels=labels)
                        loss = outputs.loss
                        valid = (labels != -100).sum().item()
                        total_nll += loss.item() * max(valid, 1)
                        total_tokens += valid

                if total_tokens > 0:
                    avg_nll = total_nll / total_tokens
                    val_ppl = math.exp(avg_nll)
                    val_tokens = int(total_tokens)
                    val_nll = float(avg_nll)
                    print(f"Validation: tokens={val_tokens} nll={val_nll:.4f} ppl={val_ppl:.4f}")
                else:
                    val_ppl = float("inf")
                    print("Validation: no valid tokens.")

            model.train()

            # Early stopping check
            if val_ppl < best_val_ppl:
                best_val_ppl = val_ppl
                bad_epochs = 0
                best_path = os.path.join(save_dir, "best.pt")
                torch.save(model.state_dict(), best_path)
                print(f"New best ppl={best_val_ppl:.4f}. Saved {best_path}")
                try:
                    with open(os.path.join(save_dir, "best.json"), "w") as f:
                        json.dump({
                            "epoch": epoch,
                            "val_tokens": val_tokens,
                            "val_nll": val_nll,
                            "val_ppl": best_val_ppl,
                            "checkpoint": best_path,
                        }, f, indent=2)
                except Exception:
                    pass
            else:
                bad_epochs += 1
                print(f"No improvement. Patience {bad_epochs}/{patience}")
                if bad_epochs >= patience:
                    print("Early stopping triggered.")
                    break

        # Append metrics row
        try:
            train_loss_avg = (train_loss_sum / max(train_steps, 1)) if train_steps else float("nan")
            with open(metrics_path, "a", newline="") as f:
                writer = csv.writer(f)
                writer.writerow([epoch, f"{train_loss_avg:.6f}", val_tokens, f"{val_nll if val_nll==val_nll else ''}", f"{val_ppl if val_ppl==val_ppl else ''}", ckpt_path])
        except Exception:
            pass

    final_path = os.path.join(save_dir, "cetacean_gpt_v1.pt")
    torch.save(model.state_dict(), final_path)
    print(f"Model saved: {final_path}")


def main():
    parser = argparse.ArgumentParser(description="Train CetaceanGPT on acoustic tokens")
    parser.add_argument("--data-dir", default="raw")
    parser.add_argument("--tokenizer-ckpt", default="checkpoints/tokenizer.pt")
    parser.add_argument("--save-dir", default="checkpoints")
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--seq-len", type=int, default=512)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--sr", type=int, default=16000)
    parser.add_argument("--use-tokens", action="store_true")
    parser.add_argument("--tokens-dir", default="processed/tokens")
    parser.add_argument("--val-tokens-dir", default=None)
    parser.add_argument("--val-data-dir", default=None)
    parser.add_argument("--patience", type=int, default=3)
    parser.add_argument("--device", default=None, choices=[None, "cpu", "cuda"], help="Force device override")
    parser.add_argument("--n-layer", type=int, default=12)
    parser.add_argument("--n-head", type=int, default=12)
    parser.add_argument("--n-embd", type=int, default=768)
    parser.add_argument("--cpu-threads", type=int, default=None)
    parser.add_argument("--disable-mkldnn", action="store_true")
    parser.add_argument("--backend", choices=["hf", "torch"], default="hf")
    parser.add_argument("--precision", choices=["fp32", "bf16", "fp16"], default="fp32")
    args = parser.parse_args()

    train_pipeline(
        data_dir=args.data_dir,
        tokenizer_ckpt=args.tokenizer_ckpt,
        save_dir=args.save_dir,
        batch_size=args.batch_size,
        epochs=args.epochs,
        seq_len=args.seq_len,
        lr=args.lr,
        sample_rate=args.sr,
        use_tokens=args.use_tokens,
        tokens_dir=args.tokens_dir,
        val_tokens_dir=args.val_tokens_dir,
        val_data_dir=args.val_data_dir,
        patience=args.patience,
        device=args.device,
        n_layer=args.n_layer,
        n_head=args.n_head,
        n_embd=args.n_embd,
        cpu_threads=args.cpu_threads,
        disable_mkldnn=args.disable_mkldnn,
        backend=args.backend,
        precision=args.precision,
    )


if __name__ == "__main__":
    main()
