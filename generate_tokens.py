import os
import glob
import argparse
import torch
import torch.nn as nn
import torchaudio
import soundfile as sf

class BioacousticTokenizer(nn.Module):
    """
    Simulated discrete acoustic tokenizer.
    In production, use a pre-trained VQ-VAE or HuBERT + K-Means model.
    """
    def __init__(self, vocab_size=1024, embedding_dim=64):
        super().__init__()
        self.vocab_size = vocab_size
        # Encoder: MelSpec -> Latent Representation
        self.encoder = nn.Sequential(
            nn.Conv1d(80, 512, 3, padding=1),
            nn.ReLU(),
            nn.Conv1d(512, embedding_dim, 3, padding=1)
        )
        # Vector Quantizer: Snap latents to nearest codebook vector
        self.codebook = nn.Embedding(vocab_size, embedding_dim)
    
    def encode(self, mel_spectrogram):
        """
        Input: Mel Spectrogram [Batch, 80, Time]
        Output: Discrete Tokens [Batch, Time] (Integers 0-1023)
        """
        z = self.encoder(mel_spectrogram) 
        # In a real VQ-VAE, you calculate distances to codebook here.
        # For this blueprint, we simulate the discretization:
        B, C, T = z.shape
        # Flatten and 'snap' to codebook indices
        flat_z = z.permute(0, 2, 1).reshape(-1, C) 
        # (Mock logic: finding nearest neighbor)
        dist = torch.cdist(flat_z, self.codebook.weight)
        tokens = torch.argmin(dist, dim=-1)
        return tokens.reshape(B, T)

    def decode(self, tokens):
        """
        Input: Tokens [Batch, Time]
        Output: Reconstructed Feature/Audio Representation
        """
        return self.codebook(tokens).permute(0, 2, 1)


def _to_mono_resample(waveform: torch.Tensor, sr: int, target_sr: int) -> torch.Tensor:
    # waveform: [channels, samples]
    if waveform.dim() != 2:
        raise ValueError("waveform must be 2D [channels, samples]")
    if waveform.size(0) > 1:
        waveform = waveform.mean(dim=0, keepdim=True)
    if sr != target_sr:
        resampler = torchaudio.transforms.Resample(orig_freq=sr, new_freq=target_sr)
        waveform = resampler(waveform)
    return waveform


def _mel_spectrogram(waveform: torch.Tensor, sample_rate: int, n_mels: int = 80) -> torch.Tensor:
    mel = torchaudio.transforms.MelSpectrogram(
        sample_rate=sample_rate, n_fft=1024, hop_length=256, win_length=1024, n_mels=n_mels
    )(waveform)
    mel_db = torchaudio.transforms.AmplitudeToDB(stype="power")(mel)
    mel_db = mel_db.clamp(min=mel_db.max().item() - 80.0)  # simple dynamic range clamp
    mel_db = (mel_db - mel_db.mean()) / (mel_db.std() + 1e-6)
    # [1, n_mels, T] -> [n_mels, T]
    return mel_db.squeeze(0).to(torch.float32)


def generate_tokens(
    raw_dir: str = "raw",
    out_tokens_dir: str = "processed/tokens",
    out_mels_dir: str = "processed/spectrograms",
    tokenizer_ckpt: str = "checkpoints/tokenizer.pt",
    sample_rate: int = 16000,
):
    os.makedirs(out_tokens_dir, exist_ok=True)
    os.makedirs(out_mels_dir, exist_ok=True)
    ckpt_dir = os.path.dirname(tokenizer_ckpt)
    if ckpt_dir:
        os.makedirs(ckpt_dir, exist_ok=True)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    tokenizer = BioacousticTokenizer().to(device)
    if os.path.exists(tokenizer_ckpt):
        tokenizer.load_state_dict(torch.load(tokenizer_ckpt, map_location=device))
    else:
        torch.save(tokenizer.state_dict(), tokenizer_ckpt)

    wav_files = sorted(glob.glob(os.path.join(raw_dir, "*.wav")))
    if not wav_files:
        print(f"No .wav files found in {raw_dir}")
        return

    tokenizer.eval()
    with torch.no_grad():
        for path in wav_files:
            try:
                # Prefer soundfile to avoid TorchCodec dependency in torchaudio.load
                data, sr = sf.read(path, dtype="float32")
                if data.ndim == 1:
                    wav = torch.from_numpy(data).unsqueeze(0)  # [1, samples]
                else:
                    # soundfile returns [samples, channels]
                    wav = torch.from_numpy(data).permute(1, 0).contiguous()
                wav = _to_mono_resample(wav, sr, sample_rate)
                mel = _mel_spectrogram(wav, sample_rate)
                # [n_mels, T] -> [1, n_mels, T]
                mel_b = mel.unsqueeze(0).to(device)
                tokens = tokenizer.encode(mel_b).cpu().squeeze(0)  # [T]

                base = os.path.splitext(os.path.basename(path))[0]
                torch.save({"tokens": tokens, "length": int(tokens.numel()), "vocab_size": tokenizer.vocab_size},
                           os.path.join(out_tokens_dir, base + ".pt"))
                torch.save(mel.cpu(), os.path.join(out_mels_dir, base + ".pt"))
                print(f"Processed {base}: tokens={int(tokens.numel())}")
            except Exception as e:
                print(f"Failed {path}: {e}")


def main():
    parser = argparse.ArgumentParser(description="Generate discrete acoustic tokens from raw audio")
    parser.add_argument("--raw-dir", default="raw")
    parser.add_argument("--tokens-dir", default="processed/tokens")
    parser.add_argument("--spectrograms-dir", default="processed/spectrograms")
    parser.add_argument("--tokenizer-ckpt", default="checkpoints/tokenizer.pt")
    parser.add_argument("--sr", type=int, default=16000)
    args = parser.parse_args()

    generate_tokens(
        raw_dir=args.raw_dir,
        out_tokens_dir=args.tokens_dir,
        out_mels_dir=args.spectrograms_dir,
        tokenizer_ckpt=args.tokenizer_ckpt,
        sample_rate=args.sr,
    )


if __name__ == "__main__":
    main()
