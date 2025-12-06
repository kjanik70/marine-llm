# Marine LLM: Acoustic Tokens → GPT Training

This repo provides a minimal pipeline to:
- Tokenize marine audio (Mel spectrogram → discrete tokens)
- Train a GPT-style decoder on token sequences
- Evaluate perplexity on train/val splits

Works in two modes: on-the-fly tokenization from raw audio, or training directly from precomputed tokens for speed.

Backend note:
- Stable: `--backend torch` (lightweight PyTorch Transformer; recommended)
- Experimental: `--backend hf` (HuggingFace GPT-2). In some CUDA containers this may crash; prefer `--backend torch` unless you need GPT-2 features.

## Prerequisites
- Python 3.9+
- GPU recommended (CUDA)
- Install deps (excluding torch/torchaudio, which depend on your environment):

```
make setup
```

Or manually:
```
pip install librosa transformers vector-quantize-pytorch soundfile
pip install torch torchaudio  # from the correct CUDA/CPU index for your environment
```

## Data Layout
- Place WAV files in `raw/` (mono or multi-channel; will be converted to mono, resampled).
- Generated artifacts:
  - Tokens: `processed/tokens/*.pt`
  - Mel spectrograms: `processed/spectrograms/*.pt`
  - Splits: `processed/tokens_splits/{train,val}/*.pt`
  - Checkpoints: `checkpoints/`

## Quick Start
1) Tokenize audio into discrete tokens
```
make tokenize
```
2) Split into train/val
```
make split
```
3) Train from tokens (fast path, torch backend)
```
python3 train.py \
  --backend torch \
  --use-tokens \
  --tokens-dir processed/tokens_splits/train \
  --val-tokens-dir processed/tokens_splits/val \
  --save-dir checkpoints \
  --batch-size 8 \
  --epochs 10 \
  --seq-len 512 \
  --device cuda \
  --n-layer 6 --n-head 8 --n-embd 512
```
4) Evaluate perplexity on train/val (torch backend)
```
python3 eval.py \
  --backend torch \
  --tokens-train processed/tokens_splits/train \
  --tokens-val processed/tokens_splits/val \
  --checkpoint checkpoints/best.pt \
  --batch-size 8 \
  --seq-len 512 \
  --device cuda \
  --n-layer 6 --n-head 8 --n-embd 512
```

## Alternative: Train From Raw Audio
On-the-fly tokenization is slower but avoids storing tokens:
```
make train_raw
```
By default this expects an optional `raw_val/` as a validation folder. Override with `--val-data-dir` or set `VAL_*` in `config.env`.

## Configuration
Defaults live in `config.env`. Override by editing the file or exporting env vars before running Make targets.

Key variables:
- `RAW_DIR`: input WAV folder (default: `raw`)
- `TOKENS_DIR`: token output (default: `processed/tokens`)
- `SPLITS_DIR`: split output (default: `processed/tokens_splits`)
- `CHECKPOINT_DIR`: model checkpoints (default: `checkpoints`)
- `SEQ_LEN`, `BATCH_SIZE`, `EPOCHS`, `LR`, `PATIENCE`: training hyperparameters
- `SR`: target audio sample rate (default: `16000`)

Example overrides (one-off):
```
BATCH_SIZE=16 SEQ_LEN=768 make train_tokens
```

## Core Scripts
- `generate_tokens.py`: Loads WAVs from `raw/`, writes tokens to `processed/tokens/`, spectrograms to `processed/spectrograms/`, persists tokenizer to `checkpoints/tokenizer.pt`.
- `train.py`: Trains GPT either from raw audio (`--data-dir`) or from tokens (`--use-tokens --tokens-dir`). Use `--backend torch` for the lightweight Transformer (recommended). Supports validation (`--val-data-dir` or `--val-tokens-dir`), per-epoch perplexity, early stopping (`--patience`), and best checkpoint saving to `checkpoints/best.pt`. Additional knobs: `--device {cpu,cuda}`, `--n-layer`, `--n-head`, `--n-embd`, and `--precision {fp32,bf16,fp16}`.
- `eval.py`: Reports perplexity for a single tokens dir, or for `--tokens-train` and `--tokens-val` splits. Mirror training flags for `--backend`, `--n-layer`, `--n-head`, `--n-embd`, and `--device`.
- `split_tokens.py`: Creates deterministic train/val splits of token files via copy or symlink.
- `model.py`: GPT-2 decoder with `pad_token_id=0`.
- `tiny_model.py`: Lightweight PyTorch Transformer used by `--backend torch`.

### Training outputs
- `save_dir/config.json`: snapshot of hyperparameters and paths
- `save_dir/metrics.csv`: per-epoch `epoch,train_loss_avg,val_tokens,val_nll,val_ppl,checkpoint`
- `save_dir/best.pt`: best model by validation perplexity
- `save_dir/best.json`: metadata for the best checkpoint

## Make Targets
- `setup`: install dependencies
- `tokenize`: generate tokens and spectrograms from WAVs
- `split`: create `train/val` token splits
- `train_tokens`: train GPT from token splits (defaults to torch backend; override via `BACKEND`)
- `train_raw`: train GPT from raw WAVs (on-the-fly tokenization; defaults to torch backend)
- `eval_splits`: evaluate perplexity for train/val splits (defaults to torch backend)
- `eval_single`: evaluate perplexity for a single tokens dir (defaults to torch backend)
- `clean_tokens`: delete token and spectrogram artifacts

## Notes & Tips
- GPU strongly recommended. Ensure your PyTorch build matches your CUDA runtime.
- Audio I/O uses `soundfile` to avoid TorchCodec requirements in `torchaudio.load/save`.
- The tokenizer here is a simple VQ-style mock. For higher fidelity, substitute a pre-trained VQ-VAE or HuBERT+KMeans and keep the token I/O format consistent.
- For long sequences, increasing `SEQ_LEN` improves context but increases memory.

## Example One-Liners
- Tokenize, split, train (torch), and evaluate (torch):
```
make tokenize && make split \
&& python3 train.py --backend torch --use-tokens --tokens-dir processed/tokens_splits/train --val-tokens-dir processed/tokens_splits/val --save-dir checkpoints --batch-size 8 --epochs 10 --seq-len 512 --device cuda --n-layer 6 --n-head 8 --n-embd 512 \
&& python3 eval.py --backend torch --tokens-train processed/tokens_splits/train --tokens-val processed/tokens_splits/val --checkpoint checkpoints/best.pt --batch-size 8 --seq-len 512 --device cuda --n-layer 6 --n-head 8 --n-embd 512
```
- Evaluate a specific checkpoint (torch):
```
python3 eval.py --backend torch \
  --tokens-train processed/tokens_splits/train \
  --tokens-val processed/tokens_splits/val \
  --checkpoint checkpoints/cetacean_gpt_epoch10.pt \
  --device cuda --n-layer 6 --n-head 8 --n-embd 512
```
## Generate Sample WAVs (NumPy + soundfile)
If you need quick test audio without `torchaudio.save`, use:
```
python3 - <<'PY'
import os, numpy as np, soundfile as sf
sr=16000
os.makedirs('raw_sample', exist_ok=True)
for fname, hz in [('sine440.wav', 440), ('sine880.wav', 880)]:
  t = np.linspace(0, 1, sr, endpoint=False, dtype=np.float32)
  x = (0.2 * np.sin(2 * np.pi * hz * t)).astype(np.float32)
  sf.write(os.path.join('raw_sample', fname), x, sr)
print('WAVs written to raw_sample/')
PY
```
```
python eval.py --tokens-train processed/tokens_splits/train \
               --tokens-val processed/tokens_splits/val \
               --checkpoint checkpoints/cetacean_gpt_epoch10.pt
```
