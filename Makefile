SHELL := /bin/bash
.DEFAULT_GOAL := help

# Defaults can be overridden by config.env or environment
PY ?= python
RAW_DIR ?= raw
TOKENS_DIR ?= processed/tokens
SPECTRO_DIR ?= processed/spectrograms
SPLITS_DIR ?= processed/tokens_splits
CHECKPOINT_DIR ?= checkpoints
TOKENIZER_CKPT ?= checkpoints/tokenizer.pt
CHECKPOINT ?= checkpoints/best.pt
SR ?= 16000
BATCH_SIZE ?= 8
EPOCHS ?= 50
SEQ_LEN ?= 512
LR ?= 3e-4
PATIENCE ?= 5
VAL_RATIO ?= 0.1
SEED ?= 42
SPLIT_MODE ?= copy
BACKEND ?= torch
DEVICE ?= cuda
PRECISION ?= fp32
N_LAYER ?= 6
N_HEAD ?= 8
N_EMBD ?= 512

-include config.env

.PHONY: help setup tokenize split train_raw train_tokens eval_single eval_splits clean_tokens

help:
	@echo "Targets:"
	@echo "  setup          - Install Python dependencies"
	@echo "  tokenize       - Generate tokens and spectrograms from WAVs"
	@echo "  split          - Split tokens into train/val folders"
	@echo "  train_raw      - Train from raw audio (on-the-fly tokenization)"
	@echo "  train_tokens   - Train from precomputed tokens (fast path)"
	@echo "  eval_single    - Evaluate perplexity on a single tokens dir"
	@echo "  eval_splits    - Evaluate perplexity on train + val splits"
	@echo "  clean_tokens   - Remove processed tokens/spectrograms/splits"

setup:
	$(PY) -m pip install -U pip
	# Install torch/torchaudio from your CUDA/CPU index separately if needed
	$(PY) -m pip install librosa transformers vector-quantize-pytorch soundfile

tokenize:
	@mkdir -p $(TOKENS_DIR) $(SPECTRO_DIR) $(CHECKPOINT_DIR)
	$(PY) generate_tokens.py \
		--raw-dir $(RAW_DIR) \
		--tokens-dir $(TOKENS_DIR) \
		--spectrograms-dir $(SPECTRO_DIR) \
		--tokenizer-ckpt $(TOKENIZER_CKPT) \
		--sr $(SR)

split:
	@mkdir -p $(SPLITS_DIR)
	$(PY) split_tokens.py \
		--tokens-dir $(TOKENS_DIR) \
		--out-dir $(SPLITS_DIR) \
		--val-ratio $(VAL_RATIO) \
		--seed $(SEED) \
		--mode $(SPLIT_MODE)

train_raw:
	@mkdir -p $(CHECKPOINT_DIR)
	$(PY) train.py \
		--backend $(BACKEND) \
		--data-dir $(RAW_DIR) \
		--val-data-dir $(RAW_DIR)_val \
		--tokenizer-ckpt $(TOKENIZER_CKPT) \
		--save-dir $(CHECKPOINT_DIR) \
		--batch-size $(BATCH_SIZE) \
		--epochs $(EPOCHS) \
		--seq-len $(SEQ_LEN) \
		--lr $(LR) \
		--sr $(SR) \
		--patience $(PATIENCE) \
		--device $(DEVICE) \
		--precision $(PRECISION) \
		--n-layer $(N_LAYER) \
		--n-head $(N_HEAD) \
		--n-embd $(N_EMBD)

train_tokens:
	@mkdir -p $(CHECKPOINT_DIR)
	$(PY) train.py \
		--use-tokens \
		--backend $(BACKEND) \
		--tokens-dir $(SPLITS_DIR)/train \
		--val-tokens-dir $(SPLITS_DIR)/val \
		--save-dir $(CHECKPOINT_DIR) \
		--batch-size $(BATCH_SIZE) \
		--epochs $(EPOCHS) \
		--seq-len $(SEQ_LEN) \
		--lr $(LR) \
		--patience $(PATIENCE) \
		--device $(DEVICE) \
		--precision $(PRECISION) \
		--n-layer $(N_LAYER) \
		--n-head $(N_HEAD) \
		--n-embd $(N_EMBD)

eval_single:
	$(PY) eval.py \
		--tokens-dir $(TOKENS_DIR) \
		--checkpoint $(CHECKPOINT) \
		--batch-size $(BATCH_SIZE) \
		--seq-len $(SEQ_LEN) \
		--backend $(BACKEND) \
		--device $(DEVICE) \
		--n-layer $(N_LAYER) \
		--n-head $(N_HEAD) \
		--n-embd $(N_EMBD)

eval_splits:
	$(PY) eval.py \
		--tokens-train $(SPLITS_DIR)/train \
		--tokens-val $(SPLITS_DIR)/val \
		--checkpoint $(CHECKPOINT) \
		--batch-size $(BATCH_SIZE) \
		--seq-len $(SEQ_LEN) \
		--backend $(BACKEND) \
		--device $(DEVICE) \
		--n-layer $(N_LAYER) \
		--n-head $(N_HEAD) \
		--n-embd $(N_EMBD)

clean_tokens:
	rm -rf $(TOKENS_DIR) $(SPECTRO_DIR) $(SPLITS_DIR)
