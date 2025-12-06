import os
import shutil
import random
import argparse
from typing import List, Tuple


def list_token_files(tokens_dir: str) -> List[str]:
    return sorted([
        os.path.join(tokens_dir, f)
        for f in os.listdir(tokens_dir)
        if f.endswith('.pt') and os.path.isfile(os.path.join(tokens_dir, f))
    ])


def split_files(files: List[str], val_ratio: float, seed: int) -> Tuple[List[str], List[str]]:
    rng = random.Random(seed)
    files = files[:]
    rng.shuffle(files)
    n_val = max(1, int(len(files) * val_ratio)) if files else 0
    val = files[:n_val]
    train = files[n_val:]
    return train, val


def materialize(files: List[str], out_dir: str, mode: str = 'copy') -> None:
    os.makedirs(out_dir, exist_ok=True)
    for src in files:
        dst = os.path.join(out_dir, os.path.basename(src))
        if mode == 'link':
            # Use symlink if possible; fall back to copy if already exists or fails
            try:
                if os.path.exists(dst):
                    os.remove(dst)
                os.symlink(os.path.abspath(src), dst)
            except Exception:
                shutil.copy2(src, dst)
        else:
            shutil.copy2(src, dst)


def main():
    parser = argparse.ArgumentParser(description='Split token files into train/val folders')
    parser.add_argument('--tokens-dir', default='processed/tokens')
    parser.add_argument('--out-dir', default='processed/tokens_splits')
    parser.add_argument('--val-ratio', type=float, default=0.1)
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--mode', choices=['copy', 'link'], default='copy')
    args = parser.parse_args()

    files = list_token_files(args.tokens_dir)
    if not files:
        raise SystemExit(f'No .pt token files found in {args.tokens_dir}')

    train, val = split_files(files, args.val_ratio, args.seed)

    train_dir = os.path.join(args.out_dir, 'train')
    val_dir = os.path.join(args.out_dir, 'val')

    materialize(train, train_dir, mode=args.mode)
    materialize(val, val_dir, mode=args.mode)

    print(f'Total: {len(files)} | Train: {len(train)} | Val: {len(val)}')
    print(f'Train dir: {train_dir}')
    print(f'Val dir:   {val_dir}')


if __name__ == '__main__':
    main()
