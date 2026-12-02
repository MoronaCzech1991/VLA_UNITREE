"""Cache pretrained SmolVLA sensor embeddings for offline G1 adapter training."""

import argparse
from pathlib import Path

import numpy as np
import torch

from box_colors import box_request
from g1_vla import BASE_ID, PROCESSOR_ID, Encoder
from training.prompts import EXAMPLES


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", type=Path)
    parser.add_argument("--device", choices=("cpu", "cuda:0"), default="cuda:0")
    parser.add_argument("--base-model", default=BASE_ID)
    parser.add_argument("--processor", default=PROCESSOR_ID)
    args = parser.parse_args()
    torch.set_num_threads(3)
    encoder = Encoder(args.device, args.base_model, args.processor)
    np.savez(
        args.dataset / "lang.npz",
        **{p: encoder.language(box_request(p)[0]).cpu().numpy()[0] for texts in EXAMPLES.values() for p in texts},
    )
    for path in sorted(args.dataset.glob("*-*.npz")):
        dest = path.with_suffix(".features.npy")
        if dest.exists():
            continue
        with np.load(path, allow_pickle=False) as data:
            frames = data["rgb"]
        chunks = [
            encoder.vision(frames[i : i + 16]).cpu().numpy() for i in range(0, len(frames), 16)
        ]
        tmp = dest.with_suffix(".tmp.npy")
        np.save(tmp, np.concatenate(chunks))
        tmp.replace(dest)
        print(dest, flush=True)


if __name__ == "__main__":
    main()
