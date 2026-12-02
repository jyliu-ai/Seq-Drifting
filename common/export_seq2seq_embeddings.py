"""Export a task's original input embeddings and tokenizer for teacher-free inference."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import torch
from safetensors.torch import save_file
from transformers import AutoModelForCausalLM, AutoTokenizer

from .seq2seq_assets import ASSET_FORMAT, tensor_sha256


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--teacher", required=True)
    parser.add_argument("--dataset", required=True, choices=["wmt14_de_en", "xsum"])
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument("--training-mask", type=Path,
                        help="optional historical boolean forbid mask exported during training")
    args = parser.parse_args()
    if args.output_dir.exists() and any(args.output_dir.iterdir()):
        parser.error("output directory must be new or empty")
    tokenizer = AutoTokenizer.from_pretrained(args.teacher)
    model = AutoModelForCausalLM.from_pretrained(args.teacher, torch_dtype=torch.float32)
    weight = model.get_input_embeddings().weight.detach().cpu().float().contiguous()
    if weight.shape[0] != len(tokenizer):
        raise ValueError("teacher embedding vocabulary does not match its tokenizer")
    tensors = {"weight": weight}
    if args.training_mask:
        mask = np.load(args.training_mask, allow_pickle=False)
        if mask.dtype != np.bool_ or mask.shape != (weight.shape[0],):
            raise ValueError("training mask must be a boolean vector matching the vocabulary")
        tensors["training_forbid_mask"] = torch.from_numpy(mask.copy())
    args.output_dir.mkdir(parents=True, exist_ok=True)
    tokenizer.save_pretrained(args.output_dir)
    tokenizer_json = args.output_dir / "tokenizer.json"
    if not tokenizer_json.is_file():
        raise ValueError("export requires a fast tokenizer with tokenizer.json")
    save_file(tensors, str(args.output_dir / "embeddings.safetensors"))
    meta = {"format": ASSET_FORMAT, "dataset": args.dataset, "shape": list(weight.shape),
            "dtype": "float32", "weight_sha256": tensor_sha256(weight),
            "tokenizer_sha256": hashlib.sha256(tokenizer_json.read_bytes()).hexdigest(),
            "eos_token_id": tokenizer.eos_token_id,
            "has_training_decode_mask": "training_forbid_mask" in tensors}
    (args.output_dir / "embedding_config.json").write_text(
        json.dumps(meta, indent=2) + "\n", encoding="utf-8")
    print(f"Exported {args.dataset}: {args.output_dir} shape={tuple(weight.shape)}")
    print(f"Raw embedding SHA256: {meta['weight_sha256']}")


if __name__ == "__main__":
    main()
