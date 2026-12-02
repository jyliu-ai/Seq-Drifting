"""Small inference assets: original raw token embeddings and matching tokenizer."""
import hashlib
import json
import os
from pathlib import Path

import torch

from .checkpoint import DEFAULT_REPO

ASSET_FORMAT = "seqdrift_embeddings_v1"
TASK_FOLDERS = {"wmt14_de_en": "embeddings/wmt14_de_en", "xsum": "embeddings/xsum"}


def tensor_sha256(tensor):
    return hashlib.sha256(tensor.detach().cpu().contiguous().numpy().tobytes()).hexdigest()


def resolve_assets(dataset, location=""):
    if dataset not in TASK_FOLDERS:
        raise ValueError(f"no release embeddings configured for {dataset}")
    if location and Path(location).is_dir():
        return Path(location)
    if location:
        if not location.startswith("hf://"):
            raise FileNotFoundError(f"embedding directory not found: {location}")
        parts = location[5:].split("/", 2)
        if len(parts) != 3 or not parts[2]:
            raise ValueError("expected hf://owner/repository/subfolder")
        repo, folder = "/".join(parts[:2]), parts[2].rstrip("/")
    else:
        repo, folder = os.environ.get("HF_REPO", DEFAULT_REPO), TASK_FOLDERS[dataset]
    from huggingface_hub import snapshot_download
    snapshot = snapshot_download(repo_id=repo,
        revision=os.environ.get("HF_REVISION", "main"), allow_patterns=[f"{folder}/*"])
    path = Path(snapshot) / folder
    if not (path / "embedding_config.json").is_file():
        raise FileNotFoundError(
            f"Missing {repo}/{folder}. Upload the embedding assets, pass --embedding-dir "
            "to an exported local bundle, or pass --teacher to the original full teacher.")
    return path


def load_seq2seq_assets(cfg, device, location="", decode_mask="legacy"):
    from safetensors.torch import load_file
    from transformers import AutoTokenizer
    from models.embeddings import FrozenEmbedder

    path = resolve_assets(cfg.dataset_name, location)
    meta = json.loads((path / "embedding_config.json").read_text(encoding="utf-8"))
    if meta.get("format") != ASSET_FORMAT or meta.get("dataset") != cfg.dataset_name:
        raise ValueError(f"embedding bundle format or task mismatch: {path}")
    tok_path = path / "tokenizer.json"
    if hashlib.sha256(tok_path.read_bytes()).hexdigest() != meta["tokenizer_sha256"]:
        raise ValueError("tokenizer.json does not match the exported embedding bundle")
    tensors = load_file(str(path / "embeddings.safetensors"), device="cpu")
    weight = tensors["weight"]
    if weight.dtype != torch.float32 or list(weight.shape) != meta["shape"]:
        raise ValueError("expected the original fp32 embedding matrix and saved shape")
    if tensor_sha256(weight) != meta["weight_sha256"]:
        raise ValueError("embedding matrix SHA256 does not match the bundle metadata")
    tokenizer = AutoTokenizer.from_pretrained(path, local_files_only=True)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    if len(tokenizer) != weight.shape[0] or tokenizer.eos_token_id != meta["eos_token_id"]:
        raise ValueError("embedding vocabulary or EOS id does not match the tokenizer")
    expected_dim = getattr(cfg, "embed_dim", 0)
    if expected_dim and expected_dim != weight.shape[1]:
        raise ValueError("embedding width does not match the generator checkpoint")
    mask = None
    if decode_mask == "training":
        if "training_forbid_mask" not in tensors:
            raise ValueError("bundle has no training decode mask; use --decode-mask legacy")
        mask = tensors["training_forbid_mask"]
    elif decode_mask != "legacy":
        raise ValueError("decode mask must be legacy or training")
    print(f"[embedding] {path} shape={tuple(weight.shape)} decode_mask={decode_mask}")
    embedder = FrozenEmbedder(cfg, tokenizer, device, embedding_weight=weight, decode_mask=mask)
    return embedder, tokenizer
