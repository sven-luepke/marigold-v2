#!/usr/bin/env python3
"""Publish the inference files from a completed Marigold V2 irradiance run."""

import argparse
import json
from pathlib import Path

from huggingface_hub import CommitOperationAdd, HfApi
from omegaconf import OmegaConf
from safetensors import safe_open

WEIGHTS = "irradiance/trainables.safetensors"


def build_upload(run_dir: Path, repo_id: str, *, private: bool):
    cfg = OmegaConf.load(run_dir / "config.yaml")
    if (
        OmegaConf.select(cfg, "network_graph.RGBAlbedoPrediction.kwargs.output_key")
        != "irradiance_pred"
    ):
        raise ValueError("Expected an irradiance training run.")

    checkpoint = run_dir / "checkpoint" / "checkpoint-final" / "trainables.safetensors"
    if not checkpoint.is_file():
        raise FileNotFoundError(
            f"Missing final export at {checkpoint}. Has training finished?"
        )
    with safe_open(checkpoint, framework="pt") as tensors:
        keys = tensors.keys()
        if not any(
            k.startswith("Diffuser.") and ".lora_" in k for k in keys
        ) or not any(k.startswith("VAE.decoder.") for k in keys):
            raise ValueError("Expected both Diffuser LoRA and VAE decoder weights.")

    prefix = cfg.network_graph.QwenImageEdit2509Step.kwargs.prefix
    prompts = [
        f"qwen_text_embeddings/{prefix}_prompt_{kind}.pt" for kind in ("embeds", "mask")
    ]
    files = {WEIGHTS: checkpoint}
    for prompt in prompts:
        files[prompt] = Path(cfg.paths.embed_dir) / Path(prompt).name

    # Only these three files belong in the package. Never upload a run directory.
    operations = [
        CommitOperationAdd(path_in_repo=name, path_or_fileobj=path)
        for name, path in files.items()
    ]
    manifest = {
        "repo": repo_id,
        "private": private,
        "package_type": "inference_only_checkpoints",
        "checkpoint_file": "trainables.safetensors",
        "checkpoints": {"irradiance": {"weights_file": WEIGHTS}},
        "qwen_text_embeddings": {"files": prompts},
        "excluded_files": [
            "step_info.txt",
            "optimizer.bin",
            "scheduler.bin",
            "random_states_0.pkl",
        ],
        "files": {
            op.path_in_repo: {
                "size_bytes": op.upload_info.size,
                "sha256": op.upload_info.sha256.hex(),
            }
            for op in operations
        },
    }
    operations.append(
        CommitOperationAdd(
            path_in_repo="manifest.json",
            path_or_fileobj=(
                json.dumps(manifest, indent=2, sort_keys=True) + "\n"
            ).encode(),
        )
    )
    return operations


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run_dir", type=Path, required=True)
    parser.add_argument(
        "--repo_id",
        required=True,
        help="Existing model repo, e.g. OWNER/marigold-v2-irradiance",
    )
    parser.add_argument(
        "--dry_run",
        action="store_true",
        help="Print the proposed public manifest offline.",
    )
    args = parser.parse_args()
    if args.dry_run:
        operations = build_upload(args.run_dir, args.repo_id, private=False)
        print(operations[-1].path_or_fileobj.decode())
        return

    api = HfApi()
    api.auth_check(args.repo_id, write=True)
    info = api.model_info(args.repo_id)
    operations = build_upload(args.run_dir, args.repo_id, private=info.private)
    commit = api.create_commit(
        repo_id=args.repo_id,
        operations=operations,
        parent_commit=info.sha,
        commit_message="Publish Marigold V2 irradiance inference checkpoint and prompt embeddings",
    )
    print(commit.commit_url)


if __name__ == "__main__":
    main()
