#!/usr/bin/env python3
"""Build native Hypersim RGB/irradiance pairs using the Marigold IID splits."""

import argparse
import re
import shutil
import subprocess
import sys
import tempfile
import time
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import h5py
import numpy as np
from PIL import Image


def read_rgb(source: Path) -> np.ndarray:
    with h5py.File(source, "r") as handle:
        if "dataset" not in handle:
            raise ValueError(f"{source}: missing HDF5 dataset")
        rgb = np.asarray(handle["dataset"])
    if rgb.ndim != 3 or rgb.shape[-1] != 3:
        raise ValueError(f"{source}: expected HWC RGB, got {rgb.shape}")
    return rgb


def pbr_neutral(rgb: np.ndarray) -> np.ndarray:
    """Khronos PBR Neutral, linear Rec. 709 in and out at unit exposure.

    https://github.com/KhronosGroup/ToneMapping/blob/main/PBR_Neutral/README.md
    """
    color = np.maximum(rgb.astype(np.float32), 0.0)
    x = np.minimum(color.min(axis=-1, keepdims=True), 0.08)
    color -= x - 6.25 * x * x
    peak = color.max(axis=-1)
    highlights = peak > 0.76
    p = peak[highlights, None]
    compressed = 1.0 - 0.24**2 / (p - 0.52)
    saturation = 1.0 / (1.0 + 0.15 * (p - compressed))
    color[highlights] = compressed * (1.0 + saturation * (color[highlights] / p - 1.0))
    return color


def save_irradiance_pair(
    color_path: Path, illumination_path: Path, png_path: Path, target_path: Path
) -> None:
    color = read_rgb(color_path)
    illumination = read_rgb(illumination_path)
    if color.shape != (768, 1024, 3) or illumination.shape != color.shape:
        raise ValueError(
            f"{color_path}: expected native RGB and irradiance, "
            f"got {color.shape} and {illumination.shape}"
        )
    # The NPY reader masks non-finite targets. RGB must depend on color alone.
    invalid_rgb = ~np.isfinite(color).all(axis=-1)
    color[invalid_rgb] = 0
    illumination[invalid_rgb | ~np.isfinite(illumination).all(axis=-1)] = np.nan
    linear = pbr_neutral(color)
    srgb = np.where(
        linear <= 0.0031308, 12.92 * linear, 1.055 * linear ** (1 / 2.4) - 0.055
    )
    Image.fromarray(np.rint(srgb * 255).astype(np.uint8)).save(png_path)
    np.save(
        target_path, pbr_neutral(illumination).astype(np.float16), allow_pickle=False
    )


def load_splits(directory: Path):
    files = {
        "train": "hypersim_train_filtered.txt",
        "test": "hypersim_test.txt",
        "val": "hypersim_val.txt",
        "vis": "hypersim_vis.txt",
    }
    splits = {}
    for split, filename in files.items():
        pairs = []
        for line in (directory / filename).read_text().splitlines():
            if not line.strip():
                continue
            rgb = line.split()[0]
            if not re.fullmatch(
                r"(train|val|test)/ai_\d{3}_\d{3}/rgb_cam_\d{2}_fr\d{4}\.png", rgb
            ):
                raise ValueError(f"Unexpected IID path in {filename}: {rgb}")
            target = rgb.replace("/rgb_", "/irradiance_").removesuffix(".png") + ".npy"
            pairs.append((rgb, target))
        splits[split] = pairs
    splits["all"] = splits["train"] + splits["test"]
    canonical = set(splits["all"])
    if not canonical or len(canonical) != len(splits["all"]):
        raise ValueError("Empty or duplicate IID samples")
    if not canonical.issuperset(splits["val"] + splits["vis"]):
        raise ValueError(
            "IID validation or visualization sample missing from train/test"
        )
    return splits


def download_scene(args, scene: str, raw: Path) -> None:
    for modality in ("color", "diffuse_illumination"):
        command = [
            sys.executable,
            str(args.selective_downloader),
            "--directory",
            str(raw),
            "--scene",
            scene,
            "--contains",
            f".{modality}.hdf5",
            "--overwrite",
            "--silent",
        ]
        for attempt in range(5):
            try:
                subprocess.run(command, check=True)
                break
            except subprocess.CalledProcessError:
                if attempt == 4:
                    raise
                time.sleep(5 * 2**attempt)


def process_scene(args, folder: Path, pairs) -> None:
    destination = args.output_dir / folder
    destination.parent.mkdir(parents=True, exist_ok=True)
    # Publish a whole scene at once so a retry never overwrites an existing dataset.
    with (
        tempfile.TemporaryDirectory(dir=args.work_dir) as raw,
        tempfile.TemporaryDirectory(dir=destination.parent) as stage,
    ):
        download_scene(args, folder.name, Path(raw))
        images = Path(raw) / folder.name / "images"
        for rgb, target in pairs:
            camera, frame = Path(rgb).stem.removeprefix("rgb_").split("_fr")
            source = images / f"scene_{camera}_final_hdf5"
            save_irradiance_pair(
                source / f"frame.{frame}.color.hdf5",
                source / f"frame.{frame}.diffuse_illumination.hdf5",
                Path(stage) / Path(rgb).name,
                Path(stage) / Path(target).name,
            )
        Path(stage).rename(destination)
    print(f"Built {folder} ({len(pairs)} pairs)")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--selective-downloader", type=Path, required=True)
    parser.add_argument("--filtered-list-dir", type=Path, required=True)
    parser.add_argument("--work-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=16)
    args = parser.parse_args()
    if not args.selective_downloader.is_file():
        parser.error("Missing Hypersim selective downloader")
    splits = load_splits(args.filtered_list_dir)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    args.work_dir.mkdir(parents=True, exist_ok=True)
    pending = defaultdict(list)
    for pair in splits["all"]:
        folder = Path(pair[0]).parent
        if (args.output_dir / folder).exists():
            for name in pair:
                path = args.output_dir / name
                if not path.is_file() or not path.stat().st_size:
                    raise RuntimeError(
                        f"Incomplete or unrelated dataset, missing {path}"
                    )
        else:
            pending[folder].append(pair)

    required = sum(map(len, pending.values())) * 768 * 1024 * 3 * (1 + 2)
    if shutil.disk_usage(args.output_dir).free < required:
        raise RuntimeError(f"Need {required / 1e9:.0f} GB free under {args.output_dir}")
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        jobs = [
            pool.submit(process_scene, args, folder, pairs)
            for folder, pairs in pending.items()
        ]
        for job in jobs:
            job.result()
    for split, pairs in splits.items():
        path = args.output_dir / f"hypersim_filtered_{split}.txt"
        path.write_text("".join(f"{rgb} {target}\n" for rgb, target in pairs))
    print(f"Ready: {len(splits['all'])} RGB/irradiance pairs in {args.output_dir}")


if __name__ == "__main__":
    main()
