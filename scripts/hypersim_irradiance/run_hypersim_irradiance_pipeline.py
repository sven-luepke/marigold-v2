#!/usr/bin/env python3
"""Build native Hypersim RGB/irradiance pairs using the Marigold IID splits."""

import argparse
import re
import runpy
import shutil
import tempfile
import time
import zipfile
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor, as_completed
from functools import cache
from pathlib import Path

import h5py
import numpy as np
import requests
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


class _Session(requests.Session):
    def request(self, *args, **kwargs):
        kwargs["timeout"] = (12, 50)
        # Reject servers that ignore Range before buffering an entire scene.
        kwargs["stream"] = True
        response = super().request(*args, **kwargs)
        if not response.ok or (
            "Range" in response.request.headers and response.status_code != 206
        ):
            response.close()
            response.raise_for_status()
            raise OSError(f"Expected a partial response for {response.url}")
        return response


@cache
def _load_downloader(path):
    # Reuse the pinned Hypersim downloader's scene index and seekable ZIP reader.
    downloader = runpy.run_path(str(path))
    urls = {Path(url).stem: url for url in downloader["URLS"]}

    class CachedWebFile(downloader["WebFile"]):
        start = -1
        buffer = b""

        def read(self, n=None):
            if n is None or n < 0:
                n = self.available()
            n = min(n, self.available())
            if n <= 0:
                return b""
            end = self.offset + n
            if self.offset < self.start or end > self.start + len(self.buffer):
                self.start = self.offset
                self.buffer = super().read(max(n, 8192))
                self.offset = self.start
                if len(self.buffer) < n:
                    raise OSError(f"Short range response for {self.url}")
            begin = self.offset - self.start
            self.offset = end
            return self.buffer[begin : begin + n]

    return urls, CachedWebFile


def _fetch_pair(archive, scene, rgb, raw):
    camera, frame = Path(rgb).stem.removeprefix("rgb_").split("_fr")
    prefix = f"{scene}/images/scene_{camera}_final_hdf5/frame.{frame}"
    paths = []
    for kind in ("color", "diffuse_illumination"):
        entry = archive.getinfo(f"{prefix}.{kind}.hdf5")
        # Fetch the local ZIP header and payload together. zipfile then reads
        # from the cache and verifies the entry's CRC.
        archive.fp.seek(entry.header_offset)
        archive.fp.read(entry.compress_size + 1024)
        path = raw / f"{camera}_{frame}_{kind}.hdf5"
        path.write_bytes(archive.read(entry))
        paths.append(path)
    return paths


def _download_and_convert(downloader, scene, pairs, raw, stage):
    urls, web_file = _load_downloader(downloader)
    done = 0
    for attempt in range(6):
        try:
            with (
                _Session() as session,
                zipfile.ZipFile(web_file(urls[scene], session)) as archive,
                ThreadPoolExecutor(max_workers=1) as pool,
            ):
                pending = pool.submit(_fetch_pair, archive, scene, pairs[done][0], raw)
                while done < len(pairs):
                    inputs = pending.result()
                    rgb, target = pairs[done]
                    # Overlap conversion with just one more pair per worker.
                    if done + 1 < len(pairs):
                        pending = pool.submit(
                            _fetch_pair, archive, scene, pairs[done + 1][0], raw
                        )
                    save_irradiance_pair(
                        *inputs, stage / Path(rgb).name, stage / Path(target).name
                    )
                    for path in inputs:
                        path.unlink()
                    done += 1
            return
        except (requests.RequestException, zipfile.BadZipFile, OSError) as exc:
            if attempt == 5 or done == len(pairs):
                raise
            print(f"Retrying {scene} at pair {done + 1} after {exc}")
            time.sleep(2**attempt)


def process_scene(args, folder: Path, pairs) -> None:
    destination = args.output_dir / folder
    destination.parent.mkdir(parents=True, exist_ok=True)
    # Publish a whole scene at once so a retry never overwrites an existing dataset.
    with (
        tempfile.TemporaryDirectory(dir=args.work_dir) as raw,
        tempfile.TemporaryDirectory(dir=destination.parent) as stage,
    ):
        _download_and_convert(
            args.selective_downloader, folder.name, pairs, Path(raw), Path(stage)
        )
        Path(stage).rename(destination)
    print(f"Built {folder} ({len(pairs)} pairs)", flush=True)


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
    # Separate processes avoid serializing HDF5 reads on h5py's global lock.
    scenes = sorted(pending, key=lambda folder: len(pending[folder]), reverse=True)
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        jobs = [
            pool.submit(process_scene, args, folder, pending[folder])
            for folder in scenes
        ]
        for job in as_completed(jobs):
            job.result()
    for split, pairs in splits.items():
        path = args.output_dir / f"hypersim_filtered_{split}.txt"
        path.write_text("".join(f"{rgb} {target}\n" for rgb, target in pairs))
    print(f"Ready: {len(splits['all'])} RGB/irradiance pairs in {args.output_dir}")


if __name__ == "__main__":
    main()
