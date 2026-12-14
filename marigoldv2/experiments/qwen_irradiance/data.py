from importlib import import_module
from pathlib import Path

from marigoldv2.core.registry import register

albedo = import_module("marigoldv2.experiments.20260803_qwen_albedo.data")


@register("manifest_transform")
class LoadHypersimIrradianceManifest(albedo.LoadHypersimAlbedoManifest):
    """Reuse the IID split checks and deterministic albedo holdout."""

    @staticmethod
    def _check_pair(rgb_path, target_path):
        frame = rgb_path.stem.removeprefix("rgb_")
        if target_path.name != f"irradiance_{frame}.npy":
            raise ValueError(
                f"RGB/irradiance frame mismatch: {rgb_path}, {target_path}"
            )

    def __call__(self, manifest):
        for key, entry in super().__call__({}).items():
            key = key.replace("hypersim_albedo_", "hypersim_irradiance_", 1)
            if key in manifest:
                raise ValueError(f"Duplicate manifest key: {key}")
            # The shared RGB preview writer splits paths on forward slashes.
            entry["rgb_path"] = Path(entry["rgb_path"]).as_posix()
            entry["irradiance_path"] = entry.pop("albedo_path")
            manifest[key] = entry
        return manifest
