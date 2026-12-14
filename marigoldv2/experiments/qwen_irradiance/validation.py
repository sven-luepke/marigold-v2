from importlib import import_module

import cv2
import numpy as np

from marigoldv2.core.registry import register

albedo = import_module("marigoldv2.experiments.20260803_qwen_albedo.validation")


@register("validation_steps")
class ComputeIrradianceMetrics:
    def __call__(self, batch):
        for pred, gt, mask in zip(
            batch["out"]["irradiance_pred"], batch["irradiance_gt"], batch["valid_mask"]
        ):
            values = albedo.albedo_metric_values(pred, gt, mask)
            if values is not None:
                for name, value in values.items():
                    batch["metric_tracker"].update(
                        name.replace("albedo_", "irradiance_"), value
                    )
        return batch


@register("validation_steps")
class VisualizeIrradianceComparison:
    def __call__(self, batch):
        folder = "irradiance_comparison"
        output = albedo._output_dir(batch, folder)
        for i, pred in enumerate(batch["out"]["irradiance_pred"]):
            gt = batch["irradiance_gt"][i]
            mask = batch["valid_mask"][i]
            panels = [
                albedo._title_panel(
                    albedo._rgb_image(batch["rgb_norm"][i]), "Input RGB"
                ),
                albedo._title_panel(albedo._rgb_image(gt, mask), "Irradiance GT"),
                albedo._title_panel(
                    albedo._rgb_image(pred, mask), "Irradiance prediction"
                ),
                albedo._title_panel(
                    albedo._error_rgb(pred, gt, mask, 1.0), "Absolute error (0-1)"
                ),
            ]
            path = output / f"{albedo._base_name(batch, i, 'rgb_path')}.png"
            cv2.imwrite(str(path), np.concatenate(panels, axis=1))
            albedo._record(batch, folder, path, i)
        return batch
