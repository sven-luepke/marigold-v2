import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase

import torch
from omegaconf import OmegaConf
from safetensors.torch import save_file

from marigoldv2.util.config_resolvers import recursive_load_config
from scripts.infer import MODALITIES, _build_config
from scripts.upload_irradiance import build_upload


class IrradianceUploadTest(TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.run = Path(temp.name)
        self.cfg = recursive_load_config(
            "marigoldv2/experiments/qwen_irradiance/training_irradiance.yaml"
        )
        self.cfg.paths = self.cfg.paths.env_paths
        self.cfg.paths.embed_dir = str(self.run)
        OmegaConf.save(self.cfg, self.run / "config.yaml")
        self.checkpoint = (
            self.run / "checkpoint/checkpoint-final/trainables.safetensors"
        )
        self.checkpoint.parent.mkdir(parents=True)

    def test_inference_package(self):
        save_file(
            {
                "Diffuser.img_in.lora_A.default.weight": torch.ones(1),
                "VAE.decoder.conv_in.weight": torch.ones(1),
            },
            self.checkpoint,
        )
        (self.checkpoint.parent / "optimizer.bin").write_bytes(b"ignored")
        prefix = MODALITIES["irradiance"]["embed_prefix"]
        prompts = [f"{prefix}_prompt_{kind}.pt" for kind in ("embeds", "mask")]
        for name in prompts:
            (self.run / name).write_bytes(name.encode())

        operations = build_upload(self.run, "owner/model", private=False)
        files = {op.path_in_repo: op.path_or_fileobj for op in operations}
        manifest = json.loads(files.pop("manifest.json"))
        expected = ["irradiance/trainables.safetensors"] + [
            f"qwen_text_embeddings/{name}" for name in prompts
        ]
        self.assertCountEqual(files, expected)
        self.assertEqual(
            manifest["checkpoints"]["irradiance"]["weights_file"], expected[0]
        )
        self.assertEqual(manifest["qwen_text_embeddings"]["files"], expected[1:])
        for name, path in files.items():
            data = Path(path).read_bytes()
            self.assertEqual(
                manifest["files"][name],
                {
                    "size_bytes": len(data),
                    "sha256": hashlib.sha256(data).hexdigest(),
                },
            )

    def test_requires_final_checkpoint_with_decoder(self):
        with self.assertRaises(FileNotFoundError):
            build_upload(self.run, "owner/model", private=False)
        save_file(
            {"Diffuser.img_in.lora_A.default.weight": torch.ones(1)}, self.checkpoint
        )
        with self.assertRaisesRegex(ValueError, "VAE decoder"):
            build_upload(self.run, "owner/model", private=False)

    def test_inference_matches_training(self):
        cfg = _build_config(
            self.run, self.run, "irradiance", "checkpoint", None, None, 2025
        )
        self.assertEqual(
            cfg["optimization"]["quantization"]["level"],
            self.cfg.optimization.quantization.level,
        )
        graph = cfg["network_graph"]
        self.assertEqual(
            graph["QwenImageEdit2509Step"]["kwargs"]["prefix"],
            self.cfg.network_graph.QwenImageEdit2509Step.kwargs.prefix,
        )
        output = graph["FolderRGBAlbedoPrediction"]["kwargs"]
        self.assertEqual(output["output_key"], "out/irradiance_pred")
        self.assertEqual(output["output_color_space"], "linear")
