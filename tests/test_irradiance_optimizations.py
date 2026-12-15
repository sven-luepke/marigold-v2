from importlib import import_module
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import patch

import torch
from diffusers.models.autoencoders.autoencoder_kl_qwenimage import QwenImageCausalConv3d

from marigoldv2.core.registry import REGISTRY
from marigoldv2.trainer.generic_trainer import GenericTrainer
from marigoldv2.util.config_resolvers import recursive_load_config

qwen = "marigoldv2.experiments.20260316_qwen_depth"
loader = import_module(f"{qwen}.component_loader")
graph = import_module(f"{qwen}.network_graph")


class SingleFrameConvTest(TestCase):
    def test_output_gradients_and_checkpoint_parameters(self):
        for kernel in (1, 3):
            with self.subTest(kernel=kernel):
                conv = QwenImageCausalConv3d(2, 3, kernel, padding=kernel // 2).double()
                fast = loader._SingleFrameConv(conv)
                self.assertIs(fast.weight, conv.weight)
                self.assertIs(fast.bias, conv.bias)
                conv.load_state_dict(fast.state_dict(), strict=True)
                x = torch.randn(2, 2, 1, 5, 7, dtype=torch.double, requires_grad=True)
                expected, actual = conv(x), fast(x)
                torch.testing.assert_close(actual, expected)
                inputs = (x, conv.weight, conv.bias)
                grad = torch.randn_like(expected)
                torch.testing.assert_close(
                    torch.autograd.grad(actual, inputs, grad),
                    torch.autograd.grad(expected, inputs, grad),
                )

    def test_temporal_input_and_cache(self):
        conv = QwenImageCausalConv3d(2, 3, 3, padding=1)
        fast = loader._SingleFrameConv(conv)
        x = torch.randn(1, 2, 3, 5, 7)
        torch.testing.assert_close(fast(x), conv(x))
        frame, history = x[:, :, -1:], x[:, :, :-1]
        torch.testing.assert_close(fast(frame, history), conv(frame, history))


class TrainingTest(TestCase):
    def test_compilation_is_opt_in_and_keeps_component_identity(self):
        cfg = recursive_load_config(
            "marigoldv2/experiments/qwen_irradiance/training_irradiance.yaml"
        )
        cfg.paths = cfg.paths.env_paths
        self.assertTrue(cfg.optimization.compile_qwen)
        for enabled in (True, False):
            if not enabled:
                del cfg.optimization.compile_qwen
            components = {}
            with (
                self.subTest(enabled=enabled),
                patch.dict(REGISTRY, cfg=cfg, network_components=components),
                patch.object(
                    loader.AutoencoderKLQwenImage, "from_pretrained"
                ) as make_vae,
                patch.object(
                    loader.QwenImageTransformer2DModel, "from_pretrained"
                ) as make_dit,
            ):
                loader.LoadQwenImageEditVAE()()
                loader.LoadQwenImageEditTransformerFlexible()()
                vae, dit = make_vae.return_value, make_dit.return_value
                self.assertIs(components["VAE"], vae)
                self.assertIs(components["Diffuser"], dit)
                if enabled:
                    vae.encoder.compile.assert_called_once_with(dynamic=False)
                    vae.decoder.compile.assert_called_once_with(dynamic=False)
                    dit.compile_repeated_blocks.assert_called_once_with(
                        dynamic=False, fullgraph=True
                    )
                else:
                    vae.encoder.compile.assert_not_called()
                    vae.decoder.compile.assert_not_called()
                    dit.compile_repeated_blocks.assert_not_called()

    def test_prompt_mask(self):
        cfg = SimpleNamespace(paths=SimpleNamespace(embed_dir="."))
        embeds = torch.zeros(1, 3, 4)
        for enabled, valid, omit in [
            (True, 1, True),
            (True, 0, False),
            (False, 1, False),
        ]:
            mask = torch.tensor([[1, 1, valid]])
            with (
                self.subTest(enabled=enabled, valid=valid),
                patch.dict(REGISTRY, cfg=cfg),
                patch.object(graph, "_torch_load_full", side_effect=[embeds, mask]),
            ):
                step = graph.QwenImageEdit2509Step({"omit_redundant_mask": enabled})
                if omit:
                    self.assertIsNone(step.prompt_mask_cpu)
                else:
                    torch.testing.assert_close(step.prompt_mask_cpu, mask.bool())

    def test_logged_norm_skips_missing_gradients_and_preserves_clipping(self):
        params = [torch.nn.Parameter(torch.zeros(2)) for _ in range(3)]
        self.assertEqual(GenericTrainer._compute_grad_norm(params), 0.0)
        params[0].grad = torch.tensor([3.0, 0.0])
        params[2].grad = torch.tensor([0.0, 4.0])
        self.assertEqual(GenericTrainer._compute_grad_norm(params), 5.0)
        torch.nn.utils.clip_grad_norm_(params, 1.0)
        self.assertAlmostEqual(GenericTrainer._compute_grad_norm(params), 1.0, places=5)
