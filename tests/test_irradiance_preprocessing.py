import io
import zipfile
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch

import requests

from scripts.hypersim_irradiance import run_hypersim_irradiance_pipeline as builder


class IrradiancePreprocessingTest(TestCase):
    def test_prefetch_retries_only_failed_pair(self):
        data = io.BytesIO()
        scene = "ai_001_001"
        pairs = []
        with zipfile.ZipFile(data, "w") as archive:
            for index in range(3):
                frame = f"{index:04d}"
                pairs.append(
                    (f"rgb_cam_00_fr{frame}.png", f"irradiance_cam_00_fr{frame}.npy")
                )
                for kind in ("color", "diffuse_illumination"):
                    archive.writestr(
                        f"{scene}/images/scene_cam_00_final_hdf5/frame.{frame}.{kind}.hdf5",
                        f"{frame} {kind}",
                    )

        fetched, converted = [], []
        fetch_pair = builder._fetch_pair

        def fetch(archive, scene, rgb, raw):
            fetched.append(rgb)
            if len(fetched) == 2:
                raise requests.Timeout()
            return fetch_pair(archive, scene, rgb, raw)

        def convert(color, illumination, rgb, target):
            frame = rgb.stem[-4:]
            self.assertEqual(color.read_text(), f"{frame} color")
            self.assertEqual(illumination.read_text(), f"{frame} diffuse_illumination")
            converted.append((rgb.name, target.name))

        def web_file(url, session):
            return io.BytesIO(data.getvalue())

        with (
            TemporaryDirectory() as temp,
            patch.object(
                builder,
                "_load_downloader",
                return_value=({scene: "scene.zip"}, web_file),
            ),
            patch.object(builder, "_fetch_pair", side_effect=fetch),
            patch.object(builder, "save_irradiance_pair", side_effect=convert),
            patch.object(builder.time, "sleep"),
        ):
            builder._download_and_convert(None, scene, pairs, Path(temp), Path(temp))
            self.assertFalse(list(Path(temp).iterdir()))
        self.assertEqual(converted, pairs)
        self.assertEqual(fetched, [pairs[i][0] for i in (0, 1, 1, 2)])
