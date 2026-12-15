"""CPU-only checks for the Omni-Comp3D benchmark protocol."""

import contextlib
import io
import json
import tempfile
import unittest
from collections import Counter
from pathlib import Path
from unittest.mock import patch

import run_lascomp_text_condition_omnicomp as omni


class OmniCompTest(unittest.TestCase):
    def setUp(self):
        self.jobs = omni.build_cases(Path("dataset"))

    def test_checkpoint_layouts(self):
        with tempfile.TemporaryDirectory() as directory, patch.object(omni, "ROOT", Path(directory)):
            for name, legacy, marker in (
                ("text-xlarge", "ckpt_text_xlarge", "pipeline.json"),
                ("image-large", "ckpt_image_large", "ckpts/ss_enc_conv3d_16l8_fp16.json"),
                ("clip", "ckpt_clip", "config.json"),
            ):
                for folder in (legacy, name):
                    expected = omni.ROOT / "ckpt" / folder
                    (expected / marker).parent.mkdir(parents=True)
                    (expected / marker).touch()
                    self.assertEqual(omni.checkpoint_dir(None, name, marker), expected.resolve())
                explicit = omni.ROOT / "custom"
                self.assertEqual(omni.checkpoint_dir(explicit, name, marker), explicit.resolve())

    def test_coverage(self):
        self.assertEqual(len(self.jobs), 180)
        self.assertEqual(len({job["id"] for job in self.jobs}), 180)
        self.assertEqual(len({job["points"] for job in self.jobs}), 180)
        self.assertEqual(len({job["gt"] for job in self.jobs}), 30)
        counts = Counter((job["dataset"], job["mode"]) for job in self.jobs)
        self.assertEqual(len(counts), 9)
        self.assertEqual(set(counts.values()), {20})
        excluded = {job["id"] for job in self.jobs if not job["table4_sample"]}
        self.assertEqual(
            excluded,
            {
                f"ycb_052_{pattern}_partial_{i}_rescale1"
                for pattern in ("random_crop", "semantic_part")
                for i in range(2)
            },
        )

    def test_dataset_weighting_and_units(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "results").mkdir()
            for job in self.jobs:
                cd = 0.03 if job["dataset"] == "ycb" else 0.0
                if not job["table4_sample"]:
                    cd = 0.33
                (root / "results" / (job["id"] + ".json")).write_text(json.dumps({"cd": cd, "emd": 2 * cd}))
            with contextlib.redirect_stdout(io.StringIO()):
                omni.summarize({"jobs": self.jobs}, root)
            report = (root / "report.txt").read_text()
            for mode in ("random_crop", "semantic_part"):
                self.assertIn(f"{mode} (60): 2.0000 / 4.0000", report)
                self.assertIn(f"{mode} (58): 1.0000 / 2.0000", report)
            self.assertEqual(report.count("single_scan (60): 1.0000 / 2.0000"), 2)


if __name__ == "__main__":
    unittest.main()
