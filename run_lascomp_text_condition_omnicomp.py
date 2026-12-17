#!/usr/bin/env python3
"""Evaluate text-conditioned LaS-Comp on Omni-Comp3D.

See docs/omnicomp.md for installation, downloads and the evaluation protocol.
Run --dry-run first to check the benchmark inputs without a GPU.
"""

import argparse
from collections import defaultdict
import contextlib
import csv
import fcntl
import hashlib
import json
import math
import os
from pathlib import Path
from statistics import mean
from time import perf_counter


PATTERNS = ("single_scan", "random_crop", "semantic_part")
METRICS = ("cd", "emd")
ROOT = Path(__file__).resolve().parent
# SHA-256 of the original float32 (partial, GT) arrays in sorted case ID order.
INPUT_SHA256 = "a65923589586beebcce84be73146dd6dd641c6fc05bdda7caac983da7f609a25"
N_POINTS = 16384
PARAMETERS = {
    "model_seed": 1,
    "open3d_seed": 1,
    "alpha_eta": 0.02,
    "optimization_step": 1,
    "lr_sample": 1e-5,
}
PROMPTS = {
    "redwood": {
        "08310": "A bench with a backrest and four legs",
        "01027": "A bicycle with a helmet on it",
        "01833": "A convertible sports car",
        "09862": "A rocking chair",
        "07089": "A motorcycle with detailed body and wheels",
        "01032": "A stone vase containing red flowers",
        "07155": "A sign with a rectangular board and four supporting legs",
        "08719": "A large cushioned sofa with several pillows on it",
        "09643": "A desk with curved surfaces and metal legs",
        "01382": "A cylindrical trash bin with a wide open top and a flared rim",
    },
    "synthetic": {
        "Robot": "A concise white Gundam robot with wings",
        "Statue": "A buddha Statue",
        "Dinosaur": "A Tyrannosaurus rex",
        "Glass": "A pair of black-framed sunglasses",
        "Guitar": "An acoustic guitar",
        "Headphone": "A red pair of headphones",
        "Laptop": "A laptop with a pink screen and edges",
        "Shoe": "A sports shoe with a textured sole and a heel loop",
        "Toilet": "A white toilet with a lid and an attached pipe",
        "Torch": "A silver cylindrical tube or pipe",
    },
    "ycb": {
        "003": "A cracker box",
        "006": "A mustard bottle",
        "011": "A banana",
        "021": "A bleach cleanser",
        "027": "A skillet",
        "035": "A power drill",
        "052": "A clamp with curved arms",
        "056": "A tennis ball",
        "070": "A container with a circular lid",
        "076": "A rectangular timer",
    },
}
MESH_MODEL_KEYS = (
    "sparse_structure_encoder",
    "sparse_structure_decoder",
    "sparse_structure_flow_model",
    "slat_decoder_mesh",
    "slat_flow_model",
)
SPARSE_PARAMS = {"denoise": {"steps": 100, "cfg_strength": 0.0, "cfg_interval": [0.0, 1.0]}}
SLAT_PARAMS = {
    "steps": 25,
    "cfg_strength": 0.0,
    "cfg_interval": [0.0, 1.0],
    "rescale_t": 3.0,
}


def checkpoint_dir(override, name, marker):
    """Prefer explicit paths, then the README layout, then older LaS-Comp names."""
    if override is not None:
        return override.resolve()
    default = ROOT / "ckpt" / name
    legacy = ROOT / "ckpt" / ("ckpt_" + name.replace("-", "_"))
    if not (default / marker).exists() and (legacy / marker).exists():
        return legacy.resolve()
    return default.resolve()


def load_config(options):
    checkpoint = checkpoint_dir(options.checkpoint, "text-xlarge", "pipeline.json")
    config_file = checkpoint / "pipeline.json"
    if not config_file.is_file():
        raise FileNotFoundError(
            f"Download TRELLIS-text-xlarge and point --checkpoint at its directory. Missing {config_file}"
        )
    args = json.loads(config_file.read_text())["args"]
    image_dir = checkpoint_dir(options.image_checkpoint, "image-large", "ckpts/ss_enc_conv3d_16l8_fp16.json")
    # Official text-xlarge omits the encoder and points to shared image-large decoders.
    model_refs = {"sparse_structure_encoder": "ckpts/ss_enc_conv3d_16l8_fp16", **args["models"]}
    model_paths = {}
    for key in MESH_MODEL_KEYS:
        value = Path(model_refs[key])
        candidates = [image_dir / "ckpts" / value.name, checkpoint / "ckpts" / value.name]
        if key.endswith("flow_model"):
            candidates.reverse()
        prefix = next(
            (p for p in candidates if Path(f"{p}.json").is_file() and Path(f"{p}.safetensors").is_file()),
            None,
        )
        if prefix is None:
            raise FileNotFoundError(
                f"Missing {value.name}.json or {value.name}.safetensors for {key}. "
                "Check --checkpoint and --image-checkpoint."
            )
        model_paths[key] = str(prefix.resolve())

    clip = checkpoint_dir(options.clip_checkpoint, "clip", "config.json")
    for filename in ("config.json", "model.safetensors", "tokenizer.json", "tokenizer_config.json"):
        if not (clip / filename).is_file():
            raise FileNotFoundError(f"Missing {clip / filename}. Run python scripts/download_omnicomp.py")

    data_root = (options.data_root or ROOT / "samples" / "omni_comp3d").resolve()
    if (data_root / "Omni-Comp3D" / "redwood_preprocessed").is_dir():
        data_root = data_root / "Omni-Comp3D"
    cases = build_cases(data_root)
    if options.case:
        unknown = set(options.case) - {case["id"] for case in cases}
        if unknown:
            raise ValueError(f"Unknown case IDs: {', '.join(sorted(unknown))}")
        cases = [case for case in cases if case["id"] in options.case]
    return {
        **PARAMETERS,
        "rescale_t": 1.0,
        "sparse_sampler": SPARSE_PARAMS,
        "slat_sampler": SLAT_PARAMS,
        "checkpoint": str(checkpoint),
        "checkpoint_sha256": hashlib.sha256(config_file.read_bytes()).hexdigest(),
        "model_paths": model_paths,
        "clip": str(clip),
        "data_root": str(data_root),
        "jobs": cases,
        "inputs_sha256": validate_inputs(cases),
        "script_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
    }


def build_cases(data_root):
    cases = []
    for dataset, captions in PROMPTS.items():
        for name, caption in captions.items():
            folder = data_root / f"{dataset}_preprocessed" / name
            for pattern in PATTERNS:
                for partial in ("partial_0", "partial_1"):
                    cases.append(
                        {
                            "id": f"{dataset}_{name}_{pattern}_{partial}_rescale1",
                            "dataset": dataset,
                            "name": name,
                            "mode": pattern,
                            "partial": partial,
                            "prompt": caption,
                            "gt": str(folder / "gt_data" / f"{name}.ply"),
                            "points": str(folder / "partial_data" / pattern / f"{partial}.ply"),
                            "table4_sample": (dataset, name) != ("ycb", "052") or pattern == "single_scan",
                        }
                    )

    return cases


def load_case(case):
    """Reconstruct the benchmark inputs, including the original axis conventions."""
    import numpy as np
    from plyfile import PlyData

    def read(path):
        vertex = PlyData.read(path)["vertex"]
        x, y, z = (vertex[axis] for axis in "xyz")
        if case["dataset"] == "synthetic":
            y, z = (-z if case["name"] == "Glass" else z), y
        return np.stack((x, y, z), axis=1)

    points = read(case["points"])
    gt = read(case["gt"]).astype(np.float32)
    if gt.shape != (N_POINTS, 3) or not len(points):
        raise ValueError(f"{case['id']}: unexpected input shapes {points.shape}, {gt.shape}")
    if case["dataset"] != "ycb":
        # Compute the benchmark box in float32, then normalize the partial in float64.
        # The rerun evaluated against the oriented GT without rescaling the prediction.
        lo, hi = gt.min(axis=0), gt.max(axis=0)
        center, scale = (lo + hi) / 2, (hi - lo).max()
        if scale <= 0:
            raise ValueError(f"{case['id']}: degenerate GT box")
        points = (points.astype(np.float64) - center) / scale
    points = points.astype(np.float32)
    if not (np.isfinite(points).all() and np.isfinite(gt).all()):
        raise ValueError(f"{case['id']}: nonfinite coordinates")
    return points, gt


def validate_inputs(cases):
    digest = hashlib.sha256()
    for case in sorted(cases, key=lambda c: c["id"]):
        for array in load_case(case):
            digest.update(array.astype("<f4", copy=False).tobytes())
    value = digest.hexdigest()
    if len(cases) == 180 and value != INPUT_SHA256:
        raise ValueError(f"Unexpected preprocessed input SHA-256 {value}. Check the dataset revision.")
    return value


def write_json(path, data):
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(data, indent=2, sort_keys=True) + "\n")
    temporary.replace(path)


def load_pipeline(config):
    from trellis import models
    from trellis.pipelines import TrellisTextTo3DPipeline, samplers

    if not hasattr(TrellisTextTo3DPipeline, "run_lascomp"):
        raise RuntimeError("Use the TRELLIS package included with the LaS-Comp repository")
    args = json.loads((Path(config["checkpoint"]) / "pipeline.json").read_text())["args"]
    model = TrellisTextTo3DPipeline(
        models={key: models.from_pretrained(path) for key, path in config["model_paths"].items()},
        sparse_structure_sampler=samplers.FlowEulerGuidanceIntervalSampler(sigma_min=1e-5),
        slat_sampler=samplers.FlowEulerGuidanceIntervalSampler(sigma_min=1e-5),
        slat_normalization=args["slat_normalization"],
        text_cond_model=config["clip"],
    )
    model.sparse_structure_sampler_params = config["sparse_sampler"]
    model.slat_sampler_params = config["slat_sampler"]
    return model


def evaluate(config, output):
    os.environ.update(
        ATTN_BACKEND="flash_attn",
        SPARSE_ATTN_BACKEND="flash_attn",
        SPARSE_BACKEND="spconv",
        SPCONV_ALGO="auto",
    )
    import numpy as np
    import open3d as o3d
    import torch
    from torch.nn import functional as F

    from importlib.util import find_spec

    if find_spec("chamfer_3D") is None or find_spec("emd") is None:
        raise RuntimeError("Build the Chamfer3D and EMD CUDA extensions using scripts/install_omnicomp.sh")
    from dist_chamfer_3D import chamfer_3DDist
    from emd_module import emdModule

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required for TRELLIS inference and CD/EMD evaluation")
    model = load_pipeline(config)
    model.cuda()
    chamfer = chamfer_3DDist()
    earth_mover = emdModule().cuda()
    print(f"CUDA {torch.version.cuda}, {torch.cuda.get_device_name(0)}", flush=True)

    def voxelize(points):
        valid = points[((points >= -0.5) & (points <= 0.5)).all(dim=1)]
        x, y, z = ((valid + 0.5) * 64).floor().long().clamp(0, 63).T
        grid = torch.zeros((1, 1, 64, 64, 64), dtype=torch.float32)
        grid[0, 0, x, y, z] = 1
        return grid.cuda()

    def infer(case, quiet):
        xyz, gt = map(torch.from_numpy, load_case(case))
        ss = voxelize(xyz)
        mask = (F.avg_pool3d(ss, 4, 4) > 0).float()
        kwargs = dict(
            mask=mask,
            ss=ss,
            alpha_eta=config["alpha_eta"],
            optimization_step=config["optimization_step"],
            lr_sample=config["lr_sample"],
            rescale_t=config["rescale_t"],
            prompt=case["prompt"],
            seed=config["model_seed"],
            formats=["mesh"],
        )
        with contextlib.redirect_stdout(quiet), contextlib.redirect_stderr(quiet):
            _, outputs = model.run_lascomp(**kwargs)
        mesh = outputs["mesh"][0]
        if not mesh.success:
            raise RuntimeError(f"{case['id']}: empty mesh")
        surface = o3d.geometry.TriangleMesh()
        surface.vertices = o3d.utility.Vector3dVector(mesh.vertices.detach().cpu().numpy())
        surface.triangles = o3d.utility.Vector3iVector(mesh.faces.detach().cpu().numpy())
        o3d.utility.random.seed(config["open3d_seed"])
        dense = o3d.geometry.PointCloud()
        dense.points = o3d.utility.Vector3dVector(
            np.vstack((np.asarray(surface.sample_points_uniformly(20 * N_POINTS).points), xyz.numpy()))
        )
        fps = dense.farthest_point_down_sample(N_POINTS)
        sampled = np.asarray(fps.points)
        folder = output / "clouds" / case["id"]
        folder.mkdir(parents=True, exist_ok=True)
        partial = o3d.geometry.PointCloud()
        partial.points = o3d.utility.Vector3dVector(xyz.numpy())
        for name, cloud in (("input_sample.ply", partial), ("fps_points.ply", fps)):
            if not o3d.io.write_point_cloud(str(folder / name), cloud):
                raise OSError(f"Could not save {folder / name}")
        prediction = torch.as_tensor(sampled, dtype=torch.float32, device="cuda").unsqueeze(0).contiguous()
        target = gt.cuda().unsqueeze(0).contiguous()
        first, second, *_ = chamfer(prediction, target)
        cd = (first.sqrt().mean() + second.sqrt().mean()).item() / 2
        emd = earth_mover(prediction, target, 0.005, 50)[0].sqrt().mean().item()
        return cd, emd

    with open(os.devnull, "w") as quiet:
        for case in config["jobs"]:
            destination = output / "results" / f"{case['id']}.json"
            if destination.exists():
                continue
            started = perf_counter()
            print(f"Running {case['id']} with {case['prompt']!r}", flush=True)
            cd, emd = infer(case, quiet)
            if not (math.isfinite(cd) and math.isfinite(emd)):
                raise ValueError(f"{case['id']}: nonfinite metrics {cd}, {emd}")
            write_json(destination, {"cd": cd, "emd": emd, "elapsed": perf_counter() - started})
            print(f"Done {case['id']} | CD / EMD x100 = {100*cd:.6f} / {100*emd:.6f}", flush=True)


def summarize(config, output):
    jobs = config["jobs"]
    scored = [(case, json.loads((output / "results" / f"{case['id']}.json").read_text())) for case in jobs]
    metrics = output / "metrics.csv"
    temporary_csv = metrics.with_suffix(".tmp")
    with temporary_csv.open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(
            ("id", "dataset", "object", "pattern", "partial", "caption", "table4_sample", *METRICS)
        )
        for case, scores in scored:
            writer.writerow(
                (
                    case["id"],
                    case["dataset"],
                    case["name"],
                    case["mode"],
                    case["partial"],
                    case["prompt"],
                    case["table4_sample"],
                    *(scores[key] for key in METRICS),
                )
            )
    temporary_csv.replace(metrics)

    lines = [f"Completed {len(scored)}/{len(jobs)} cases. CD / EMD x100."]
    if len(jobs) < 180:
        for case, scores in scored:
            lines.append(f"  {case['id']}: {100*scores['cd']:.4f} / {100*scores['emd']:.4f}")
    else:
        for table4 in (False, True):
            lines.append(
                "Table 4 subset (176), equally weighted datasets"
                if table4
                else "Full benchmark (180), equally weighted datasets"
            )
            for pattern in PATTERNS:
                grouped = defaultdict(list)
                for case, scores in scored:
                    if case["mode"] == pattern and (not table4 or case["table4_sample"]):
                        grouped[case["dataset"]].append(scores)
                cd, emd = (
                    100 * mean(mean(value[key] for value in group) for group in grouped.values())
                    for key in METRICS
                )
                lines.append(f"  {pattern} ({sum(map(len, grouped.values()))}): {cd:.4f} / {emd:.4f}")
    report = "\n".join(lines) + "\n"
    (output / "report.txt").write_text(report)
    print(report, end="")


def main():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument(
        "--checkpoint", type=Path, help="Downloaded TRELLIS-text-xlarge directory, default: ckpt/text-xlarge"
    )
    parser.add_argument(
        "--image-checkpoint",
        type=Path,
        help="Directory containing the shared image-large checkpoints, default: ckpt/image-large",
    )
    parser.add_argument(
        "--clip-checkpoint", type=Path, help="Local CLIP text encoder directory, default: ckpt/clip"
    )
    parser.add_argument(
        "--data-root", type=Path, help="Downloaded Omni-Comp3D directory, default: samples/omni_comp3d"
    )
    parser.add_argument(
        "--output-dir", type=Path, help="Directory for this evaluation's manifest, scores, and report"
    )
    parser.add_argument(
        "--case",
        action="append",
        default=[],
        metavar="ID",
        help="Run only the given case ID. Repeat this option to select multiple cases",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Validate inputs and settings without importing TRELLIS or using CUDA",
    )
    options = parser.parse_args()
    config = load_config(options)
    print(f"TRELLIS checkpoint: {config['checkpoint']}")
    print(f"Omni-Comp3D dataset: {config['data_root']}")
    print(f"Input SHA-256: {config['inputs_sha256']}")
    jobs = config["jobs"]
    print(f"Selected {len(jobs)} cases ({sum(case['table4_sample'] for case in jobs)} in Table 4)")
    print(
        f"Sparse rescale_t={config['rescale_t']}, SLAT rescale_t={SLAT_PARAMS['rescale_t']}, alpha_eta={config['alpha_eta']}, seed={config['model_seed']}, "
        f"optimization_step={config['optimization_step']}, lr_sample={config['lr_sample']}"
    )
    if options.dry_run:
        return

    default_name = "omni_original_caption_rescale1"
    if options.case:
        default_name += "_subset_" + config["inputs_sha256"][:10]
    output = (options.output_dir or ROOT / "results" / "text_cond" / default_name).resolve()
    print(f"Output: {output}")
    output.mkdir(parents=True, exist_ok=True)
    with (output / ".lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        manifest = output / "manifest.json"
        if manifest.exists():
            if json.loads(manifest.read_text()) != config:
                raise ValueError(f"{output} belongs to a different evaluation")
        else:
            write_json(manifest, config)
        results = output / "results"
        results.mkdir(exist_ok=True)
        if any(not (results / f"{case['id']}.json").is_file() for case in jobs):
            evaluate(config, output)
        summarize(config, output)


if __name__ == "__main__":
    main()
