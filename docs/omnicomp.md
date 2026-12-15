# Reproducing the Omni-Comp3D text benchmark

This guide covers [LaS-Comp, Table 4](https://arxiv.org/pdf/2602.18735v2) with the original 30 captions, seed 1 and sparse structure `rescale_t=1`. Use the `trellis/` package shipped in this repository. All commands run from the repository root. No additional TRELLIS checkout or edited model configuration is required.

## 1. Set up the environment

Use Linux x86-64, Python 3.10, a CUDA 12.1 toolkit with `nvcc`, a compatible NVIDIA driver, GCC/G++ 11, Git and a GPU supported by FlashAttention 2. We tested inference on an NVIDIA H200 NVL with PyTorch 2.4.0+cu121. The installer builds the Chamfer3D and EMD extensions from a pinned [SnowflakeNet](https://github.com/AllenXiangX/SnowflakeNet/tree/0880ba1e1bf1c135d276aa0044f0acd38c44d94e/loss_functions) revision. Keep the GPU visible during installation.

```bash
conda create -n lascomp-omni python=3.10 pip -y
conda activate lascomp-omni
export CUDA_HOME=/usr/local/cuda-12.1
export PATH=$CUDA_HOME/bin:$PATH
export CPATH=$CUDA_HOME/include:$CPATH
export LD_LIBRARY_PATH=$CUDA_HOME/lib64:$LD_LIBRARY_PATH
bash scripts/install_omnicomp.sh
```

Repeat the activation and exports in new shells. This environment is specific to text-conditioned mesh evaluation. Skip the general environment.yml and requirements.txt instructions. If compilation exceeds host RAM, set `MAX_JOBS=1` and rerun the installer.

## 2. Download and validate

```bash
python scripts/download_omnicomp.py
python run_lascomp_text_condition_omnicomp.py --dry-run
```

The [downloader](../scripts/download_omnicomp.py) pins Hugging Face revisions, fetches approximately 6.38 GB and verifies the SHA-256 of all six weight files. If you already have the files at the default locations, run `python scripts/download_omnicomp.py --verify-only` to check the weights offline.

| Source | Default location | Contents used |
| --- | --- | --- |
| [TRELLIS-text-xlarge](https://huggingface.co/microsoft/TRELLIS-text-xlarge) | `ckpt/text-xlarge/` | Original pipeline.json and two text flow models |
| [TRELLIS-image-large](https://huggingface.co/microsoft/TRELLIS-image-large) | `ckpt/image-large/` | Shared sparse encoder, sparse decoder and mesh decoder |
| [CLIP ViT-L/14](https://huggingface.co/openai/clip-vit-large-patch14) | `ckpt/clip/` | Text encoder weights in safetensors format and tokenizer |
| [Omni-Comp3D](https://huggingface.co/datasets/DavidYan2001/Omni-Comp3D) | `samples/omni_comp3d/Omni-Comp3D/` | 30 GT and 180 partial PLY files |

The evaluation script also recognizes existing `ckpt/ckpt_text_xlarge/`, `ckpt/ckpt_image_large/` and `ckpt/ckpt_clip/` directories. It prefers the README locations above when both layouts are present. The downloader and its `--verify-only` mode use the README locations.

To override detection, pass `--checkpoint`, `--image-checkpoint`, `--clip-checkpoint` and `--data-root` to the evaluation command as needed. Preserve the `ckpts/` subdirectories. The data root may contain the three `*_preprocessed` directories directly or inside `Omni-Comp3D/`.

The full dry run reads the point clouds and checks that their preprocessed float32 coordinates match the reference run. It also checks local file paths. It skips GPU imports and inference. Expect these lines.

```text
Input SHA-256: a65923589586beebcce84be73146dd6dd641c6fc05bdda7caac983da7f609a25
Selected 180 cases (176 in Table 4)
```

## 3. Run inference and evaluation

Start with one case. Add more `--case` flags to test multiple cases.

```bash
CUDA_VISIBLE_DEVICES=0 python run_lascomp_text_condition_omnicomp.py \
  --case redwood_08310_single_scan_partial_0_rescale1
```

Run the full benchmark on one GPU.

```bash
CUDA_VISIBLE_DEVICES=0 python run_lascomp_text_condition_omnicomp.py
```

The full output directory defaults to `results/text_cond/omni_original_caption_rescale1/`. Subsets use separate directories. Rerun the same command to skip completed cases. Use a fresh `--output-dir` after changing inputs, weights, code or environment.

- `manifest.json` records settings, paths, input checksum, captions and subset membership.
- `clouds/<case_id>/` holds the input and the completed FPS point cloud. `results/<case_id>.json` stores raw metrics and elapsed seconds.
- `metrics.csv` contains raw CD and EMD. `report.txt` displays CD and EMD multiplied by 100. Both are written after all selected cases finish.

## Evaluation protocol

| Stage | Steps | rescale_t | cfg_strength | cfg_interval |
| --- | ---: | ---: | ---: | --- |
| Sparse structure | 100 | 1.0 | 0.0 | [0, 1] |
| SLAT | 25 | 3.0 | 0.0 | [0, 1] |

- Both stages use FlowEulerGuidanceIntervalSampler with sigma_min 1e-5, FlashAttention and spconv. The [entry point](../run_lascomp_text_condition_omnicomp.py) sets model and Open3D seeds to 1 per case, alpha_eta to 0.02, optimization_step to 1 and lr_sample to 1e-5. See `PROMPTS` for the exact captions.
- This benchmark uses **GT-assisted normalization** for Redwood and Synthetic. Orient both clouds first. Redwood and YCB keep (x, y, z). Synthetic uses (x, z, y) except Glass, which uses (x, −z, y). For Redwood and Synthetic, subtract the GT bounding-box center from the partial and divide by the longest GT side. YCB uses the released coordinates directly. The model receives partial occupancy, its mask and text. The comparison target is the oriented GT. The original-caption rerun applied no inverse transform to the sampled prediction.
- Voxelize the partial on a 64³ grid. Pool occupied cells in 4³ blocks for the 16³ mask. Sample 327,680 mesh surface points with Open3D, append the partial and downsample to 16,384 points by farthest point sampling.
- CD averages the two directed mean Euclidean nearest-neighbor distances. EMD uses the approximate auction implementation with epsilon 0.005 and 50 iterations. Lower is better for both.
- Each dataset contributes ten objects, three partial patterns and two partials per pattern. Report the full 180 cases first. The historical Table 4 logs cover 176 cases. Both partials for YCB 052 in Random Crop and Semantic Part lack historical measurements. Those four still run and contribute to the full benchmark. Within each pattern, average cases per dataset, then give Redwood, Synthetic and YCB equal weight. The historical subset has 60, 58 and 58 cases by pattern.

## Reference values

Scores are CD / EMD × 100. The first row is transcribed from the paper. The other two rows summarize a previous seed-1 run with the original captions. They provide context for comparison with a fresh run. CUDA kernels, sampling and approximate EMD can produce numerical differences even with a fixed seed.

| Source | Single Scan | Random Crop | Semantic Part |
| --- | --- | --- | --- |
| Paper, Table 4 | 2.21 / 3.15 | 2.60 / 3.31 | 3.30 / 3.68 |
| Previous run, 176 cases | 2.2004 / 3.0890 | 2.4418 / 3.0201 | 3.3305 / 3.7706 |
| Previous run, 180 cases | 2.2004 / 3.0890 | 2.4570 / 2.9864 | 3.3389 / 3.7293 |

We checked the released entry point on three cases using CUDA 12.1 and an H200 NVL. These per-case values are useful for checking the installation.

| Case ID | CD / EMD × 100 |
| --- | --- |
| `redwood_08310_single_scan_partial_0_rescale1` | 3.0838 / 2.1988 |
| `synthetic_Guitar_random_crop_partial_0_rescale1` | 1.4499 / 1.7316 |
| `ycb_003_semantic_part_partial_0_rescale1` | 1.1457 / 2.0730 |

Run `python -m unittest discover -s tests -p 'test_omnicomp.py'` for CPU-only checks of case coverage, subset membership, units and aggregation.
