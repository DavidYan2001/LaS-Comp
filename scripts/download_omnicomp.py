"""Download only the public files used by the Omni-Comp3D text benchmark."""

import argparse
import hashlib
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

# repo, revision, local directory, allow_patterns
SOURCES = (
    (
        "microsoft/TRELLIS-text-xlarge",
        "e0b00432b8e3a8ecee0df806ab1df9f7281f2be4",
        "ckpt/text-xlarge",
        ["pipeline.json", "ckpts/ss_flow_txt_dit_XL_16l8_fp16.*", "ckpts/slat_flow_txt_dit_XL_64l8p2_fp16.*"],
    ),
    (
        "microsoft/TRELLIS-image-large",
        "25e0d31ffbebe4b5a97464dd851910efc3002d96",
        "ckpt/image-large",
        [
            "ckpts/ss_enc_conv3d_16l8_fp16.*",
            "ckpts/ss_dec_conv3d_16l8_fp16.*",
            "ckpts/slat_dec_mesh_swin8_B_64l8m256c_fp16.*",
        ],
    ),
    (
        "openai/clip-vit-large-patch14",
        "32bd64288804d66eefd0ccbe215aa642df71cc41",
        "ckpt/clip",
        [
            "config.json",
            "model.safetensors",
            "tokenizer.json",
            "tokenizer_config.json",
            "vocab.json",
            "merges.txt",
            "special_tokens_map.json",
        ],
    ),
    (
        "DavidYan2001/Omni-Comp3D",
        "9943b8b62106f0781b0b6809e30a00439a20672a",
        "samples/omni_comp3d",
        ["Omni-Comp3D/*_preprocessed/*/gt_data/*.ply", "Omni-Comp3D/*_preprocessed/*/partial_data/*/*.ply"],
    ),
)

WEIGHTS = {
    "ckpt/text-xlarge/ckpts/ss_flow_txt_dit_XL_16l8_fp16.safetensors": "154317b61e89f97270a1d34cfee52c1ce1d07c831f533b5c878a3a0e991dfc05",
    "ckpt/text-xlarge/ckpts/slat_flow_txt_dit_XL_64l8p2_fp16.safetensors": "4819e388063d58f3a7f0939836ec435fed262cd8a0565226ce8e43da1bbfa55e",
    "ckpt/image-large/ckpts/ss_enc_conv3d_16l8_fp16.safetensors": "107874eeaa0feb82f51b19db5da7db534fb7e7f19e5a122b9ff1bc2e258bfc6d",
    "ckpt/image-large/ckpts/ss_dec_conv3d_16l8_fp16.safetensors": "1c76d4a40519aa2d711cc263a8404105231ac26db31d946bed48b84fee79009a",
    "ckpt/image-large/ckpts/slat_dec_mesh_swin8_B_64l8m256c_fp16.safetensors": "3e87aba94b5786407eb06d0502c1ed0885a0027a3f2b8537bfe15b0a92c01859",
    "ckpt/clip/model.safetensors": "a2bf730a0c7debf160f7a6b50b3aaf3703e7e88ac73de7a314903141db026dcb",
}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--verify-only", action="store_true", help="Check local weights without network access"
    )
    if not parser.parse_args().verify_only:
        from huggingface_hub import snapshot_download

        for repo, revision, directory, patterns in SOURCES:
            snapshot_download(
                repo_id=repo,
                repo_type="dataset" if directory.startswith("samples/") else "model",
                revision=revision,
                local_dir=ROOT / directory,
                allow_patterns=patterns,
            )

    for name, expected in WEIGHTS.items():
        digest = hashlib.sha256()
        with (ROOT / name).open("rb") as stream:
            for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
                digest.update(block)
        if digest.hexdigest() != expected:
            raise ValueError(f"Unexpected SHA-256 for {name}. Check the download and model revision.")
        print(f"Verified {name}")
    print("Run python run_lascomp_text_condition_omnicomp.py --dry-run to verify the input point clouds.")


if __name__ == "__main__":
    main()
