"""Extract frozen CLS features at the visual depths selected by a configuration."""

import argparse
import math
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import torch
from tqdm import tqdm

from config import load_config
from utils import resolve_device
from utils import write_json


def layer_indices(depths, total_layers):
    if total_layers <= 0 or any(d <= 0 or d > 100 for d in depths):
        raise ValueError("Visual depths must lie in (0, 100]")
    return [min(total_layers, math.ceil(total_layers * depth / 100)) for depth in depths]


def image_manifest(folder, concepts, images_per_concept):
    extensions = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
    folders = sorted(p for p in Path(folder).iterdir() if p.is_dir())
    if len(folders) != concepts:
        raise ValueError(f"Expected {concepts} concept folders in {folder}; found {len(folders)}")
    paths = []
    for concept in folders:
        images = sorted(p for p in concept.iterdir() if p.suffix.lower() in extensions)
        if len(images) != images_per_concept:
            raise ValueError(f"Expected {images_per_concept} images in {concept}; found {len(images)}")
        paths.extend(images)
    return paths


def capture_cls(model, pixel_values, indices):
    """InternViT's embedding/layer path avoids retaining all hidden states."""
    if hasattr(model, "embeddings") and hasattr(getattr(model, "encoder", None), "layers"):
        hidden = model.embeddings(pixel_values)
        captured = {0: hidden[:, 0]} if 0 in indices else {}
        for number, layer in enumerate(model.encoder.layers, start=1):
            hidden = layer(hidden)
            if isinstance(hidden, tuple):
                hidden = hidden[0]
            if number in indices:
                captured[number] = hidden[:, 0]
            if number >= max(indices):
                break
        if any(i not in captured for i in indices):
            raise ValueError("Requested visual state is outside the encoder")
        return [captured[i] for i in indices]
    output = model(pixel_values=pixel_values, output_hidden_states=True, return_dict=True)
    if output.hidden_states is None:
        raise ValueError("The visual model must expose hidden states")
    return [output.hidden_states[i][:, 0] for i in indices]


@torch.inference_mode()
def extract_split(model, processor, paths, indices, destinations, shape, device, batch_size, expected_widths=None):
    from PIL import Image
    arrays = None
    for offset in tqdm(range(0, len(paths), batch_size), desc="Frozen visual features"):
        images = []
        for path in paths[offset:offset + batch_size]:
            with Image.open(path) as image:
                images.append(image.convert("RGB"))
        pixels = processor(images=images, return_tensors="pt")["pixel_values"]
        pixels = pixels.to(device=device, dtype=next(model.parameters()).dtype)
        features = [x.float().cpu().numpy() for x in capture_cls(model, pixels, indices)]
        if expected_widths is not None and [f.shape[-1] for f in features] != list(expected_widths):
            raise ValueError("The visual model's hidden widths differ from the experiment configuration")
        if arrays is None:
            arrays = []
            for output, feature in zip(destinations, features):
                output.parent.mkdir(parents=True, exist_ok=True)
                arrays.append(np.lib.format.open_memmap(output, mode="w+", dtype=np.float32,
                                                        shape=(*shape, feature.shape[-1])))
        for array, feature in zip(arrays, features):
            array.reshape(-1, array.shape[-1])[offset:offset + len(feature)] = feature
    if arrays is None:
        raise ValueError("The image manifest is empty")
    for array in arrays:
        array.flush()


def main():
    from transformers import AutoImageProcessor, AutoModel
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True)
    parser.add_argument("--model", required=True, help="Local Hugging Face model directory or model identifier")
    parser.add_argument("--images", required=True, help="Directory containing train_images/ and test_images/")
    parser.add_argument("--data-root", required=True)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--dtype", choices=["float32", "float16", "bfloat16"], default="bfloat16")
    parser.add_argument("--split", choices=["train", "test", "both"], default="both")
    parser.add_argument("--trust-remote-code", action="store_true")
    args = parser.parse_args()
    config = load_config(args.config)
    if args.batch_size <= 0:
        parser.error("batch-size must be positive")
    device = resolve_device(args.device)
    processor = AutoImageProcessor.from_pretrained(args.model, trust_remote_code=args.trust_remote_code)
    model = AutoModel.from_pretrained(args.model, trust_remote_code=args.trust_remote_code,
                                     torch_dtype=getattr(torch, args.dtype), use_flash_attn=False).to(device).eval()
    total = getattr(model.config, "num_hidden_layers", None)
    if total is None and hasattr(getattr(model, "config", None), "vision_config"):
        total = model.config.vision_config.num_hidden_layers
    if total is None:
        raise ValueError("The model must specify num_hidden_layers")
    indices = layer_indices(config.data.visual_depths, total)
    folder = Path(args.data_root) / config.dataset / "features"
    for split in ["train", "test"] if args.split == "both" else [args.split]:
        concepts = getattr(config.data, f"{split}_concepts")
        images = getattr(config.data, f"{split}_images")
        paths = image_manifest(Path(args.images) / f"{split}_images", concepts, images)
        outputs = [folder / f"D{depth}" / f"image_{split}.npy" for depth in config.data.visual_depths]
        if any(p.exists() for p in outputs):
            raise FileExistsError("Feature outputs already exist; use a fresh output directory")
        extract_split(model, processor, paths, indices, outputs, (concepts, images), device, args.batch_size,
                      config.model.feature_dims)
        write_json(folder / f"{split}_manifest.json", {
            "model": args.model, "depth_percentages": config.data.visual_depths,
            "hidden_state_indices": indices, "dtype": args.dtype,
            "image_paths": [str(p.relative_to(args.images)) for p in paths],
        })


if __name__ == "__main__":
    main()
