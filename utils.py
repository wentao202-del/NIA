"""Portable paths, atomic metadata, and safe model checkpoint loading."""

import json
from pathlib import Path
import random

import numpy as np
import torch
from torch.utils.data import DataLoader

from model import retrieval_metrics, retrieval_scores


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    temporary.replace(path)


def seed_everything(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def save_checkpoint(path, payload):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    torch.save(payload, temporary)
    temporary.replace(path)


def load_checkpoint(path):
    return torch.load(path, map_location="cpu", weights_only=True)


def resolve_device(name):
    device = torch.device(name)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA is unavailable; select --device cpu explicitly for a CPU run")
    return device


@torch.inference_mode()
def evaluate(model, dataset, bank, device, levels=None):
    if len(dataset.subjects) != 1 or dataset.images != 1:
        raise ValueError("Evaluate one participant against a one-image-per-concept test gallery")
    model.eval()
    collected = [[] for _ in range(model.config.levels)]
    for signal, _, _ in DataLoader(dataset, batch_size=200, shuffle=False):
        features = model.encode_neural(signal.to(device))
        for buffer, feature in zip(collected, features):
            buffer.append(feature)
    neural = [torch.cat(buffer) for buffer in collected]
    visual = model.encode_visual(bank.gallery(device))
    metrics = retrieval_metrics(retrieval_scores(neural, visual, levels))
    metrics["per_level"] = [retrieval_metrics(retrieval_scores(neural, visual, [i]))
                            for i in range(model.config.levels)]
    return metrics
