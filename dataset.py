"""Memory-mapped, repetition-aware neural arrays and frozen visual features."""

import json
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset

from config import ExperimentConfig


class NeuralDataset(Dataset):
    """Arrays: [concept, image, repetition, channel, time], or averaged 4D."""

    def __init__(self, data_root, config: ExperimentConfig, subjects, split="train"):
        if split not in {"train", "test"}:
            raise ValueError("split must be train or test")
        self.config, self.split = config, split
        self.subjects = list(subjects)
        if not self.subjects:
            raise ValueError("Choose at least one participant")
        folder = Path(data_root) / config.dataset / "neural"
        info = json.loads((folder / "info.json").read_text(encoding="utf-8"))
        names = info["ch_names"]
        if len(names) != len(set(names)):
            raise ValueError("info.json contains duplicate channel names")
        if info.get("sfreq") != config.data.sampling_rate:
            raise ValueError("Sampling rate in info.json differs from the experiment")
        if info.get("normalization") != config.data.normalization:
            raise ValueError("Neural preprocessing normalization differs from the experiment")
        requested = config.data.selected_channels
        if requested is None and len(names) != config.data.full_channels:
            raise ValueError("This protocol requires all recorded sensors; a pre-sliced cache is insufficient")
        self.channel_indices = list(range(len(names))) if requested is None else [names.index(n) for n in requested]
        self.channel_names = [names[i] for i in self.channel_indices]
        self.time_samples = config.model.time_samples
        self.concepts = getattr(config.data, f"{split}_concepts")
        self.images = getattr(config.data, f"{split}_images")
        expected_repetitions = getattr(config.data, f"{split}_repetitions")
        self.arrays = []
        for subject in self.subjects:
            array = np.load(folder / f"sub-{subject:02d}" / f"{split}.npy", mmap_mode="r", allow_pickle=False)
            if array.ndim not in {4, 5} or not np.issubdtype(array.dtype, np.floating):
                raise ValueError("Use floating-point 5D raw or 4D repetition-averaged neural arrays")
            if tuple(array.shape[:2]) != (self.concepts, self.images):
                raise ValueError(f"Unexpected concept/image counts for subject {subject}: {array.shape}")
            if array.shape[-2] != len(names) or array.shape[-1] != self.time_samples:
                raise ValueError("Array sensors/time differ from metadata or the paper configuration")
            if array.ndim == 5 and array.shape[2] != expected_repetitions:
                raise ValueError("Unexpected number of repeated measurements")
            self.arrays.append(array)

    def __len__(self):
        return len(self.subjects) * self.concepts * self.images

    def locate(self, index):
        if not 0 <= index < len(self):
            raise IndexError(index)
        subject, within = divmod(index, self.concepts * self.images)
        concept, image = divmod(within, self.images)
        return subject, concept, image

    def __getitem__(self, index):
        subject, concept, image = self.locate(index)
        signal = self.arrays[subject][concept, image]
        if self.arrays[subject].ndim == 5:
            signal = signal.mean(axis=0)
        signal = np.take(signal, self.channel_indices, axis=-2)
        return torch.from_numpy(np.array(signal, dtype=np.float32, copy=True)), concept, image


class VisualFeatureBank:
    def __init__(self, data_root, config: ExperimentConfig, split="train"):
        folder = Path(data_root) / config.dataset / "features"
        concepts = getattr(config.data, f"{split}_concepts")
        images = getattr(config.data, f"{split}_images")
        self.arrays = []
        for depth, width in zip(config.data.visual_depths, config.model.feature_dims):
            path = folder / f"D{depth}" / f"image_{split}.npy"
            array = np.load(path, mmap_mode="r", allow_pickle=False)
            if tuple(array.shape) != (concepts, images, width):
                raise ValueError(f"Feature shape {array.shape} differs from {(concepts, images, width)}: {path}")
            if not np.issubdtype(array.dtype, np.floating):
                raise ValueError(f"Visual features must be floating-point arrays: {path}")
            self.arrays.append(array)

    def lookup(self, concepts, images, device):
        if isinstance(concepts, torch.Tensor):
            concepts, images = concepts.cpu().numpy(), images.cpu().numpy()
        result = []
        for array in self.arrays:
            values = np.array(array[concepts, images], dtype=np.float32, copy=True)
            values = np.nan_to_num(values, nan=0., posinf=1e3, neginf=-1e3)
            result.append(torch.from_numpy(values).to(device))
        return result

    def gallery(self, device):
        count = self.arrays[0].shape[0]
        return self.lookup(np.arange(count), np.zeros(count, dtype=int), device)
