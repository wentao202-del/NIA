"""Train the four paper protocols from explicit JSON configurations."""

import argparse
import csv
import json
from pathlib import Path

import torch
from torch.utils.data import DataLoader
from tqdm import tqdm

from config import load_config
from dataset import NeuralDataset, VisualFeatureBank
from utils import evaluate, resolve_device
from utils import load_checkpoint, save_checkpoint, seed_everything, write_json
from model import HMCL, NIA


def _compatible_config(first, second):
    # Extending the number of epochs is permitted when explicitly resuming.
    first, second = json.loads(json.dumps(first)), json.loads(json.dumps(second))
    first["training"].pop("epochs")
    second["training"].pop("epochs")
    return first == second


def train_one(config, data_root, run_dir, subject, seed, device, resume=None, progress=True):
    run_dir = Path(run_dir)
    if resume and run_dir.resolve() != Path(resume).resolve().parent:
        raise ValueError("Resume in the original run directory so the selected checkpoint remains available")
    if run_dir.exists() and any(run_dir.iterdir()) and resume is None:
        raise FileExistsError(f"Run directory is not empty; choose a new output or explicitly resume: {run_dir}")
    seed_everything(seed)
    train_data = NeuralDataset(data_root, config, config.train_subjects(subject), "train")
    test_data = NeuralDataset(data_root, config, [subject], "test")
    train_bank = VisualFeatureBank(data_root, config, "train")
    test_bank = VisualFeatureBank(data_root, config, "test")
    generator = torch.Generator().manual_seed(seed)
    loader = DataLoader(train_data, batch_size=config.training.batch_size, shuffle=True,
                        drop_last=config.training.drop_last, num_workers=config.training.workers,
                        generator=generator)
    if not len(loader):
        raise ValueError("Training set is smaller than a dropped mini-batch")
    model = NIA(config.model).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=config.training.learning_rate,
                                 betas=config.training.betas, weight_decay=config.training.weight_decay)
    objective = HMCL()
    start_epoch, selected_epoch, selected_metrics = 1, 0, None
    if resume:
        previous = load_checkpoint(resume)
        if previous.get("inference_only"):
            raise ValueError("Converted checkpoints are for inference; optimizer/RNG state was not converted")
        if previous["subject"] != subject or previous["seed"] != seed:
            raise ValueError("Resume checkpoint belongs to a different participant or seed")
        if not _compatible_config(previous["config"], config.to_dict()):
            raise ValueError("Resume configuration differs beyond the target epoch count")
        model.load_state_dict(previous["model"])
        optimizer.load_state_dict(previous["optimizer"])
        generator.set_state(previous["loader_rng"])
        torch.set_rng_state(previous["torch_rng"])
        if device.type == "cuda" and previous.get("cuda_rng") is not None:
            torch.cuda.set_rng_state(previous["cuda_rng"], device)
        start_epoch = previous["epoch"] + 1
        selected_epoch, selected_metrics = previous["selected_epoch"], previous["selected_metrics"]
    if start_epoch > config.training.epochs:
        raise ValueError("The checkpoint has already reached the configured training duration")
    run_dir.mkdir(parents=True, exist_ok=True)
    if resume:
        (run_dir / "metrics.json").unlink(missing_ok=True)
    write_json(run_dir / "config.json", config.to_dict())
    metrics_path = run_dir / "epochs.csv"
    with metrics_path.open("a" if resume else "w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=["epoch", "train_loss", "top1", "top5"])
        if not resume or stream.tell() == 0:
            writer.writeheader()
        for epoch in range(start_epoch, config.training.epochs + 1):
            model.train()
            loss_sum = 0.0
            for signal, concepts, images in tqdm(loader, desc=f"Epoch {epoch}/{config.training.epochs}", disable=not progress):
                optimizer.zero_grad(set_to_none=True)
                features = train_bank.lookup(concepts, images, device)
                neural, visual = model(signal.to(device), features)
                loss = objective(model, neural, visual)
                if not torch.isfinite(loss):
                    raise FloatingPointError(f"Non-finite loss at epoch {epoch}")
                loss.backward()
                optimizer.step()
                loss_sum += loss.item()
            metrics = evaluate(model, test_data, test_bank, device)
            row = {"epoch": epoch, "train_loss": loss_sum / len(loader),
                   "top1": metrics["top1"], "top5": metrics["top5"]}
            writer.writerow(row)
            stream.flush()
            if progress:
                print(json.dumps(row), flush=True)
            improved = selected_metrics is None or metrics["top1"] > selected_metrics["top1"]
            selected = config.training.checkpoint_selection == "last" or improved
            if selected:
                selected_epoch, selected_metrics = epoch, metrics
            payload = {
                "format_version": 1, "config": config.to_dict(), "subject": subject, "seed": seed,
                "epoch": epoch, "model": model.state_dict(), "optimizer": optimizer.state_dict(),
                "metrics": metrics, "selected_epoch": selected_epoch, "selected_metrics": selected_metrics,
                "loader_rng": generator.get_state(), "torch_rng": torch.get_rng_state(),
                "cuda_rng": torch.cuda.get_rng_state(device) if device.type == "cuda" else None,
            }
            if selected:
                save_checkpoint(run_dir / "selected.pt", payload)
            save_checkpoint(run_dir / "last.pt", payload)
    result = {"subject": subject, "seed": seed, "last_epoch": epoch, "config": config.to_dict(),
              "checkpoint_selection": config.training.checkpoint_selection,
              "selected_epoch": selected_epoch, "selected_metrics": selected_metrics,
              "last_metrics": metrics, "pdhc_parameter_sharing": config.model.pdhc_parameter_sharing,
              "trainable_parameters": sum(p.numel() for p in model.parameters())}
    write_json(run_dir / "metrics.json", result)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/eeg_intra.json")
    parser.add_argument("--epochs", type=int, help="Override the training duration for a short run")
    parser.add_argument("--data-root", required=True)
    parser.add_argument("--output-root", default="runs")
    parser.add_argument("--subjects", nargs="+", type=int)
    parser.add_argument("--seeds", nargs="+", type=int)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--resume", help="Resume one explicitly selected participant and seed")
    args = parser.parse_args()
    config = load_config(args.config)
    if args.epochs is not None:
        if args.epochs < 1:
            parser.error("epochs must be positive")
        config.training.epochs = args.epochs
    subjects, seeds = args.subjects or config.subjects, args.seeds or config.seeds
    if args.resume and (len(subjects) != 1 or len(seeds) != 1):
        parser.error("Resume requires one participant and one seed")
    device = resolve_device(args.device)
    for seed in seeds:
        for subject in subjects:
            config.train_subjects(subject)
            folder = Path(args.output_root) / config.name / config.model.pdhc_parameter_sharing / f"seed{seed}" / f"sub-{subject:02d}"
            result = train_one(config, args.data_root, folder, subject, seed, device, args.resume)
            print(json.dumps(result, indent=2), flush=True)


if __name__ == "__main__":
    main()
