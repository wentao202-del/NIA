"""Evaluate a trained NIA checkpoint on its participant's test gallery."""

import argparse
import json

from config import ExperimentConfig
from dataset import NeuralDataset, VisualFeatureBank
from model import NIA
from utils import evaluate, load_checkpoint, resolve_device, write_json


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--data-root", required=True)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--output")
    args = parser.parse_args()
    checkpoint = load_checkpoint(args.checkpoint)
    config = ExperimentConfig.from_dict(checkpoint["config"])
    device = resolve_device(args.device)
    model = NIA(config.model).to(device)
    model.load_state_dict(checkpoint["model"])
    dataset = NeuralDataset(args.data_root, config, [checkpoint["subject"]], "test")
    bank = VisualFeatureBank(args.data_root, config, "test")
    result = {"subject": checkpoint["subject"], "seed": checkpoint["seed"], "epoch": checkpoint["epoch"],
              "pdhc_parameter_sharing": config.model.pdhc_parameter_sharing,
              "metrics": evaluate(model, dataset, bank, device)}
    if args.output:
        write_json(args.output, result)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
