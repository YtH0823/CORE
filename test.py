import argparse
import os
from collections import OrderedDict

import torch
from torch.utils.data import DataLoader

from dataset import OSMTextImageDataset
from model_loader import SUPPORTED_MODEL, load_model
from path_utils import build_dataset_paths, load_config_paths


def parse_args():
    parser = argparse.ArgumentParser(description="Evaluate a trained PLANET checkpoint.")
    parser.add_argument("--checkpoint", type=str, default="checkpoints/CLIP-L_14@336/long_model_all_1e-05_32_sat_epoch39_58.03.pth", help="Path to the trained checkpoint.")
    parser.add_argument("--config", type=str, default="config.yaml", help="Path to config yaml.")
    parser.add_argument("--version", type=str, default="all", help="Dataset version/city name.")
    parser.add_argument("--img_type", type=str, default="sat", choices=["sat", "osm", "stv"])
    parser.add_argument("--model", type=str, default=SUPPORTED_MODEL, choices=[SUPPORTED_MODEL])
    parser.add_argument("--batch_size", type=int, default=16)
    parser.add_argument("--num_workers", type=int, default=4)
    parser.add_argument("--split", type=str, default="test", choices=["train", "test"])
    parser.add_argument("--device", type=str, default=None, help="Example: cuda, cuda:0, cpu.")
    parser.add_argument("--top_m", type=int, default=100, help="Candidate window used by the evaluation metric.")
    parser.add_argument("--output_csv_path", type=str, default=None)
    parser.add_argument("--output_metrics_path", type=str, default=None)
    parser.add_argument("--strict", action="store_true", help="Use strict checkpoint loading.")
    parser.add_argument("--expand", dest="expand", action="store_true", default=True)
    parser.add_argument("--no_expand", dest="expand", action="store_false")
    return parser.parse_args()


def is_state_dict(obj):
    return (
        isinstance(obj, dict)
        and bool(obj)
        and all(isinstance(key, str) for key in obj.keys())
        and all(torch.is_tensor(value) for value in obj.values())
    )


def extract_state_dict(checkpoint):
    if is_state_dict(checkpoint):
        state_dict = checkpoint
    elif isinstance(checkpoint, dict):
        state_dict = None
        for key in ("model", "state_dict", "model_state_dict", "net", "module"):
            candidate = checkpoint.get(key)
            if is_state_dict(candidate):
                state_dict = candidate
                break
        if state_dict is None:
            raise ValueError("Could not find a model state_dict in the checkpoint.")
    else:
        raise ValueError("Checkpoint is not a state_dict or a supported checkpoint dictionary.")

    cleaned = OrderedDict()
    for key, value in state_dict.items():
        if key.startswith("module."):
            key = key[len("module."):]
        cleaned[key] = value
    return cleaned


def load_checkpoint(model, checkpoint_path, strict=False):
    if not os.path.exists(checkpoint_path):
        raise FileNotFoundError(f"Checkpoint not found: {checkpoint_path}")

    checkpoint = torch.load(checkpoint_path, map_location="cpu")
    state_dict = extract_state_dict(checkpoint)
    msg = model.load_state_dict(state_dict, strict=strict)
    print(f"Loaded checkpoint: {checkpoint_path}")
    print(msg)


def main():
    args = parse_args()
    device = torch.device(args.device or ("cuda" if torch.cuda.is_available() else "cpu"))

    paths = load_config_paths(args.config, args.version)
    root_dir, trainset_path, testset_path = build_dataset_paths(paths, args.version, args.img_type)
    annotation_path = trainset_path if args.split == "train" else testset_path

    model, preprocessor, evaluator, _ = load_model(
        model_name=args.model,
        expand_text=args.expand,
        checkpoint_path="",
        is_stv=args.img_type == "stv",
        config_path=args.config,
    )
    load_checkpoint(model, args.checkpoint, strict=args.strict)

    evalset = OSMTextImageDataset(root_dir, annotation_path, preprocessor=preprocessor)
    evalloader = DataLoader(
        evalset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=device.type == "cuda",
    )

    print("Config:", args.config)
    print("Version:", args.version)
    print("Image type:", args.img_type)
    print("Split:", args.split)
    print("Image dir:", root_dir)
    print("Annotation:", annotation_path)
    print("Eval samples:", len(evalset))
    print("Device:", device)

    r_at_1, r_at_5, r_at_10 = evaluator(
        model=model,
        dataloader=evalloader,
        device=device,
        output_csv_path=args.output_csv_path,
        output_metrics_path=args.output_metrics_path,
        top_m=args.top_m,
    )
    print(f"Result: R@1={r_at_1:.2f}%, R@5={r_at_5:.2f}%, R@10={r_at_10:.2f}%")


if __name__ == "__main__":
    main()
