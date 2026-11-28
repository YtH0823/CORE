import argparse
import os

import torch
from torch import nn, optim
from torch.cuda.amp import GradScaler, autocast
from torch.utils.data import DataLoader
from tqdm import tqdm

from dataset import OSMTextImageDataset
from model_loader import SUPPORTED_MODEL, load_model
from path_utils import build_dataset_paths, load_config_paths
from trainer import unwrap_model
from utils import sanitize_filename, setup_logging, setup_seed


def parse_args():
    parser = argparse.ArgumentParser(description="Train PLANET.")
    parser.add_argument("--config", type=str, default="config.yaml", help="Path to config yaml.")
    parser.add_argument("--version", type=str, default="all", help="Dataset version/city name.")
    parser.add_argument("--img_type", type=str, default="sat", choices=["sat", "osm", "stv"])
    parser.add_argument("--model", type=str, default=SUPPORTED_MODEL, choices=[SUPPORTED_MODEL])
    parser.add_argument("--lr", type=float, default=1e-5)
    parser.add_argument("--batch_size", type=int, default=32)
    parser.add_argument("--eval_batch_size", type=int, default=16)
    parser.add_argument("--epochs", type=int, default=40)
    parser.add_argument("--num_workers", type=int, default=4)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", type=str, default=None, help="Example: cuda, cuda:0, cpu.")
    parser.add_argument("--top_m", type=int, default=100, help="Candidate window used by the evaluation metric.")
    parser.add_argument("--eval_every", type=int, default=1)
    parser.add_argument("--checkpoint_dir", type=str, default=None)
    parser.add_argument("--log_dir", type=str, default=None)
    parser.add_argument("--logging", action="store_true", help="Save logs and the best checkpoint.")
    parser.add_argument("--amp", dest="amp", action="store_true", default=True)
    parser.add_argument("--no_amp", dest="amp", action="store_false")
    parser.add_argument("--expand", dest="expand", action="store_true", default=True)
    parser.add_argument("--no_expand", dest="expand", action="store_false")
    return parser.parse_args()


def get_state_dict(module):
    return module.module.state_dict() if isinstance(module, nn.DataParallel) else module.state_dict()


def save_checkpoint(path, model, args, epoch, best_r_at_1):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    torch.save(
        {
            "model": get_state_dict(model),
            "epoch": epoch,
            "best_r_at_1": best_r_at_1,
            "args": vars(args),
        },
        path,
    )


def main():
    args = parse_args()
    setup_seed(args.seed)

    paths = load_config_paths(args.config, args.version)
    checkpoint_dir = args.checkpoint_dir or paths["checkpoint_dir"]
    log_dir = args.log_dir or paths["log_dir"]
    root_dir, trainset_path, testset_path = build_dataset_paths(paths, args.version, args.img_type)

    run_name = sanitize_filename(
        f"{args.version}_lr_{args.lr}_bs_{args.batch_size}_expand_{args.expand}_{args.img_type}"
    )
    if args.logging:
        log_file = setup_logging(log_dir, run_name)
        print(f"Log file: {log_file}")

    device = torch.device(args.device or ("cuda" if torch.cuda.is_available() else "cpu"))
    use_amp = args.amp and device.type == "cuda"

    model, preprocessor, evaluator, forward_fn = load_model(
        model_name=args.model,
        expand_text=args.expand,
        checkpoint_path="",
        is_stv=args.img_type == "stv",
        config_path=args.config,
    )
    model.to(device)

    trainset = OSMTextImageDataset(root_dir, trainset_path, preprocessor=preprocessor)
    testset = OSMTextImageDataset(root_dir, testset_path, preprocessor=preprocessor)
    trainloader = DataLoader(
        trainset,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.num_workers,
        pin_memory=device.type == "cuda",
    )
    testloader = DataLoader(
        testset,
        batch_size=args.eval_batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=device.type == "cuda",
    )

    print("Config:", args.config)
    print("Version:", args.version)
    print("Image type:", args.img_type)
    print("Image dir:", root_dir)
    print("Train annotation:", trainset_path)
    print("Test annotation:", testset_path)
    print("Train samples:", len(trainset))
    print("Test samples:", len(testset))
    print("Device:", device)
    optimizer = optim.Adam(model.parameters(), lr=args.lr)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)
    scaler = GradScaler(enabled=use_amp)

    best_r_at_1 = 0.0
    best_epoch = -1
    best_path = os.path.join(checkpoint_dir, args.model.replace("/", "_"), f"{run_name}_best.pth")

    for epoch in range(args.epochs):
        model.train()
        total_loss = 0.0

        progress = tqdm(trainloader, desc=f"Epoch {epoch + 1}/{args.epochs}")
        for step, batch in enumerate(progress, start=1):
            optimizer.zero_grad(set_to_none=True)
            with autocast(enabled=use_amp):
                loss = forward_fn(model, batch, device)

            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()

            total_loss += loss.item()
            progress.set_postfix(loss=f"{loss.item():.4f}")

        scheduler.step()
        avg_loss = total_loss / max(1, len(trainloader))
        print(f"Epoch {epoch + 1}/{args.epochs}: loss={avg_loss:.4f}")

        if args.eval_every > 0 and (epoch + 1) % args.eval_every == 0:
            print("Evaluating...")
            r_at_1, r_at_5, r_at_10 = evaluator(
                model=unwrap_model(model),
                dataloader=testloader,
                device=device,
                top_m=args.top_m,
            )
            print(f"Eval: R@1={r_at_1:.2f}%, R@5={r_at_5:.2f}%, R@10={r_at_10:.2f}%")

            if r_at_1 > best_r_at_1:
                best_r_at_1 = r_at_1
                best_epoch = epoch
                if args.logging:
                    save_checkpoint(best_path, model, args, epoch, best_r_at_1)
                    print(f"Saved best checkpoint: {best_path}")

    if args.logging:
        print(f"Best checkpoint: {best_path}")
    print(f"Best R@1: {best_r_at_1:.2f}% at epoch {best_epoch + 1}")


if __name__ == "__main__":
    main()
