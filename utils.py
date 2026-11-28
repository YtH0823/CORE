import logging
import os
import random
import re
import sys

import numpy as np
import torch
from torch.nn import functional as F
from torchvision.transforms import CenterCrop, Resize


class PrintLogger:
    def __init__(self, logger):
        self.logger = logger

    def write(self, message):
        if message.strip():
            self.logger.info(message.strip())

    def flush(self):
        pass


def setup_logging(log_dir, run_name):
    os.makedirs(log_dir, exist_ok=True)
    log_file = os.path.join(log_dir, f"{run_name}.log")

    logging.basicConfig(
        level=logging.INFO,
        format="%(message)s",
        handlers=[logging.FileHandler(log_file), logging.StreamHandler(sys.stdout)],
        force=True,
    )
    sys.stdout = PrintLogger(logging.getLogger())
    return log_file


def setup_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def interpolate_pos_embedding(pos_embedding, new_seq_len):
    pos_embedding = pos_embedding.unsqueeze(0).permute(0, 2, 1)
    pos_embedding = F.interpolate(pos_embedding, size=new_seq_len, mode="linear", align_corners=False)
    return pos_embedding.permute(0, 2, 1).squeeze(0)


def resize_image(preprocess, model):
    original_size = None
    for transform in preprocess.transforms:
        if isinstance(transform, (Resize, CenterCrop)):
            if isinstance(transform.size, int):
                original_size = transform.size
            elif isinstance(transform.size, tuple):
                original_size = transform.size[0]
            transform.size = (original_size, original_size * 2)

    if original_size is None:
        raise ValueError("Could not infer CLIP image size from preprocessing transforms.")

    return original_size, original_size * 2


def resize_img_pos_emb(model, image_height, image_width, rank=0):
    if hasattr(model.visual, "patch_embed") and hasattr(model.visual.patch_embed, "patch_size"):
        patch_size = model.visual.patch_embed.patch_size
        patch_size = patch_size[0] if isinstance(patch_size, tuple) else patch_size
    elif hasattr(model.visual, "conv1") and hasattr(model.visual.conv1, "stride"):
        patch_size = model.visual.conv1.stride[0]
    else:
        raise ValueError("Patch size not found in the model visual encoder.")

    new_height = image_height // patch_size
    new_width = image_width // patch_size

    original_pos_embedding = model.visual.positional_embedding
    cls_token = original_pos_embedding[:1]
    spatial_pos_embedding = original_pos_embedding[1:]

    original_grid_height = int(spatial_pos_embedding.shape[0] ** 0.5)
    original_grid_width = spatial_pos_embedding.shape[0] // original_grid_height

    if original_grid_height == new_height and original_grid_width == new_width:
        if rank == 0:
            print(f"Image position embedding already matches {new_height}x{new_width}.")
        return

    spatial_pos_embedding = spatial_pos_embedding.view(1, original_grid_height, original_grid_width, -1)
    new_spatial_pos_embedding = F.interpolate(
        spatial_pos_embedding.permute(0, 3, 1, 2),
        size=(new_height, new_width),
        mode="bicubic",
        align_corners=False,
    ).permute(0, 2, 3, 1).reshape(new_height * new_width, -1)

    model.visual.positional_embedding = torch.nn.Parameter(
        torch.cat([cls_token, new_spatial_pos_embedding], dim=0).to(original_pos_embedding.device)
    )

    if rank == 0:
        print(
            "Image position embedding resized "
            f"from {original_grid_height}x{original_grid_width} to {new_height}x{new_width}."
        )


def sanitize_filename(filename):
    return re.sub(r"[^A-Za-z0-9_.-]+", "_", filename)
