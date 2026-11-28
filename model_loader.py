import os
import sys

import clip
import torch
import yaml

from evaluate import evaluate_clip
from trainer import clip_contrastive_forward
from utils import interpolate_pos_embedding, resize_image, resize_img_pos_emb


MAX_TEXT_LEN = 300
SUPPORTED_MODEL = "CLIP-L/14@336"


class ClipPreprocessor:
    def __init__(self, image_preprocess, expand_text=True):
        self.image_preprocess = image_preprocess
        self.expand_text = expand_text

    def __call__(self, image, text):
        image_tensor = self.image_preprocess(image)
        if self.expand_text:
            text_tensor = clip.tokenize(text, context_length=MAX_TEXT_LEN, truncate=True).squeeze(0)
        else:
            text_tensor = clip.tokenize(text, truncate=True).squeeze(0)
        return image_tensor, text_tensor


def _load_config(config_path):
    with open(config_path, "r", encoding="utf-8") as config_file:
        config = yaml.safe_load(config_file)

    hf_endpoint = config.get("hf_endpoint")
    if hf_endpoint:
        os.environ["HF_ENDPOINT"] = hf_endpoint

    for custom_path in config.get("custom_paths", []):
        if custom_path and custom_path not in sys.path:
            sys.path.append(custom_path)

    return config


def _load_clip_l14_336():
    model, preprocess = clip.load("ViT-L/14@336px", device="cpu")
    model = model.float()
    print("Text position embedding:", tuple(model.positional_embedding.shape))
    return model, preprocess


def _expand_text_position_embedding(model, max_text_len):
    model.positional_embedding = torch.nn.Parameter(
        interpolate_pos_embedding(model.positional_embedding, max_text_len)
    )

    mask = torch.empty(max_text_len, max_text_len)
    mask.fill_(float("-inf"))
    mask.triu_(1)
    for block in model.transformer.resblocks:
        block.attn_mask = mask

    print("Expanded text position embedding:", tuple(model.positional_embedding.shape))


def load_model(
    model_name=SUPPORTED_MODEL,
    expand_text=True,
    checkpoint_path="",
    is_stv=False,
    config_path="config.yaml",
):
    """Load the backbone used by our method.

    Open-source training intentionally supports only our released method:
    CLIP-L/14@336 with optional long-text position interpolation.
    """

    _load_config(config_path)
    if model_name != SUPPORTED_MODEL:
        raise ValueError(f"Only {SUPPORTED_MODEL} is supported in this release.")

    model, preprocess = _load_clip_l14_336()
    if expand_text:
        _expand_text_position_embedding(model, MAX_TEXT_LEN)

    if is_stv:
        image_size = resize_image(preprocess, model)
        resize_img_pos_emb(model, image_size[0], image_size[1])
        print("Street-view image size:", image_size)

    preprocessor = ClipPreprocessor(preprocess, expand_text=expand_text)

    if checkpoint_path:
        if not os.path.exists(checkpoint_path):
            raise FileNotFoundError(f"Checkpoint not found: {checkpoint_path}")
        state_dict = torch.load(checkpoint_path, map_location="cpu")
        msg = model.load_state_dict(state_dict, strict=False)
        print(f"Loaded checkpoint: {checkpoint_path}")
        print(msg)

    print(f"Backbone parameters: {sum(p.numel() for p in model.parameters()) / 1e6:.2f}M")
    return model, preprocessor, evaluate_clip, clip_contrastive_forward
