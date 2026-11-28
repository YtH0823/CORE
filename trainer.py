import torch
import torch.distributed as dist
import torch.nn.functional as F


def unwrap_model(model):
    return model.module if hasattr(model, "module") else model


def gather_tensor(tensor):
    if not dist.is_available() or not dist.is_initialized():
        return tensor

    world_size = dist.get_world_size()
    rank = dist.get_rank()
    gathered = [torch.zeros_like(tensor) for _ in range(world_size)]
    dist.all_gather(gathered, tensor)
    gathered[rank] = tensor
    return torch.cat(gathered, dim=0)


def clip_contrastive_forward(model, batch, device):
    """Compute the symmetric CLIP image-text contrastive loss."""

    images = batch["image"].to(device, non_blocking=True)
    texts = batch["text"].to(device, non_blocking=True)
    model_core = unwrap_model(model)

    image_features = F.normalize(model_core.encode_image(images), dim=-1)
    text_features = F.normalize(model_core.encode_text(texts), dim=-1)

    all_images = gather_tensor(image_features)
    all_texts = gather_tensor(text_features)
    logits = model_core.logit_scale.exp() * all_images @ all_texts.t()
    labels = torch.arange(logits.shape[0], device=logits.device, dtype=torch.long)

    loss_image = F.cross_entropy(logits, labels)
    loss_text = F.cross_entropy(logits.t(), labels)
    return (loss_image + loss_text) / 2.0
