"""Model loading and frame encoding shared by the scripts."""
from __future__ import annotations

import torch
import torch.nn.functional as F

IMNET_MEAN = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
IMNET_STD = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)


def preprocess(img_u8: torch.Tensor, size: int = 224) -> torch.Tensor:
    """(N, 3, H, W) uint8 -> normalised float, as the image transform of the evaluation."""
    x = img_u8.float() / 255.0
    x = (x - IMNET_MEAN.to(x.device)) / IMNET_STD.to(x.device)
    if x.shape[-1] != size or x.shape[-2] != size:
        x = F.interpolate(x, size=(size, size), mode="bilinear", antialias=True, align_corners=False)
    return x


def load_model(name: str, device: str = "cuda"):
    """Load a LeWM world model: a Hugging Face repo id of an official checkpoint, or a folder with config.json and
    weights.pt (the output of pfi.finetune)."""
    import stable_worldmodel as swm
    model = swm.wm.utils.load_pretrained(name)
    model = model.to(device).eval()
    model.requires_grad_(False)
    return model


@torch.no_grad()
def encode_images(model, img_u8: torch.Tensor, batch: int = 256, device: str = "cuda", amp: bool = False) -> torch.Tensor:
    """(N, 3, H, W) uint8 -> (N, D) float32 embeddings of the frozen encoder (projector output)."""
    size = int(getattr(getattr(model.encoder, "config", None), "image_size", 224))
    outs = []
    for i in range(0, img_u8.shape[0], batch):
        x = preprocess(img_u8[i:i + batch].to(device), size=size)
        with torch.autocast(device_type="cuda", dtype=torch.float16, enabled=amp and device.startswith("cuda")):
            emb = model.encode({"pixels": x[:, None]})["emb"][:, 0]
        outs.append(emb.float())
    return torch.cat(outs, 0)
