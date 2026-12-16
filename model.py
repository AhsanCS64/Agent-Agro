import hashlib
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch import nn

ROOT = Path(__file__).resolve().parent
LOCAL = ROOT.parent / "Model Files" / "ai-capstone-pytorch-best-model-20250713.pth"
SHA = "11589d39e773092139ab408f7ad0a4c990bfd4a820dd831e5f6f9b9deaed2bfc"
LABELS = ("Non-agricultural", "Agricultural")


def load_model(repo=""):
    path = LOCAL
    if repo:
        from huggingface_hub import hf_hub_download
        path = Path(hf_hub_download(repo, "agent-agro.pth"))
    with path.open("rb") as f:
        if hashlib.file_digest(f, "sha256").hexdigest() != SHA:
            raise ValueError("Unexpected checkpoint checksum")
    layers = []
    channels = 3
    for width in (32, 64, 128, 256, 512, 1024):
        layers.extend([nn.Conv2d(channels, width, 5, padding=2), nn.ReLU(),
                       nn.MaxPool2d(2), nn.BatchNorm2d(width)])
        channels = width
    net = nn.Sequential(*layers, nn.AdaptiveAvgPool2d(1), nn.Flatten(),
                        nn.Linear(1024, 2048), nn.ReLU(), nn.BatchNorm1d(2048),
                        nn.Dropout(0.4), nn.Linear(2048, 2))
    net.load_state_dict(torch.load(path, map_location="cpu", weights_only=True))
    return net.eval()


def preprocess(images):
    pixels = np.stack([np.asarray(im.convert("RGB").resize((64, 64), Image.Resampling.BILINEAR))
                       for im in images])
    x = torch.from_numpy(pixels).float() / 255
    x = (x - torch.tensor([.485, .456, .406])) / torch.tensor([.229, .224, .225])
    return x.permute(0, 3, 1, 2)


@torch.inference_mode()
def predict(net, images):
    return net(preprocess(images)).softmax(1).numpy()
