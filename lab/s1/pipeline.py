from __future__ import annotations
import numpy as np
import torch
import torch.nn.functional as F
import torchvision
from lab.common import DATA

IMAGE_SIZE = 64
BATCH_SIZE = 64
INFER_BATCH = 256
NUM_WORKERS = 0
MEAN = torch.tensor([0.491, 0.482, 0.447]).view(1, 3, 1, 1)
STD = torch.tensor([0.247, 0.243, 0.262]).view(1, 3, 1, 1)
_NORM_CACHE = {}

def _norm_tensors(device):
    if device not in _NORM_CACHE:
        _NORM_CACHE[device] = (MEAN.to(device), STD.to(device))
    return _NORM_CACHE[device]

def _preprocess(x: torch.Tensor, half: bool = False) -> torch.Tensor:
    if x.dtype == torch.uint8:
        x = x.float().div_(255.0)
    if x.shape[-2:] != (IMAGE_SIZE, IMAGE_SIZE):
        x = F.interpolate(x, size=(IMAGE_SIZE, IMAGE_SIZE), mode="bilinear", align_corners=False)
    m, s = _norm_tensors(x.device)
    x = (x - m) / s
    if half:
        x = x.half().to(memory_format=torch.channels_last)
    return x

class ParcelImages(torch.utils.data.Dataset):
    def __init__(self, split: str):
        d = np.load(DATA / "cifar10k.npz")
        self.x = torch.from_numpy(d[f"x_{split}"]).permute(0, 3, 1, 2).contiguous()
        self.y = torch.from_numpy(d[f"y_{split}"]).long()
    def __len__(self): return len(self.y)
    def __getitem__(self, i): return self.x[i], self.y[i]

def build_model() -> torch.nn.Module:
    return torchvision.models.resnet18(num_classes=10)

def make_optimizer(model):
    return torch.optim.SGD(model.parameters(), lr=0.1, momentum=0.9, weight_decay=5e-4)

def train_loader():
    return torch.utils.data.DataLoader(ParcelImages("train"), batch_size=BATCH_SIZE,
                                       shuffle=True, num_workers=NUM_WORKERS, pin_memory=True)

def infer_loader():
    return torch.utils.data.DataLoader(ParcelImages("test"), batch_size=INFER_BATCH,
                                       shuffle=False, num_workers=NUM_WORKERS, pin_memory=True)

def train_one_epoch(model, opt, loader, device) -> list[float]:
    torch.backends.cudnn.benchmark = True
    model.to(memory_format=torch.channels_last).train()
    scaler = torch.amp.GradScaler("cuda")
    losses = []
    for x, y in loader:
        x = _preprocess(x.to(device, non_blocking=True)).to(memory_format=torch.channels_last)
        y = y.to(device, non_blocking=True)
        opt.zero_grad(set_to_none=True)
        with torch.amp.autocast("cuda", dtype=torch.float16):
            loss = F.cross_entropy(model(x), y)
        scaler.scale(loss).backward()
        scaler.step(opt)
        scaler.update()
        losses.append(loss.detach())
    return [float(l) for l in torch.stack(losses).cpu()]

def prepare_for_inference(model, device):
    torch.backends.cudnn.benchmark = True
    return model.to(device, dtype=torch.float16, memory_format=torch.channels_last).eval()

@torch.no_grad()
def infer_step(model, x):
    return model(_preprocess(x, half=True))
