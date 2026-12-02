"""Image-based student policy for vision reach (trained by distill.py).

A small CNN turns the camera image into 2D "keypoints" with a spatial softmax (for each
feature map, the expected image position of where it fires). Keypoints suit this task:
the policy mostly needs to know where the object and the arm are in the image. They are
joined with proprioception (joint angles, velocity, tip FK, previous action) and an MLP
outputs the action. A second head predicts the target position from the keypoints alone;
it is trained alongside the action and doubles as a check of what the network sees.
"""

from __future__ import annotations

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F


class SpatialSoftmax(nn.Module):
    """(B, C, H, W) feature maps -> (B, 2C) expected (x, y) in [-1, 1] per channel."""

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, c, h, w = x.shape
        probs = F.softmax(x.reshape(b, c, h * w), dim=-1).reshape(b, c, h, w)
        ys = torch.linspace(-1.0, 1.0, h, device=x.device)
        xs = torch.linspace(-1.0, 1.0, w, device=x.device)
        ex = (probs.sum(dim=2) * xs).sum(dim=-1)
        ey = (probs.sum(dim=3) * ys).sum(dim=-1)
        return torch.cat([ex, ey], dim=1)


class StudentPolicy(nn.Module):
    def __init__(self, proprio_dim: int, act_dim: int = 5, keypoints: int = 32, hidden: int = 256):
        super().__init__()
        self.config = {"proprio_dim": proprio_dim, "act_dim": act_dim, "keypoints": keypoints, "hidden": hidden}
        self.encoder = nn.Sequential(
            nn.Conv2d(3, 32, 5, stride=2, padding=2),
            nn.ReLU(),
            nn.Conv2d(32, 64, 3, stride=2, padding=1),
            nn.ReLU(),
            nn.Conv2d(64, 64, 3, padding=1),
            nn.ReLU(),
            nn.Conv2d(64, keypoints, 3, padding=1),
            SpatialSoftmax(),
        )
        feat = 2 * keypoints
        self.policy = nn.Sequential(
            nn.Linear(feat + proprio_dim, hidden),
            nn.ReLU(),
            nn.Linear(hidden, hidden),
            nn.ReLU(),
            nn.Linear(hidden, act_dim),
            nn.Tanh(),
        )
        self.target_head = nn.Sequential(nn.Linear(feat, 128), nn.ReLU(), nn.Linear(128, 3))

    @staticmethod
    def image_to_input(images: torch.Tensor) -> torch.Tensor:
        """(B, H, W, 3) uint8 -> (B, 3, H, W) float in [-0.5, 0.5]."""
        return images.permute(0, 3, 1, 2).float() / 255.0 - 0.5

    def forward(self, images: torch.Tensor, proprio: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """images: (B, 3, H, W) float from image_to_input. Returns (action, target_xyz)."""
        kp = self.encoder(images)
        return self.policy(torch.cat([kp, proprio], dim=1)), self.target_head(kp)

    @torch.no_grad()
    def act(self, image, proprio) -> np.ndarray:
        """One step from numpy arrays: (H, W, 3) uint8 and (P,) float32 -> (A,) numpy action."""
        dev = next(self.parameters()).device
        img = self.image_to_input(torch.as_tensor(image, device=dev).unsqueeze(0))
        a, _ = self(img, torch.as_tensor(proprio, device=dev).unsqueeze(0))
        return a[0].cpu().numpy()


def augment(images: torch.Tensor, pad: int = 4, generator: torch.Generator | None = None) -> torch.Tensor:
    """Training-time augmentation on (B, 3, H, W) floats: random shift of up to `pad`
    pixels, per-image brightness and contrast jitter, and pixel noise."""
    b, _, h, w = images.shape
    dev = images.device
    x = F.pad(images, (pad, pad, pad, pad), mode="replicate")
    dx = torch.randint(0, 2 * pad + 1, (b,), device=dev, generator=generator)
    dy = torch.randint(0, 2 * pad + 1, (b,), device=dev, generator=generator)
    rows = (dy[:, None] + torch.arange(h, device=dev)[None, :])[:, None, :, None].expand(b, 3, h, w + 2 * pad)
    x = torch.gather(x, 2, rows)
    cols = (dx[:, None] + torch.arange(w, device=dev)[None, :])[:, None, None, :].expand(b, 3, h, w)
    x = torch.gather(x, 3, cols)
    brightness = (torch.rand(b, 1, 1, 1, device=dev, generator=generator) - 0.5) * 0.3
    contrast = 1.0 + (torch.rand(b, 1, 1, 1, device=dev, generator=generator) - 0.5) * 0.4
    mean = x.mean(dim=(1, 2, 3), keepdim=True)
    x = (x - mean) * contrast + mean + brightness
    return x + 0.02 * torch.randn(x.shape, device=dev, generator=generator)


def save_student(model: StudentPolicy, path) -> None:
    torch.save({"config": model.config, "state_dict": model.state_dict()}, path)


def load_student(path, device: str = "cpu") -> StudentPolicy:
    ckpt = torch.load(path, map_location=device, weights_only=True)
    model = StudentPolicy(**ckpt["config"]).to(device)
    model.load_state_dict(ckpt["state_dict"])
    model.eval()
    return model
