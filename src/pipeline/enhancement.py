"""Adaptive low-light image enhancement (CLAHE+Gamma and Zero-DCE)."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


@dataclass(slots=True)
class EnhancementResult:
    frame: np.ndarray
    luminance: float
    is_low_light: bool
    mode_used: str


def compute_luminance(frame: np.ndarray) -> float:
    """Compute mean HSV Value channel luminance in [0, 255]."""
    hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
    return float(hsv[:, :, 2].mean())


class ClaheGammaEnhancer:
    """Fast CPU-friendly gamma lift + LAB CLAHE contrast enhancement."""

    def __init__(self, gamma: float = 1.6, clahe_clip_limit: float = 2.5) -> None:
        self.gamma = gamma
        inv_gamma = 1.0 / max(gamma, 1e-3)
        self._lut = np.array(
            [((i / 255.0) ** inv_gamma) * 255.0 for i in range(256)],
            dtype=np.uint8,
        )
        self._clahe = cv2.createCLAHE(clipLimit=clahe_clip_limit, tileGridSize=(8, 8))

    def enhance(self, frame: np.ndarray) -> np.ndarray:
        lifted = cv2.LUT(frame, self._lut)
        lab = cv2.cvtColor(lifted, cv2.COLOR_BGR2LAB)
        l_ch, a_ch, b_ch = cv2.split(lab)
        l_ch = self._clahe.apply(l_ch)
        return cv2.cvtColor(cv2.merge((l_ch, a_ch, b_ch)), cv2.COLOR_LAB2BGR)


class ZeroDCENet(nn.Module):
    """Lightweight 7-layer Zero-Reference Deep Curve Estimation network (8 LE-curve steps)."""

    def __init__(self, num_iters: int = 8) -> None:
        super().__init__()
        self.num_iters = num_iters
        c = 32
        self.e_conv1 = nn.Conv2d(3, c, 3, 1, 1)
        self.e_conv2 = nn.Conv2d(c, c, 3, 1, 1)
        self.e_conv3 = nn.Conv2d(c, c, 3, 1, 1)
        self.e_conv4 = nn.Conv2d(c, c, 3, 1, 1)
        self.e_conv5 = nn.Conv2d(c * 2, c, 3, 1, 1)
        self.e_conv6 = nn.Conv2d(c * 2, c, 3, 1, 1)
        self.e_conv7 = nn.Conv2d(c * 2, 3 * num_iters, 3, 1, 1)
        # Neutral zero-weight + positive bias yields spatially uniform curve lift without random color artifacts
        nn.init.zeros_(self.e_conv7.weight)
        nn.init.constant_(self.e_conv7.bias, 0.45)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x1 = F.relu(self.e_conv1(x))
        x2 = F.relu(self.e_conv2(x1))
        x3 = F.relu(self.e_conv3(x2))
        x4 = F.relu(self.e_conv4(x3))
        x5 = F.relu(self.e_conv5(torch.cat([x3, x4], dim=1)))
        x6 = F.relu(self.e_conv6(torch.cat([x2, x5], dim=1)))
        x_r = torch.tanh(self.e_conv7(torch.cat([x1, x6], dim=1)))
        alphas = torch.split(x_r, 3, dim=1)
        out = x
        for alpha in alphas:
            out = out + alpha * out * (1.0 - out)
        return torch.clamp(out, 0.0, 1.0)


class ZeroDCEEnhancer:
    """PyTorch Zero-DCE enhancer wrapper operating in BGR uint8 -> BGR uint8."""

    def __init__(self, device: str = "auto", weights_path: str | None = None) -> None:
        if device == "auto":
            self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        else:
            self.device = torch.device(device)
        self.model = ZeroDCENet().to(self.device).eval()
        if weights_path and Path(weights_path).exists():
            state = torch.load(weights_path, map_location=self.device, weights_only=True)
            self.model.load_state_dict(state, strict=False)

    @torch.inference_mode()
    def enhance(self, frame: np.ndarray) -> np.ndarray:
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        tensor = torch.from_numpy(rgb).permute(2, 0, 1).unsqueeze(0).float().div_(255.0).to(self.device)
        out = self.model(tensor).squeeze(0).mul_(255.0).clamp_(0, 255).byte().permute(1, 2, 0).cpu().numpy()
        return cv2.cvtColor(out, cv2.COLOR_RGB2BGR)


class AdaptiveEnhancer:
    """Applies low-light enhancement selectively when luminance drops below dark_threshold."""

    def __init__(
        self,
        mode: str = "auto",
        dark_threshold: float = 75.0,
        gamma: float = 1.6,
        clahe_clip_limit: float = 2.5,
        device: str = "auto",
        zero_dce_weights: str | None = None,
    ) -> None:
        self.mode = mode
        self.dark_threshold = dark_threshold
        self._clahe_gamma = ClaheGammaEnhancer(gamma=gamma, clahe_clip_limit=clahe_clip_limit)
        self._zero_dce: ZeroDCEEnhancer | None = None
        self._device = device
        self._zero_dce_weights = zero_dce_weights

    def _get_zero_dce(self) -> ZeroDCEEnhancer:
        if self._zero_dce is None:
            self._zero_dce = ZeroDCEEnhancer(device=self._device, weights_path=self._zero_dce_weights)
        return self._zero_dce

    def enhance(self, frame: np.ndarray) -> EnhancementResult:
        mode = self.mode
        lum = compute_luminance(frame)
        is_dark = lum < self.dark_threshold
        if mode == "off" or not is_dark:
            return EnhancementResult(frame=frame, luminance=lum, is_low_light=is_dark, mode_used="passthrough")

        active_mode = "clahe_gamma" if mode == "auto" else mode

        if active_mode == "zero_dce":
            enhanced = self._get_zero_dce().enhance(frame)
        else:
            active_mode = "clahe_gamma"
            enhanced = self._clahe_gamma.enhance(frame)

        return EnhancementResult(
            frame=enhanced,
            luminance=lum,
            is_low_light=True,
            mode_used=active_mode,
        )
