"""Adaptive low-light image enhancement (CLAHE+Gamma and Zero-DCE)."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING

import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from src.pipeline.dehaze import dehaze_dcp

if TYPE_CHECKING:
    from src.pipeline.quality import FrameQuality


@dataclass(slots=True)
class EnhancementResult:
    frame: np.ndarray
    luminance: float
    is_low_light: bool
    mode_used: str


def compute_luminance(
    frame: np.ndarray,
    roi_norm: tuple[float, float, float, float] = (0.0, 0.0, 1.0, 1.0),
    stat: str = "mean",
) -> float:
    """HSV Value (max channel) luminance in [0, 255], mean or median inside the normalised ROI."""
    h, w = frame.shape[:2]
    x1, y1 = min(int(roi_norm[0] * w), w - 1), min(int(roi_norm[1] * h), h - 1)
    x2, y2 = max(int(roi_norm[2] * w), x1 + 1), max(int(roi_norm[3] * h), y1 + 1)
    # Strided sampling, not resizing: averaging pixels first would lower the brightest-channel value on noisy frames and
    # make dark_threshold depend on resolution. ~320 samples per side keep a 720p median at ~2 ms (full resolution ~25).
    step = max(1, -(-max(h, w) // 320))
    v = frame[y1:y2:step, x1:x2:step].max(axis=2)
    return float(np.median(v) if stat == "median" else v.mean())


class ClaheGammaEnhancer:
    """Fast CPU-friendly gamma lift + LAB CLAHE contrast enhancement."""

    def __init__(self, gamma: float = 1.6, clahe_clip_limit: float = 2.5, gamma_space: str = "lab_l") -> None:
        self.gamma = gamma
        self.gamma_space = gamma_space
        inv_gamma = 1.0 / max(gamma, 1e-3)
        self._lut = np.array(
            [((i / 255.0) ** inv_gamma) * 255.0 for i in range(256)],
            dtype=np.uint8,
        )
        self._clahe = cv2.createCLAHE(clipLimit=clahe_clip_limit, tileGridSize=(8, 8))

    def enhance(self, frame: np.ndarray) -> np.ndarray:
        if self.gamma_space == "bgr":  # legacy: per-channel gamma shifts hue on dark skin tones
            lab = cv2.cvtColor(cv2.LUT(frame, self._lut), cv2.COLOR_BGR2LAB)
            l_ch, a_ch, b_ch = cv2.split(lab)
        else:
            l_ch, a_ch, b_ch = cv2.split(cv2.cvtColor(frame, cv2.COLOR_BGR2LAB))
            l_ch = cv2.LUT(l_ch, self._lut)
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
    """PyTorch Zero-DCE wrapper (BGR uint8 -> BGR uint8).

    Without real trained weights this is only a fixed global tone curve, not a learned enhancer.
    """

    def __init__(self, device: str = "auto", weights_path: str | None = None) -> None:
        if device == "auto":
            self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        else:
            self.device = torch.device(device)
        self.model = ZeroDCENet().to(self.device).eval()
        if weights_path and Path(weights_path).exists():
            state = torch.load(weights_path, map_location=self.device, weights_only=True)
            self.model.load_state_dict(state, strict=True)

    @torch.inference_mode()
    def enhance(self, frame: np.ndarray) -> np.ndarray:
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        tensor = torch.from_numpy(rgb).permute(2, 0, 1).unsqueeze(0).float().div_(255.0).to(self.device)
        out = self.model(tensor).squeeze(0).mul_(255.0).clamp_(0, 255).byte().permute(1, 2, 0).cpu().numpy()
        return cv2.cvtColor(out, cv2.COLOR_RGB2BGR)


class AdaptiveEnhancer:
    """Applies low-light enhancement selectively when (smoothed, ROI) luminance is below dark_threshold.

    Also removes haze and noise when the optional raw-frame ``quality`` flags them.
    """

    def __init__(
        self,
        mode: str = "auto",
        dark_threshold: float = 75.0,
        gamma: float = 1.6,
        clahe_clip_limit: float = 2.5,
        device: str = "auto",
        zero_dce_weights: str | None = None,
        luminance_stat: str = "median",
        ema_alpha: float = 0.3,
        dark_hysteresis: float = 8.0,
        gamma_space: str = "lab_l",
        denoise: bool = True,
        dehaze: bool = True,
        roi_norm: tuple[float, float, float, float] = (0.0, 0.0, 1.0, 1.0),
        noisy_above_sigma: float = 8.0,
    ) -> None:
        self.mode = mode
        self.dark_threshold = dark_threshold
        self.luminance_stat = luminance_stat
        self.ema_alpha = ema_alpha
        self.dark_hysteresis = dark_hysteresis
        self.denoise = denoise
        self.dehaze = dehaze
        self.roi_norm = roi_norm
        self.noisy_above_sigma = noisy_above_sigma
        self._clahe_gamma = ClaheGammaEnhancer(gamma=gamma, clahe_clip_limit=clahe_clip_limit, gamma_space=gamma_space)
        self._zero_dce: ZeroDCEEnhancer | None = None
        self._device = device
        self._zero_dce_weights = zero_dce_weights
        self._lum_ema: float | None = None
        self._dark = False

    def reset(self) -> None:
        """Forget smoothing/hysteresis state (call when the source changes)."""
        self._lum_ema = None
        self._dark = False

    def _get_zero_dce(self) -> ZeroDCEEnhancer:
        if self._zero_dce is None:
            self._zero_dce = ZeroDCEEnhancer(device=self._device, weights_path=self._zero_dce_weights)
        return self._zero_dce

    def _is_dark(self, lum: float) -> bool:
        a = self.ema_alpha
        self._lum_ema = lum if self._lum_ema is None else a * lum + (1.0 - a) * self._lum_ema
        # Once dark, stay dark until clearly above the threshold: stops on/off flicker near the edge.
        limit = self.dark_threshold + (self.dark_hysteresis if self._dark else 0.0)
        self._dark = self._lum_ema <= limit if self._dark else self._lum_ema < limit
        return self._dark

    def enhance(self, frame: np.ndarray, quality: "FrameQuality | None" = None) -> EnhancementResult:
        lum = (
            quality.luminance
            if quality is not None and self.luminance_stat == "median"
            else compute_luminance(frame, self.roi_norm, self.luminance_stat)
        )
        is_dark = self._is_dark(lum)
        if self.mode == "off":
            return EnhancementResult(frame=frame, luminance=lum, is_low_light=is_dark, mode_used="passthrough")

        out, steps = frame, []
        if self.dehaze and quality is not None and "haze" in quality.conditions:
            out = dehaze_dcp(out)
            steps.append("dehaze")
        if is_dark:
            if self.mode == "zero_dce":
                out = self._get_zero_dce().enhance(out)
                steps.append("zero_dce")
            else:
                out = self._clahe_gamma.enhance(out)
                steps.append("clahe_gamma")
        if self.denoise and quality is not None and quality.noise_sigma > self.noisy_above_sigma:
            out = cv2.bilateralFilter(out, 5, 30, 30)
            steps.append("denoise")

        return EnhancementResult(
            frame=out,
            luminance=lum,
            is_low_light=is_dark,
            mode_used="+".join(steps) or "passthrough",
        )
