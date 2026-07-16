from __future__ import annotations

import torch
import torch.nn as nn


class PiecewiseExponentialSurvivalLoss(nn.Module):
    """Censored piecewise-exponential negative log likelihood.

    `interval_hazard` is a daily event rate for each interval defined by
    `horizon_days`. For the default horizons [7, 30, 90, 180, 365], intervals
    are (0,7], (7,30], (30,90], (90,180], and (180,365].
    """

    def __init__(self, horizon_days: list[int] | tuple[int, ...], eps: float = 1e-8):
        super().__init__()
        if not horizon_days:
            raise ValueError("horizon_days must not be empty.")
        horizons = torch.as_tensor(sorted(int(day) for day in horizon_days), dtype=torch.float32)
        if bool(torch.any(horizons <= 0)):
            raise ValueError(f"Invalid horizon_days: {horizon_days}")
        bounds = torch.cat([torch.zeros(1, dtype=torch.float32), horizons], dim=0)
        durations = bounds[1:] - bounds[:-1]
        self.register_buffer("bounds", bounds)
        self.register_buffer("upper_bounds", bounds[1:])
        self.register_buffer("durations", durations)
        self.eps = float(eps)

    @property
    def max_time(self) -> float:
        return float(self.bounds[-1].item())

    def forward(
        self,
        interval_hazard: torch.Tensor,
        times: torch.Tensor,
        events: torch.Tensor,
    ) -> torch.Tensor:
        if interval_hazard.dim() != 2:
            raise ValueError(
                f"interval_hazard must have shape (B,K), got {tuple(interval_hazard.shape)}"
            )
        if interval_hazard.size(1) != self.durations.numel():
            raise ValueError(
                f"Expected {self.durations.numel()} hazard intervals, got {interval_hazard.size(1)}"
            )

        hazards = interval_hazard.clamp_min(self.eps)
        dtype = hazards.dtype
        device = hazards.device
        bounds = self.bounds.to(device=device, dtype=dtype)
        upper_bounds = self.upper_bounds.to(device=device, dtype=dtype)
        durations = self.durations.to(device=device, dtype=dtype)

        t = times.to(device=device, dtype=dtype).view(-1)
        e = events.to(device=device, dtype=dtype).view(-1).clamp(0.0, 1.0)
        if t.numel() != hazards.size(0):
            raise ValueError(f"times batch size {t.numel()} != hazard batch size {hazards.size(0)}")
        t = t.clamp(min=0.0, max=float(bounds[-1].item()))

        interval_idx = torch.bucketize(t, upper_bounds, right=False)
        interval_idx = interval_idx.clamp(min=0, max=hazards.size(1) - 1)

        interval_cumhaz = hazards * durations.unsqueeze(0)
        cumsum = interval_cumhaz.cumsum(dim=1)
        prev_cumsum = torch.cat([torch.zeros_like(cumsum[:, :1]), cumsum[:, :-1]], dim=1)
        full_before = prev_cumsum.gather(1, interval_idx.unsqueeze(1)).squeeze(1)

        lower = bounds.gather(0, interval_idx)
        elapsed = (t - lower).clamp_min(0.0)
        hazard_at_t = hazards.gather(1, interval_idx.unsqueeze(1)).squeeze(1)
        partial = full_before + hazard_at_t * elapsed

        nll = partial - e * torch.log(hazard_at_t + self.eps)
        return nll.mean()


def cumulative_risk_from_hazards(
    interval_hazard: torch.Tensor,
    horizon_days: list[int] | tuple[int, ...],
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Return cumulative hazard, survival, and cumulative risk."""

    if interval_hazard.dim() != 2:
        raise ValueError(
            f"interval_hazard must have shape (B,K), got {tuple(interval_hazard.shape)}"
        )
    bounds = torch.as_tensor(
        [0, *[int(day) for day in horizon_days]],
        dtype=interval_hazard.dtype,
        device=interval_hazard.device,
    )
    durations = bounds[1:] - bounds[:-1]
    if durations.numel() != interval_hazard.size(1):
        raise ValueError(
            f"Expected {durations.numel()} hazard intervals, got {interval_hazard.size(1)}"
        )
    cumulative_hazard = (interval_hazard * durations.unsqueeze(0)).cumsum(dim=1)
    survival = torch.exp(-cumulative_hazard)
    risk = 1.0 - survival
    return cumulative_hazard, survival, risk


def logits_from_probabilities(probabilities: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    probs = probabilities.clamp(float(eps), 1.0 - float(eps))
    return torch.logit(probs)

