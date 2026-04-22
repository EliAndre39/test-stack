import math
from collections import deque
from typing import Any

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from torchvision.models import ResNet18_Weights, resnet18

from ethrc_rl_stack.policies.base import Policy


class FlowMatchingPolicy(Policy):
    def __init__(
        self,
        action_keys: list[str],
        state_dim: int | None = None,
        state_keys: list[str] | None = None,
        image_keys: list[str] | None = None,
        action_horizon: int = 8,
        hidden_dim: int = 512,
        time_dim: int = 64,
        inference_steps: int = 16,
        pretrained: bool = True,
        freeze_encoders: bool = True,
        image_size: int = 224,
    ) -> None:
        super().__init__()
        self.action_keys = action_keys
        self.action_dim = len(action_keys)
        self.state_keys = state_keys or []
        self.state_dim = state_dim if state_dim is not None else len(self.state_keys)
        if self.state_dim <= 0:
            raise ValueError("state_dim must be positive or implied by state_keys")
        self.image_keys = image_keys or []
        self.action_horizon = action_horizon
        self.time_dim = time_dim
        self.inference_steps = inference_steps
        self.freeze_encoders = freeze_encoders
        self.image_size = image_size
        self._action_queue: deque[torch.Tensor] = deque()

        weights = ResNet18_Weights.DEFAULT if pretrained else None
        self.image_encoders = nn.ModuleDict(
            {key: self._make_encoder(weights) for key in self.image_keys}
        )
        self.image_feature_dim = 512 * len(self.image_keys)
        cond_dim = self.state_dim + self.image_feature_dim
        flow_dim = self.action_horizon * self.action_dim
        self.register_buffer(
            "time_frequencies",
            torch.exp(
                -math.log(10000.0)
                * torch.arange(time_dim // 2, dtype=torch.float32)
                / max(time_dim // 2 - 1, 1)
            ),
            persistent=False,
        )
        self.register_buffer(
            "image_mean",
            torch.tensor([0.485, 0.456, 0.406], dtype=torch.float32).view(1, 3, 1, 1),
            persistent=False,
        )
        self.register_buffer(
            "image_std",
            torch.tensor([0.229, 0.224, 0.225], dtype=torch.float32).view(1, 3, 1, 1),
            persistent=False,
        )
        self.mlp = nn.Sequential(
            nn.Linear(cond_dim + flow_dim + time_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, flow_dim),
        )

    @staticmethod
    def _make_encoder(weights: ResNet18_Weights | None) -> nn.Module:
        encoder = resnet18(weights=weights)
        encoder.fc = nn.Identity()
        return encoder

    def _device(self) -> torch.device:
        return next(self.parameters()).device

    def _lookup(self, batch: dict[str, Any], key: str) -> Any:
        if key in batch:
            return batch[key]
        if "." not in key:
            return None
        current: Any = batch
        for part in key.split("."):
            if not isinstance(current, dict) or part not in current:
                return None
            current = current[part]
        return current

    def _to_tensor(self, value: Any) -> torch.Tensor:
        if isinstance(value, torch.Tensor):
            return value.to(self._device())
        if isinstance(value, np.ndarray):
            return torch.from_numpy(value).to(self._device())
        return torch.as_tensor(value, device=self._device())

    def _extract_state(self, batch: dict[str, Any]) -> torch.Tensor:
        for key in ("observation.state", "state"):
            value = self._lookup(batch, key)
            if value is not None:
                state = self._to_tensor(value).float()
                return state if state.ndim > 1 else state.unsqueeze(0)
        if not self.state_keys:
            raise KeyError("state not found in batch and no state_keys were provided")
        state = torch.stack(
            [self._to_tensor(self._lookup(batch, key)).float() for key in self.state_keys],
            dim=-1,
        )
        return state if state.ndim > 1 else state.unsqueeze(0)

    def _extract_actions(self, batch: dict[str, Any]) -> torch.Tensor:
        for key in ("action", "actions", "target_action"):
            value = self._lookup(batch, key)
            if value is not None:
                action = self._to_tensor(value).float()
                break
        else:
            action = torch.stack(
                [self._to_tensor(self._lookup(batch, key)).float() for key in self.action_keys],
                dim=-1,
            )
        if action.ndim == 1:
            action = action.unsqueeze(0).unsqueeze(1)
        elif action.ndim == 2:
            action = action.unsqueeze(1)
        if action.shape[1] == 1 and self.action_horizon > 1:
            action = action.repeat(1, self.action_horizon, 1)
        if action.shape[-1] != self.action_dim:
            raise ValueError(f"expected action_dim={self.action_dim}, got {action.shape[-1]}")
        return action

    def _prepare_image(self, value: Any) -> torch.Tensor:
        image = self._to_tensor(value).float()
        if image.ndim == 3:
            image = image.unsqueeze(0)
        if image.ndim != 4:
            raise ValueError(f"expected image with 3 or 4 dims, got {image.shape}")
        if image.shape[-1] == 3 and image.shape[1] != 3:
            image = image.permute(0, 3, 1, 2)
        if image.shape[1] != 3:
            raise ValueError(f"expected RGB image, got {image.shape}")
        if image.max() > 1:
            image = image / 255.0
        if image.shape[-2:] != (self.image_size, self.image_size):
            image = F.interpolate(
                image,
                size=(self.image_size, self.image_size),
                mode="bilinear",
                align_corners=False,
            )
        return (image - self.image_mean) / self.image_std

    def _encode_condition(self, batch: dict[str, Any]) -> torch.Tensor:
        feats = [self._extract_state(batch)]
        for key, encoder in self.image_encoders.items():
            value = self._lookup(batch, key)
            if value is None:
                raise KeyError(f"missing image key: {key}")
            image = self._prepare_image(value)
            if self.freeze_encoders:
                encoder.eval()
                with torch.no_grad():
                    feat = encoder(image)
            else:
                feat = encoder(image)
            feats.append(feat)
        return torch.cat(feats, dim=-1)

    def _time_embedding(self, t: torch.Tensor) -> torch.Tensor:
        t = t.view(-1, 1).float()
        if self.time_dim == 0:
            return t.new_zeros((t.shape[0], 0))
        angles = 2 * math.pi * t * self.time_frequencies.view(1, -1)
        emb = torch.cat([torch.sin(angles), torch.cos(angles)], dim=-1)
        if emb.shape[-1] < self.time_dim:
            emb = F.pad(emb, (0, self.time_dim - emb.shape[-1]))
        return emb

    def _predict_velocity(
        self,
        cond: torch.Tensor,
        noisy_action: torch.Tensor,
        t: torch.Tensor,
    ) -> torch.Tensor:
        flat_action = noisy_action.flatten(1)
        model_in = torch.cat([cond, flat_action, self._time_embedding(t)], dim=-1)
        return self.mlp(model_in).view(-1, self.action_horizon, self.action_dim)

    def forward(self, batch: dict[str, Any]) -> dict[str, torch.Tensor]:
        action = self._extract_actions(batch)
        cond = self._encode_condition(batch)
        t = batch.get("time")
        if t is None:
            t = torch.rand(action.shape[0], device=action.device)
        else:
            t = self._to_tensor(t).float().view(-1)
        noise = batch.get("noise")
        if noise is None:
            noise = torch.randn_like(action)
        else:
            noise = self._to_tensor(noise).float().view_as(action)
        noisy_action = batch.get("noisy_action")
        if noisy_action is None:
            noisy_action = (1 - t.view(-1, 1, 1)) * noise + t.view(-1, 1, 1) * action
        else:
            noisy_action = self._to_tensor(noisy_action).float().view_as(action)
        target_v = action - noise
        pred_v = self._predict_velocity(cond, noisy_action, t)
        return {
            "pred_v": pred_v,
            "target_v": target_v,
            "time": t,
            "noisy_action": noisy_action,
        }

    def compute_loss(
        self,
        batch: dict[str, Any],
        outputs: dict[str, torch.Tensor] | None = None,
    ) -> torch.Tensor:
        outputs = self.forward(batch) if outputs is None else outputs
        return F.mse_loss(outputs["pred_v"], outputs["target_v"])

    def reset(self) -> None:
        self._action_queue.clear()

    @torch.no_grad()
    def act(self, obs: dict[str, Any]) -> dict[str, float]:
        if self._action_queue:
            action = self._action_queue.popleft()
        else:
            cond = self._encode_condition(obs)
            sample = torch.randn(
                1,
                self.action_horizon,
                self.action_dim,
                device=self._device(),
            )
            dt = 1.0 / self.inference_steps
            for step in range(self.inference_steps):
                t = torch.full((1,), step * dt, device=sample.device)
                sample = sample + dt * self._predict_velocity(cond, sample, t)
            for future in sample[0, 1:]:
                self._action_queue.append(future.detach().clone())
            action = sample[0, 0]
        return {key: float(value) for key, value in zip(self.action_keys, action)}
