from abc import ABC, abstractmethod
from typing import Any

import torch
from torch import nn


class Policy(nn.Module, ABC):
    def __init__(self) -> None:
        super().__init__()

    @abstractmethod
    def forward(self, batch: dict[str, Any]) -> Any:
        raise NotImplementedError

    @abstractmethod
    def compute_loss(
        self,
        batch: dict[str, Any],
        outputs: Any | None = None,
    ) -> Any:
        raise NotImplementedError

    def reset(self) -> None:
        pass

    @torch.no_grad()
    @abstractmethod
    def act(self, obs: dict[str, Any]) -> dict[str, float]:
        raise NotImplementedError
