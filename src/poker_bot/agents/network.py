# Generated with OpenAI Codex; see ATTRIBUTION.md.
from dataclasses import dataclass
import math

import torch
from torch import nn
from torch.distributions import Categorical


@dataclass(frozen=True, slots=True)
class ModelConfig:
    input_dim: int = 388
    hidden_sizes: tuple[int, ...] = (128, 128)
    action_dim: int = 9
    separate_value_network: bool = False

    def __post_init__(self) -> None:
        if type(self.separate_value_network) is not bool:
            raise ValueError("separate_value_network must be boolean")
        if type(self.input_dim) is not int or self.input_dim <= 0:
            raise ValueError("input_dim must be a positive integer")
        if (
            not isinstance(self.hidden_sizes, tuple) or not self.hidden_sizes
            or any(type(width) is not int or width <= 0 for width in self.hidden_sizes)
        ):
            raise ValueError("hidden_sizes must be a nonempty tuple of positive integers")
        if type(self.action_dim) is not int or self.action_dim != 9:
            raise ValueError("action_dim must match the nine-action environment")


def masked_distribution(logits: torch.Tensor, masks: torch.Tensor) -> Categorical:
    if logits.ndim != 2 or logits.shape[0] == 0 or logits.shape[1] != 9:
        raise ValueError("logits must have shape [nonempty batch, 9]")
    if masks.shape != logits.shape or masks.dtype != torch.bool or masks.device != logits.device:
        raise ValueError("masks must be boolean and match logits shape/device")
    if not logits.is_floating_point() or not torch.isfinite(logits).all():
        raise ValueError("logits must be finite floating-point values")
    if not masks.any(dim=-1).all():
        raise ValueError("every row must allow at least one legal action")
    return Categorical(logits=logits.masked_fill(~masks, -torch.inf))


@dataclass(frozen=True, slots=True)
class ActionEvaluation:
    log_probabilities: torch.Tensor
    entropy: torch.Tensor
    values: torch.Tensor
    type_entropy: torch.Tensor | None = None


class ActorCritic(nn.Module):
    def __init__(self, config: ModelConfig | None = None) -> None:
        super().__init__()
        self.config = config or ModelConfig()
        layers = []
        width = self.config.input_dim
        for next_width in self.config.hidden_sizes:
            layer = nn.Linear(width, next_width)
            nn.init.orthogonal_(layer.weight, gain=math.sqrt(2))
            nn.init.zeros_(layer.bias)
            layers.extend((layer, nn.Tanh()))
            width = next_width
        self.trunk = nn.Sequential(*layers)
        if self.config.separate_value_network:
            value_layers = []
            value_width = self.config.input_dim
            for next_width in self.config.hidden_sizes:
                layer = nn.Linear(value_width, next_width)
                nn.init.orthogonal_(layer.weight, gain=math.sqrt(2))
                nn.init.zeros_(layer.bias)
                value_layers.extend((layer, nn.Tanh()))
                value_width = next_width
            self.value_trunk = nn.Sequential(*value_layers)
        self.policy_head = nn.Linear(width, self.config.action_dim)
        self.value_head = nn.Linear(width, 1)
        nn.init.orthogonal_(self.policy_head.weight, gain=0.01)
        nn.init.orthogonal_(self.value_head.weight, gain=1.0)
        nn.init.zeros_(self.policy_head.bias)
        nn.init.zeros_(self.value_head.bias)

    @classmethod
    def seeded(cls, seed: int = 0, config: ModelConfig | None = None) -> "ActorCritic":
        # Isolate CPU initialization from caller and opponent RNG streams.
        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(seed)
            return cls(config)

    def forward(self, features: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        if features.ndim != 2 or features.shape[0] == 0 or features.shape[1] != self.config.input_dim:
            raise ValueError(f"features must have shape [nonempty batch, {self.config.input_dim}]")
        shared = self.trunk(features)
        value_features = self.value_trunk(features) if self.config.separate_value_network else shared
        return self.policy_head(shared), self.value_head(value_features).squeeze(-1)

    def actor_parameters(self):
        return tuple(self.trunk.parameters()) + tuple(self.policy_head.parameters())

    def critic_parameters(self):
        trunk = self.value_trunk if self.config.separate_value_network else self.trunk
        return tuple(trunk.parameters()) + tuple(self.value_head.parameters())

    def evaluate_actions(
        self, features: torch.Tensor, masks: torch.Tensor, actions: torch.Tensor
    ) -> ActionEvaluation:
        logits, values = self(features)
        distribution = masked_distribution(logits, masks)
        if actions.shape != (features.shape[0],) or actions.dtype != torch.long or actions.device != features.device:
            raise ValueError("actions must be int64 [batch] on the features device")
        if ((actions < 0) | (actions >= self.config.action_dim)).any():
            raise ValueError("action ID is out of range")
        if not masks.gather(1, actions[:, None]).all():
            raise ValueError("cannot evaluate an illegal action")
        probabilities = distribution.probs
        types = torch.stack((probabilities[:, 0], probabilities[:, 1], probabilities[:, 2:].sum(-1)), -1)
        type_entropy = -(types * types.clamp_min(1e-12).log()).sum(-1)
        return ActionEvaluation(distribution.log_prob(actions), distribution.entropy(), values, type_entropy)
