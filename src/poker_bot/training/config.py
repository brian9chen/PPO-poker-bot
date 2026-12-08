# Generated with OpenAI Codex; see ATTRIBUTION.md.
from dataclasses import asdict, dataclass
import json
import math
from pathlib import Path


@dataclass(frozen=True, slots=True)
class PPOConfig:
    seed: int = 0
    device: str = "cpu"
    threads: int = 1
    updates: int = 100
    num_envs: int = 8
    rollout_steps: int = 2048
    epochs: int = 4
    minibatch_size: int = 256
    gamma: float = 1.0
    gae_lambda: float = 0.95
    learning_rate: float = 3e-4
    adam_epsilon: float = 1e-5
    clip_range: float = 0.2
    value_coefficient: float = 0.5
    entropy_coefficient: float = 0.01
    max_grad_norm: float = 0.5
    opponent: str = "heuristic"
    stack_bb: int = 100
    num_workers: int = 1
    pool_interval: int = 25
    pool_size: int = 8
    target_kl: float | None = None
    validation_interval: int = 50
    validation_hands: int = 2000
    checkpoint_interval: int = 50
    draw_features: bool = False
    strength_features: bool = False
    separate_value_network: bool = False
    reward_scale: float = 1.0
    opponent_mix: str = "legacy"
    validation_seed: int = 10_000_000
    entropy_by_type: bool = False

    def __post_init__(self):
        if type(self.draw_features) is not bool:
            raise ValueError("draw_features must be boolean")
        for name in ("strength_features", "separate_value_network", "entropy_by_type"):
            if type(getattr(self, name)) is not bool:
                raise ValueError(f"{name} must be boolean")
        if self.opponent_mix not in ("legacy", "recovery"):
            raise ValueError("opponent_mix must be legacy or recovery")
        if type(self.validation_seed) is not int or self.validation_seed < 0:
            raise ValueError("validation_seed must be a nonnegative integer")
        if type(self.seed) is not int or not 0 <= self.seed < 2**63:
            raise ValueError("seed must be an integer in [0, 2**63)")
        for name in ("threads", "updates", "num_envs", "rollout_steps", "epochs", "minibatch_size", "stack_bb",
                     "num_workers", "pool_interval", "pool_size", "validation_interval", "validation_hands",
                     "checkpoint_interval"):
            if type(getattr(self, name)) is not int or getattr(self, name) <= 0:
                raise ValueError(f"{name} must be a positive integer")
        for name in ("gamma", "gae_lambda", "learning_rate", "adam_epsilon", "clip_range",
                     "value_coefficient", "entropy_coefficient", "max_grad_norm", "reward_scale"):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, (float, int)) or not math.isfinite(value):
                raise ValueError(f"{name} must be finite")
            if value < 0 or (name not in ("gae_lambda", "value_coefficient", "entropy_coefficient") and value == 0):
                raise ValueError(f"{name} is outside its valid range")
        if self.gamma > 1 or self.gae_lambda > 1 or self.clip_range >= 1:
            raise ValueError("gamma/lambda must be <= 1 and clip_range < 1")
        if self.opponent not in ("heuristic", "random", "self_play"):
            raise ValueError("opponent must be heuristic, random, or self_play")
        if self.num_envs % self.num_workers or self.rollout_steps < self.num_workers:
            raise ValueError("num_envs must divide evenly across workers; rollout_steps must cover all workers")
        if self.pool_size < 2 or self.validation_hands % 2:
            raise ValueError("pool_size must be >= 2 and validation_hands must be even")
        if self.target_kl is not None and (isinstance(self.target_kl, bool)
                or not isinstance(self.target_kl, (int, float))
                or not math.isfinite(self.target_kl) or self.target_kl <= 0):
            raise ValueError("target_kl must be positive and finite")
        if not isinstance(self.device, str) or not self.device:
            raise ValueError("device must be a nonempty Torch device string")

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_json(cls, path: str | Path):
        payload = json.loads(Path(path).read_text())
        if not isinstance(payload, dict):
            raise ValueError("training configuration must be a JSON object")
        try:
            return cls(**payload)
        except TypeError as error:
            raise ValueError(f"invalid training configuration: {error}") from error
