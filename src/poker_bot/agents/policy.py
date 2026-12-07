# Generated with OpenAI Codex; see ATTRIBUTION.md.
from collections.abc import Sequence
from dataclasses import asdict, dataclass

import numpy as np
import torch

from poker_bot.env import Observation

from .encoding import ENCODER_SCHEMA_VERSION, EncodedBatch, EncoderConfig, ObservationEncoder
from .network import ActorCritic, ModelConfig, masked_distribution


@dataclass(frozen=True, slots=True)
class PolicyBatch:
    probabilities: np.ndarray
    actions: np.ndarray
    log_probabilities: np.ndarray
    entropy: np.ndarray
    values: np.ndarray


class PolicyAgent:
    def __init__(
        self, model: ActorCritic, encoder: ObservationEncoder | None = None, *,
        seed: int = 0, deterministic: bool = False, device: str = "cpu",
        model_seed: int | None = None,
    ) -> None:
        self.encoder = encoder or ObservationEncoder()
        if model.config.input_dim != self.encoder.input_dim:
            raise ValueError("model input_dim does not match encoder")
        self.device = torch.device(device)
        self.model = model.to(self.device).eval()
        self.seed, self.model_seed = seed, model_seed
        self.deterministic = deterministic
        self._rng = torch.Generator(device="cpu").manual_seed(seed)
        self.checkpoint: dict | None = None

    @classmethod
    def untrained(
        cls, *, seed: int = 0, model_seed: int = 0, deterministic: bool = False,
        device: str = "cpu", encoder_config: EncoderConfig | None = None,
        model_config: ModelConfig | None = None,
    ) -> "PolicyAgent":
        encoder = ObservationEncoder(encoder_config)
        config = model_config or ModelConfig(input_dim=encoder.input_dim)
        model = ActorCritic.seeded(model_seed, config)
        return cls(model, encoder, seed=seed, deterministic=deterministic, device=device, model_seed=model_seed)

    @property
    def metadata(self) -> dict:
        return {
            "type": "neural", "seed": self.seed, "initialization_seed": self.model_seed,
            "deterministic": self.deterministic, "device": str(self.device),
            "model_config": asdict(self.model.config), "encoder_schema_version": self.encoder.schema_version,
            "encoder_config": asdict(self.encoder.config),
            "checkpoint": self.checkpoint,
        }

    def infer_batch(self, observations: Sequence[Observation]) -> PolicyBatch:
        return self.infer_encoded(self.encoder.encode_batch(observations))

    def infer_encoded(self, encoded: EncodedBatch) -> PolicyBatch:
        if (
            encoded.features.ndim != 2 or encoded.features.shape[0] == 0
            or encoded.features.shape[1] != self.encoder.input_dim
            or encoded.features.dtype != np.float32
            or not np.isfinite(encoded.features).all()
        ):
            raise ValueError("features must be finite float32 [nonempty batch, input_dim]")
        if encoded.masks.shape != (len(encoded.features), 9) or encoded.masks.dtype != np.bool_:
            raise ValueError("masks must be boolean [batch, 9]")
        features = torch.from_numpy(encoded.features).to(self.device)
        masks = torch.from_numpy(encoded.masks).to(self.device)
        with torch.inference_mode():
            logits, values = self.model(features)
            distribution = masked_distribution(logits, masks)
            probabilities = distribution.probs
            if self.deterministic:
                actions = probabilities.argmax(dim=-1).cpu()
            else:
                actions = torch.multinomial(probabilities.cpu(), 1, generator=self._rng).squeeze(-1)
            log_probabilities = distribution.log_prob(actions.to(self.device))
            entropy = distribution.entropy()
            arrays = [tensor.cpu().numpy().copy() for tensor in (
                probabilities, actions, log_probabilities, entropy, values
            )]
        return PolicyBatch(*arrays)

    def act(self, observation: Observation) -> int:
        return int(self.infer_batch([observation]).actions[0])
