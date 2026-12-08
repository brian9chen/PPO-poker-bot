# Generated with OpenAI Codex; see ATTRIBUTION.md.
from dataclasses import asdict
import hashlib
from importlib.metadata import version
from io import BytesIO
import os
from pathlib import Path
import pickle
import tempfile

import torch

from poker_bot.env import ACTION_SCHEMA_VERSION, OBSERVATION_SCHEMA_VERSION

from .encoding import ENCODER_SCHEMA_VERSION, EncoderConfig, ObservationEncoder
from .network import ActorCritic, ModelConfig
from .policy import PolicyAgent

CHECKPOINT_FORMAT_VERSION = 1
_SCHEMAS = {
    "observation": OBSERVATION_SCHEMA_VERSION,
    "action": ACTION_SCHEMA_VERSION,
    "encoder": ENCODER_SCHEMA_VERSION,
}


def _validate_weights(weights: dict) -> None:
    if not isinstance(weights, dict) or not weights:
        raise ValueError("checkpoint state_dict must be a nonempty tensor dictionary")
    for name, tensor in weights.items():
        if not isinstance(name, str) or not isinstance(tensor, torch.Tensor) or tensor.dtype != torch.float32:
            raise ValueError("checkpoint weights must be named float32 tensors")
        if not torch.isfinite(tensor).all():
            raise ValueError(f"checkpoint contains nonfinite weights: {name}")


def _policy_payload(agent: PolicyAgent) -> dict:
    if agent.model.config.input_dim != agent.encoder.input_dim:
        raise ValueError("model input_dim does not match encoder")
    weights = {name: tensor.detach().cpu().clone() for name, tensor in agent.model.state_dict().items()}
    _validate_weights(weights)
    return {
        "format_version": CHECKPOINT_FORMAT_VERSION, "schemas": {**_SCHEMAS, "encoder": agent.encoder.schema_version},
        "model_config": asdict(agent.model.config), "encoder": agent.encoder.metadata,
        "state_dict": weights, "initialization_seed": agent.model_seed,
        "library_versions": {name: version(name) for name in ("torch", "numpy", "pokerkit")},
    }


def _atomic_save(payload: dict, path: str | Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(dir=path.parent, prefix=f".{path.name}.", delete=False) as handle:
            temporary = Path(handle.name)
            torch.save(payload, handle)
        os.replace(temporary, path)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


def save_policy(agent: PolicyAgent, path: str | Path) -> None:
    _atomic_save(_policy_payload(agent), path)


def load_policy(
    path: str | Path, *, device: str = "cpu", seed: int = 0, deterministic: bool = False
) -> PolicyAgent:
    path = Path(path)
    try:
        contents = path.read_bytes()
        payload = torch.load(BytesIO(contents), map_location="cpu", weights_only=True)
    except (OSError, RuntimeError, EOFError, pickle.UnpicklingError, ValueError) as error:
        raise ValueError(f"cannot read policy checkpoint {path}: {error}") from error
    agent = _policy_from_payload(payload, device=device, seed=seed, deterministic=deterministic)
    agent.checkpoint = {
        "path": str(path), "sha256": hashlib.sha256(contents).hexdigest(),
        "format_version": CHECKPOINT_FORMAT_VERSION,
    }
    return agent


def _policy_from_payload(
    payload: dict, *, device: str = "cpu", seed: int = 0, deterministic: bool = False,
) -> PolicyAgent:
    required = {"format_version", "schemas", "model_config", "encoder", "state_dict", "library_versions"}
    if not isinstance(payload, dict) or not required.issubset(payload):
        raise ValueError("malformed policy checkpoint: missing required metadata or state_dict")
    if type(payload["format_version"]) is not int or payload["format_version"] != CHECKPOINT_FORMAT_VERSION:
        raise ValueError(f"unsupported checkpoint format: expected {CHECKPOINT_FORMAT_VERSION}")
    if payload["schemas"] not in tuple({**_SCHEMAS, "encoder": n} for n in (1, 2, 3)):
        raise ValueError(f"incompatible checkpoint schemas: expected {_SCHEMAS}, got {payload['schemas']}")
    try:
        encoder = ObservationEncoder(EncoderConfig(**payload["encoder"]["config"]))
        config = ModelConfig(**payload["model_config"])
    except (KeyError, TypeError, ValueError) as error:
        raise ValueError(f"malformed checkpoint configuration: {error}") from error
    if encoder.schema_version != payload["schemas"]["encoder"] or encoder.metadata != payload["encoder"]:
        raise ValueError("incompatible encoder feature layout or metadata")
    if config.input_dim != encoder.input_dim:
        raise ValueError("checkpoint model input_dim does not match encoder")
    _validate_weights(payload["state_dict"])
    model = ActorCritic.seeded(config=config)
    try:
        model.load_state_dict(payload["state_dict"], strict=True)
    except RuntimeError as error:
        raise ValueError(f"checkpoint weights do not match model configuration: {error}") from error
    return PolicyAgent(
        model, encoder, seed=seed, deterministic=deterministic, device=device,
        model_seed=payload.get("initialization_seed"),
    )
