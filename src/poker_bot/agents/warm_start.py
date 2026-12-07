# Generated with OpenAI Codex; see ATTRIBUTION.md.
"""Expand a frozen policy without changing its initial decisions."""
from dataclasses import replace

import torch

from .checkpoints import load_policy
from .encoding import ObservationEncoder
from .network import ActorCritic
from .policy import PolicyAgent


def warm_start_policy(path, *, draw_features=False, seed=0, device='cpu'):
    source = load_policy(path, seed=seed)
    encoder = ObservationEncoder(replace(source.encoder.config, draw_features=draw_features))
    previous = source.encoder.feature_names
    if encoder.feature_names[:len(previous)] != previous:
        raise ValueError('warm start may append features but cannot remove or reorder existing features')
    model = ActorCritic.seeded(seed, replace(source.model.config, input_dim=encoder.input_dim))
    weights = {name: value.detach().clone() for name, value in source.model.state_dict().items()}
    first = torch.zeros_like(model.trunk[0].weight)
    first[:, :len(previous)] = weights['trunk.0.weight']
    weights['trunk.0.weight'] = first
    model.load_state_dict(weights, strict=True)
    agent = PolicyAgent(model, encoder, seed=seed, device=device, model_seed=source.model_seed)
    provenance = {'source_checkpoint': source.checkpoint, 'source_input_dim': len(previous),
                  'target_input_dim': encoder.input_dim, 'added_features': list(encoder.feature_names[len(previous):]),
                  'new_input_weights': 'zero', 'optimizer': 'fresh Adam',
                  'source_encoder_schema': source.encoder.schema_version, 'target_encoder_schema': encoder.schema_version}
    return agent, provenance
