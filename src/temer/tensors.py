import torch

from temer.specs import EnvironmentBatch


def observation_tensors(observation: EnvironmentBatch, device: torch.device) -> dict[str, torch.Tensor]:
    """Convert an environment observation batch to typed tensors on a device."""
    return {
        "local_vector": torch.as_tensor(observation.local.vector, dtype=torch.float32, device=device),
        "local_entities": torch.as_tensor(observation.local.entities, dtype=torch.float32, device=device),
        "local_entity_types": torch.as_tensor(observation.local.entity_types, dtype=torch.long, device=device),
        "local_entity_mask": torch.as_tensor(observation.local.entity_mask, dtype=torch.bool, device=device),
        "global_vector": torch.as_tensor(observation.global_state.vector, dtype=torch.float32, device=device),
        "global_entities": torch.as_tensor(observation.global_state.entities, dtype=torch.float32, device=device),
        "global_entity_types": torch.as_tensor(observation.global_state.entity_types, dtype=torch.long, device=device),
        "global_entity_mask": torch.as_tensor(observation.global_state.entity_mask, dtype=torch.bool, device=device),
        "available_actions": torch.as_tensor(observation.available_actions, dtype=torch.bool, device=device),
    }
