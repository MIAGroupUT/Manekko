from torch.nn import Module


def mark_trainable(
    model: Module,
    trainable_keys: tuple[str, ...] = (
        "lora_A",
        "lora_B",
        "attn_pool",
        "head",
    ),
    additional_keys: list[str] | None = None,
) -> tuple[list[str], list[str]]:
    all_trainable_keys = set(trainable_keys) | (set(additional_keys) if additional_keys else set())
    trainable_names, frozen_names = [], []
    for name, param in model.named_parameters():
        if any(key in name for key in all_trainable_keys):
            param.requires_grad = True
            trainable_names.append(name)
        else:
            param.requires_grad = False
            frozen_names.append(name)
    return trainable_names, frozen_names
