from __future__ import annotations

import math
from typing import Any, Literal, Mapping, Optional, Sequence, Tuple, Union

import torch
import torch.nn as nn
from dynamic_network_architectures.building_blocks.patch_encode_decode import (
    PatchDecode,
)

from med_adapt.models.base.primus import ManekkoEncoder
from med_adapt.models.extended.primusm import UNETRDecoder
from med_adapt.registry import register_model
from med_adapt.utils.config import get_logger

logger = get_logger(__name__)
TUP3 = Tuple[int, int, int]
INT_TUP3 = Union[int, TUP3]

MANEKKO_PATCH_EMBED_PROJ_KEYS: tuple[str, ...] = (
    "patch_embed.stem.blocks.0.conv1.conv.weight",
    "patch_embed.stem.blocks.0.conv1.all_modules.0.weight",
    "patch_embed.stem.blocks.0.skip.0.conv.weight",
    "patch_embed.stem.blocks.0.skip.0.all_modules.0.weight",
)


def possibly_clean_lightning_sd(state_dict, prefix="model"):
    if "state_dict" in state_dict:
        possibly_clean_sd = state_dict["state_dict"]
    else:
        possibly_clean_sd = dict(state_dict)
    sd = {
        k.removeprefix(f"{prefix}."): v
        for (k, v) in possibly_clean_sd.items()
        if k.startswith(f"{prefix}.")
    }
    if not sd:
        return possibly_clean_sd
    else:
        return sd


def _checkpoint_input_channels(state_dict: Mapping[str, torch.Tensor], proj_key: str) -> int:
    if proj_key not in state_dict:
        raise KeyError(
            f"Could not determine checkpoint input channels because {proj_key} is missing from the checkpoint"
        )
    weight = state_dict[proj_key]
    if weight.ndim != 5:
        raise ValueError(
            f"Expected {proj_key} to have shape [out, in, kh, kw, kd], got {weight.shape}"
        )
    return int(weight.shape[1])


def _adapt_patch_embed_channels(
    state_dict: Mapping[str, torch.Tensor],
    n_modalities: int,
    proj_keys: Sequence[str] = MANEKKO_PATCH_EMBED_PROJ_KEYS,
) -> dict[str, torch.Tensor]:
    new_state_dict = dict(state_dict)
    found = [key for key in proj_keys if key in new_state_dict]
    if not found:
        print(
            "No known MANEKKO input projection key was found. Skipping checkpoint input-channel adaptation."
        )
        return new_state_dict
    ckpt_channels = {_checkpoint_input_channels(new_state_dict, key) for key in found}
    if len(ckpt_channels) != 1:
        details = {key: _checkpoint_input_channels(new_state_dict, key) for key in found}
        raise ValueError(f"MANEKKO patch-embedding weights disagree on input channels: {details}")
    ckpt_inch = ckpt_channels.pop()
    if ckpt_inch == n_modalities:
        print(f"Keeping original trained patch_embed: {ckpt_inch}")
        return new_state_dict
    print(f"in_ch: {ckpt_inch} -> {n_modalities}")
    for proj_key in found:
        weight = new_state_dict[proj_key]
        mean_w = weight.mean(dim=1, keepdim=True)
        new_state_dict[proj_key] = mean_w.repeat(1, n_modalities, 1, 1, 1) * (
            ckpt_inch / n_modalities
        )
    return new_state_dict


class ManekkoAdaptation(ManekkoEncoder):
    patch_embed_proj_keys = MANEKKO_PATCH_EMBED_PROJ_KEYS

    def __init__(
        self,
        *,
        n_modalities,
        task: Literal[
            "regression",
            "classification",
            "segmentation",
            "segmentation_patch_decode",
            "none",
        ],
        classes: int,
        pred_from: Optional[int] = None,
        num_q_tokens: Optional[int] = None,
        **kwargs,
    ):
        kwargs["med_in_channels"] = n_modalities

        if "input_shape" in kwargs:
            if "volume_size" in kwargs:
                kwargs.pop("volume_size")
            kwargs["volume_size"] = kwargs["input_shape"]
            kwargs.pop("input_shape")

        super().__init__(**kwargs)

        self.task = task
        self.classes = classes
        self.n_modalities = n_modalities
        if pred_from is not None or num_q_tokens is not None:
            print("pred_from / num_q_tokens are accepted but no longer used")
        self.pred_from = pred_from
        self.num_q_tokens = num_q_tokens
        blocks = self._get_eva_blocks()
        if "segmentation" in task:
            if "patch_decode" in task:
                self.head = PatchDecode(
                    patch_size=self.patch_size,
                    embed_dim=self.embed_dim,
                    out_channels=classes,
                )
            else:
                depth = len(blocks)
                if depth % UNETRDecoder.N_TAPS:
                    raise ValueError(
                        f"segmentation needs depth % {UNETRDecoder.N_TAPS} == 0, got {depth}"
                    )
                stage_len = depth // UNETRDecoder.N_TAPS
                self.tap_indices = [stage_len * k - 1 for k in range(1, UNETRDecoder.N_TAPS + 1)]
                self.head = UNETRDecoder(
                    patch_size=self.patch_size,
                    embed_dim=self.embed_dim,
                    out_chans=classes,
                    in_chans=n_modalities,
                )
        else:
            self.tap_indices = None
            self.head = (
                nn.Linear(self.embed_dim, classes)
                if task in ("classification", "regression")
                else None
            )
            if task == "regression":
                nn.init.constant_(self.head.bias, 5e1)

    def _get_eva_blocks(self):
        blocks = getattr(self.eva, "blocks", None)
        if blocks is None:
            raise AttributeError(
                "ManekkoAdaptation expects the wrapped Manekko encoder to expose transformer blocks as self.eva.blocks"
            )
        return blocks

    def _get_eva_norm(self):
        norm = getattr(self.eva, "norm", None)
        return norm if norm is not None else nn.Identity()

    @staticmethod
    def _extract_token_tensor(output):
        if isinstance(output, torch.Tensor):
            if output.ndim != 3:
                raise ValueError(f"Expected EVA block output [B, N, C], got {tuple(output.shape)}")
            return output
        if isinstance(output, (tuple, list)):
            for item in output:
                if isinstance(item, torch.Tensor) and item.ndim == 3:
                    return item
        raise TypeError(
            f"Could not extract [B, N, C] token tensor from EVA block output of type {type(output)!r}"
        )

    def _split_tokens(self, tokens, grid):
        n_patches = math.prod(grid)
        if tokens.shape[1] < n_patches:
            raise ValueError(
                f"EVA returned {tokens.shape[1]} tokens, but grid {grid} requires {n_patches} patch tokens"
            )
        n_prefix = tokens.shape[1] - n_patches
        prefix = tokens[:, :n_prefix]
        patches = tokens[:, n_prefix:]
        return prefix, patches

    def _tokens_to_spatial(self, tokens, grid):
        _, patch_tokens = self._split_tokens(tokens, grid)
        patch_tokens = self._get_eva_norm()(patch_tokens)
        return patch_tokens.unflatten(1, grid).permute(0, -1, 1, 2, 3)

    def _tokens_to_cls(self, tokens, grid):
        prefix_tokens, _ = self._split_tokens(tokens, grid)
        if prefix_tokens.shape[1] == 0:
            raise RuntimeError(
                "ManekkoAdaptation expected a CLS token but found no prefix tokens in the EVA output"
            )
        cls_token = self._get_eva_norm()(prefix_tokens[:, :1, :])[:, 0]
        return cls_token

    def _capture_eva_outputs(self, x):
        blocks = self._get_eva_blocks()
        wanted = set(self.tap_indices) if self.task == "segmentation" else {len(blocks) - 1}
        captured = {}
        handles = []
        for i, block in enumerate(blocks):
            if i not in wanted:
                continue

            def hook_fn(_module, _inputs, output, idx=i):
                captured[idx] = self._extract_token_tensor(output)

            handles.append(block.register_forward_hook(hook_fn))
        try:
            encoder_output = super().forward(x, return_dict=True)
        finally:
            for handle in handles:
                handle.remove()
        if "patch_latent" not in encoder_output:
            raise RuntimeError("ManekkoAdaptation(return_dict=True) must return 'patch_latent'")
        grid = tuple(int(v) for v in encoder_output["patch_latent"].shape[-3:])
        missing = wanted.difference(captured)
        if missing:
            raise RuntimeError(f"Failed to capture EVA block outputs for indices {sorted(missing)}")
        return captured, grid

    def forward_features(self, x):
        """Return ``{"latent": [B, C], "patch_latent": [B, C, h, w, d]}``.

        ``latent`` is the CLS token, as used by the classification head.
        """
        return super().forward(x, return_dict=True)

    def forward(self, x, **kwargs):
        del kwargs
        captured, grid = self._capture_eva_outputs(x)
        last_idx = len(self._get_eva_blocks()) - 1
        if "segmentation" in self.task:
            if "patch_decode" in self.task:
                return self.head(self._tokens_to_spatial(captured[last_idx], grid))
            else:
                skips = [self._tokens_to_spatial(captured[i], grid) for i in self.tap_indices]
                return self.head(skips, x)
        cls_token = self._tokens_to_cls(captured[last_idx], grid)
        return self.head(cls_token) if self.head is not None else cls_token

    def load_state_dict(
        self, state_dict: Mapping[str, Any], strict: bool = True, assign: bool = False
    ):
        state_dict = possibly_clean_lightning_sd(state_dict)
        new_state_dict = self.adapt_checkpoint_input_channels(state_dict)
        return super().load_state_dict(new_state_dict, strict=strict, assign=assign)

    def adapt_checkpoint_input_channels(self, state_dict: Mapping[str, torch.Tensor]):
        return _adapt_patch_embed_channels(
            state_dict=state_dict,
            n_modalities=self.n_modalities,
            proj_keys=self.patch_embed_proj_keys,
        )

    def additional_trainable(self):
        return ["head"]

    def do_not_load(self):
        return None


@register_model("pv_a_3d_small")
@register_model("manekko_adaptation_small")
def manekko_adaptation_small(n_modalities: int = 1, **kwargs):
    if "init_values" not in kwargs:
        kwargs["init_values"] = 0.1
    return ManekkoAdaptation(
        n_modalities=n_modalities,
        embed_dim=384,
        depth=12,
        num_heads=6,
        mlp_ratio=4,
        **kwargs,
    )


ManekkoAdaption = ManekkoAdaptation
primus_a_3d_small = manekko_adaptation_small
