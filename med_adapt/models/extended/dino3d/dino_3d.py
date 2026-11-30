from __future__ import annotations

import math
from functools import partial
from typing import Any, Literal, Mapping, Optional, Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F

from med_adapt.models.extended.dino3d.dinov2.layers import (
    MemEffAttention,
)
from med_adapt.models.extended.dino3d.dinov2.layers import (
    NestedTensorBlock as Block,
)
from med_adapt.models.extended.dino3d.dinov2.models.vision_transformer import (
    DinoVisionTransformer3d,
)
from med_adapt.models.extended.primusm import UNETRDecoder
from med_adapt.registry import register_model
from med_adapt.utils.config import get_logger

logger = get_logger(__name__)
THREEDINO_PATCH_EMBED_PROJ_KEYS: tuple[str, ...] = ("patch_embed.proj.weight",)


def possibly_clean_3dino_sd(state_dict: Mapping[str, Any]) -> dict[str, torch.Tensor]:
    obj: Mapping[str, Any] = state_dict
    if "teacher" in obj and isinstance(obj["teacher"], Mapping):
        obj = obj["teacher"]
    elif "state_dict" in obj and isinstance(obj["state_dict"], Mapping):
        obj = obj["state_dict"]
    elif "network_weights" in obj and isinstance(obj["network_weights"], Mapping):
        obj = obj["network_weights"]
    elif "model" in obj and isinstance(obj["model"], Mapping):
        obj = obj["model"]
    cleaned: dict[str, torch.Tensor] = {}
    for key, value in obj.items():
        if not isinstance(value, torch.Tensor):
            continue
        changed = True
        while changed:
            changed = False
            for prefix in ("module.", "model.", "teacher.", "student.", "backbone."):
                if key.startswith(prefix):
                    key = key[len(prefix) :]
                    changed = True
        if key.startswith("dino_head."):
            continue
        if key.startswith("ibot_head."):
            continue
        cleaned[key] = value
    return cleaned


def _checkpoint_input_channels_3dino(state_dict: Mapping[str, torch.Tensor], proj_key: str) -> int:
    if proj_key not in state_dict:
        raise KeyError(
            f"Could not determine 3DINO checkpoint input channels because {proj_key!r} is missing"
        )
    weight = state_dict[proj_key]
    if weight.ndim != 5:
        raise ValueError(
            f"Expected {proj_key} to have shape [out, in, kh, kw, kd], got {tuple(weight.shape)}"
        )
    return int(weight.shape[1])


def _adapt_3dino_patch_embed_channels(
    state_dict: Mapping[str, torch.Tensor],
    n_modalities: int,
    proj_keys: Sequence[str] = THREEDINO_PATCH_EMBED_PROJ_KEYS,
) -> dict[str, torch.Tensor]:
    new_state_dict = dict(state_dict)
    found = [key for key in proj_keys if key in new_state_dict]
    if not found:
        logger.warning(
            "No known 3DINO patch-embedding projection weight was found. Skipping input-channel adaptation."
        )
        return new_state_dict
    channel_counts = {_checkpoint_input_channels_3dino(new_state_dict, key) for key in found}
    if len(channel_counts) != 1:
        details = {key: _checkpoint_input_channels_3dino(new_state_dict, key) for key in found}
        raise ValueError(f"3DINO patch-embedding weights disagree on input channels: {details}")
    checkpoint_channels = channel_counts.pop()
    if checkpoint_channels == n_modalities:
        logger.info(
            f"Keeping original trained 3DINO patch embedding: {checkpoint_channels} input channel(s)"
        )
        return new_state_dict
    logger.info(f"Adapting 3DINO input channels: {checkpoint_channels} -> {n_modalities}")
    for key in found:
        weight = new_state_dict[key]
        mean_weight = weight.mean(dim=1, keepdim=True)
        new_state_dict[key] = mean_weight.repeat(1, n_modalities, 1, 1, 1) * (
            checkpoint_channels / n_modalities
        )
    return new_state_dict


def _infer_3dino_cubic_grid(n_tokens: int) -> tuple[int, int, int]:
    side = round(n_tokens ** (1.0 / 3.0))
    if side**3 != n_tokens:
        raise ValueError(
            f"Cannot infer a cubic 3DINO positional-embedding grid from {n_tokens} patch tokens"
        )
    return side, side, side


def _adapt_3dino_pos_embed(
    state_dict: Mapping[str, torch.Tensor],
    target_pos_embed: torch.Tensor,
    target_grid: tuple[int, int, int],
    pos_embed_key: str = "pos_embed",
) -> dict[str, torch.Tensor]:
    new_state_dict = dict(state_dict)
    if pos_embed_key not in new_state_dict:
        logger.warning(f"{pos_embed_key!r} was not found in the 3DINO checkpoint")
        return new_state_dict
    source = new_state_dict[pos_embed_key]
    if source.ndim != 3:
        raise ValueError(
            f"Expected {pos_embed_key} with shape [1, 1 + N, C], got {tuple(source.shape)}"
        )
    if target_pos_embed.ndim != 3:
        raise ValueError(
            f"Expected target positional embedding with shape [1, 1 + N, C], got {tuple(target_pos_embed.shape)}"
        )
    if source.shape[0] != 1 or target_pos_embed.shape[0] != 1:
        raise ValueError("3DINO positional embedding interpolation expects batch dimension 1")
    if source.shape[-1] != target_pos_embed.shape[-1]:
        raise ValueError(
            f"Cannot resize 3DINO positional embedding because embedding dimensions differ: checkpoint={source.shape[-1]}, model={target_pos_embed.shape[-1]}"
        )
    source_cls = source[:, :1]
    source_patch = source[:, 1:]
    source_grid = _infer_3dino_cubic_grid(source_patch.shape[1])
    expected_target_tokens = math.prod(target_grid)
    if target_pos_embed.shape[1] != expected_target_tokens + 1:
        raise ValueError(
            f"Target grid {target_grid} contains {expected_target_tokens} patches, but target pos_embed contains {target_pos_embed.shape[1] - 1}"
        )
    if source_grid == target_grid and source.shape == target_pos_embed.shape:
        logger.info(f"Keeping original 3DINO positional embedding: grid={source_grid}")
        return new_state_dict
    logger.info(f"Resizing 3DINO positional embedding: {source_grid} -> {target_grid}")
    dtype = source_patch.dtype
    source_patch = (
        source_patch.float().reshape(1, *source_grid, source_patch.shape[-1]).permute(0, 4, 1, 2, 3)
    )
    source_patch = F.interpolate(
        source_patch, size=target_grid, mode="trilinear", align_corners=False
    )
    source_patch = (
        source_patch.permute(0, 2, 3, 4, 1)
        .reshape(1, expected_target_tokens, target_pos_embed.shape[-1])
        .to(dtype)
    )
    new_state_dict[pos_embed_key] = torch.cat((source_cls, source_patch), dim=1)
    return new_state_dict


class ThreeDINOViTAdaption(DinoVisionTransformer3d):
    patch_embed_proj_keys = THREEDINO_PATCH_EMBED_PROJ_KEYS
    PRETRAINED_EMBED_DIM = 1024
    PRETRAINED_DEPTH = 24
    PRETRAINED_NUM_HEADS = 16
    PRETRAINED_PATCH_SIZE = 16, 16, 16
    PRETRAINED_BLOCK_CHUNKS = 4

    def __init__(
        self,
        *,
        n_modalities: int,
        task: Literal["regression", "classification", "segmentation", "none"],
        classes: int,
        pred_from: Optional[int] = None,
        num_q_tokens: Optional[int] = None,
        **kwargs,
    ):
        if pred_from is not None or num_q_tokens is not None:
            logger.warning(
                "pred_from / num_q_tokens are accepted for API compatibility but are not used by ThreeDINOViTAdaption"
            )
        self.task = task
        self.classes = classes
        self.n_modalities = n_modalities
        self.pred_from = pred_from
        self.num_q_tokens = num_q_tokens
        patch_embed_size = tuple(kwargs.pop("patch_embed_size", self.PRETRAINED_PATCH_SIZE))
        input_shape = tuple(kwargs.pop("input_shape", (112, 112, 112)))
        if len(patch_embed_size) != 3:
            raise ValueError(f"patch_embed_size must contain three values, got {patch_embed_size}")
        if len(input_shape) != 3:
            raise ValueError(f"input_shape must contain three values, got {input_shape}")
        if patch_embed_size != self.PRETRAINED_PATCH_SIZE:
            raise ValueError(
                f"3DINO-ViT was pretrained with patch size {self.PRETRAINED_PATCH_SIZE}; got {patch_embed_size}"
            )
        if any(s % p != 0 for (s, p) in zip(input_shape, patch_embed_size)):
            raise ValueError(
                f"input_shape={input_shape} must be divisible by patch_embed_size={patch_embed_size}"
            )
        kwargs.pop("input_channels", None)
        kwargs.pop("output_channels", None)
        kwargs.pop("num_classes", None)
        expected_architecture = {
            "embed_dim": self.PRETRAINED_EMBED_DIM,
            "depth": self.PRETRAINED_DEPTH,
            "num_heads": self.PRETRAINED_NUM_HEADS,
            "mlp_ratio": 4.0,
            "block_chunks": self.PRETRAINED_BLOCK_CHUNKS,
            "init_values": 1e-05,
            "ffn_layer": "mlp",
            "qkv_bias": True,
            "proj_bias": True,
            "ffn_bias": True,
        }
        for name, expected in expected_architecture.items():
            if name not in kwargs:
                continue
            got = kwargs.pop(name)
            if got != expected:
                raise ValueError(f"3DINO-ViT checkpoint requires {name}={expected!r}, got {got!r}")
        kwargs.pop("drop_path_rate", None)
        kwargs.pop("drop_path_uniform", None)
        super().__init__(
            img_size=input_shape,
            patch_size=16,
            in_chans=n_modalities,
            embed_dim=self.PRETRAINED_EMBED_DIM,
            depth=self.PRETRAINED_DEPTH,
            num_heads=self.PRETRAINED_NUM_HEADS,
            mlp_ratio=4.0,
            qkv_bias=True,
            ffn_bias=True,
            proj_bias=True,
            drop_path_rate=0.0,
            drop_path_uniform=True,
            init_values=1e-05,
            block_fn=partial(Block, attn_class=MemEffAttention),
            ffn_layer="mlp",
            block_chunks=self.PRETRAINED_BLOCK_CHUNKS,
            **kwargs,
        )
        self.input_shape = input_shape
        self.patch_size = patch_embed_size
        self.pos_embed_grid = tuple(s // p for (s, p) in zip(self.input_shape, self.patch_size))
        if task == "segmentation":
            stage_len = self.PRETRAINED_DEPTH // UNETRDecoder.N_TAPS
            self.tap_indices = [stage_len * k - 1 for k in range(1, UNETRDecoder.N_TAPS + 1)]
            if self.tap_indices != [5, 11, 17, 23]:
                raise RuntimeError(f"Unexpected 3DINO UNETR tap positions: {self.tap_indices}")
            self.head = UNETRDecoder(
                patch_size=self.patch_size,
                embed_dim=self.embed_dim,
                out_chans=classes,
                in_chans=n_modalities,
            )
        elif task in ("classification", "regression"):
            self.tap_indices = None
            self.head = nn.Linear(self.embed_dim, classes)
            if task == "regression":
                nn.init.constant_(self.head.bias, 5e1)
        elif task == "none":
            self.tap_indices = None
            self.head = None
        else:
            raise ValueError(f"Unknown task {task!r}")

    def _position_embedding_for_grid(self, grid: tuple[int, int, int]):
        if grid == self.pos_embed_grid:
            return self.pos_embed
        cls_pos = self.pos_embed[:, :1]
        patch_pos = self.pos_embed[:, 1:]
        expected = math.prod(self.pos_embed_grid)
        if patch_pos.shape[1] != expected:
            raise ValueError(
                f"Stored 3DINO positional embedding does not match pos_embed_grid={self.pos_embed_grid}: {patch_pos.shape[1]} != {expected}"
            )
        dtype = patch_pos.dtype
        patch_pos = (
            patch_pos.float()
            .reshape(1, *self.pos_embed_grid, self.embed_dim)
            .permute(0, 4, 1, 2, 3)
        )
        patch_pos = F.interpolate(patch_pos, size=grid, mode="trilinear", align_corners=False)
        patch_pos = (
            patch_pos.permute(0, 2, 3, 4, 1).reshape(1, math.prod(grid), self.embed_dim).to(dtype)
        )
        return torch.cat((cls_pos, patch_pos), dim=1)

    def _tokens_to_spatial(self, tokens: torch.Tensor, grid: tuple[int, int, int]):
        tokens = self.norm(tokens)
        tokens = tokens[:, 1:]
        expected = math.prod(grid)
        if tokens.shape[1] != expected:
            raise ValueError(
                f"Expected {expected} patch tokens for grid={grid}, got {tokens.shape[1]}"
            )
        return tokens.unflatten(1, grid).permute(0, 4, 1, 2, 3).contiguous()

    def _run_encoder(self, x: torch.Tensor):
        if x.ndim != 5:
            raise ValueError(
                f"ThreeDINOViTAdaption expects input [B, C, H, W, D], got {tuple(x.shape)}"
            )
        if x.shape[1] != self.n_modalities:
            raise ValueError(f"Expected {self.n_modalities} input modalities, got {x.shape[1]}")
        spatial_shape = tuple(x.shape[2:])
        if any(s % p != 0 for (s, p) in zip(spatial_shape, self.patch_size)):
            raise ValueError(
                f"Input spatial shape {spatial_shape} must be divisible by patch size {self.patch_size}"
            )
        grid = tuple(s // p for (s, p) in zip(spatial_shape, self.patch_size))
        wanted = set(self.tap_indices) if self.task == "segmentation" else set()
        tokens = self.patch_embed(x)

        cls_token = self.cls_token.expand(tokens.shape[0], -1, -1)
        tokens = torch.cat((cls_token, tokens), dim=1)
        tokens = tokens + self._position_embedding_for_grid(grid)
        captured: dict[int, torch.Tensor] = {}
        if self.chunked_blocks:
            block_index = 0
            for block_chunk in self.blocks:
                for block in block_chunk[block_index:]:
                    tokens = block(tokens)
                    if block_index in wanted:
                        captured[block_index] = tokens
                    block_index += 1
        else:
            for block_index, block in enumerate(self.blocks):
                tokens = block(tokens)
                if block_index in wanted:
                    captured[block_index] = tokens
        encoded = self.norm(tokens)

        if self.task == "segmentation":
            missing = [idx for idx in self.tap_indices if idx not in captured]
            if missing:
                raise RuntimeError(f"Failed to capture 3DINO transformer blocks {missing}")
        return encoded, captured, grid

    def forward_features(self, x: torch.Tensor):
        """Return ``{"latent": [B, C], "patch_latent": [B, C, h, w, d]}``.

        ``latent`` is the CLS token, as used by the classification head.
        """
        encoded, _, grid = self._run_encoder(x)
        patch_latent = encoded[:, 1:].unflatten(1, grid).permute(0, 4, 1, 2, 3)
        return {"latent": encoded[:, 0], "patch_latent": patch_latent.contiguous()}

    def forward(self, x: torch.Tensor, **kwargs):
        del kwargs
        encoded, captured, grid = self._run_encoder(x)
        if self.task == "segmentation":
            skips = [self._tokens_to_spatial(captured[idx], grid) for idx in self.tap_indices]
            return self.head(skips, x)
        representation = encoded[:, 0]
        if self.head is None:
            return representation
        return self.head(representation)

    def do_not_load(self):
        return "dino_head", "ibot_head"

    def _drop_ignored_checkpoint_keys(self, state_dict: Mapping[str, Any]):
        ignored = self.do_not_load()
        return {
            key: value
            for (key, value) in state_dict.items()
            if not any(key == prefix or key.startswith(f"{prefix}.") for prefix in ignored)
        }

    def adapt_checkpoint_pos_embed(self, state_dict: Mapping[str, torch.Tensor]):
        return _adapt_3dino_pos_embed(
            state_dict=state_dict,
            target_pos_embed=self.pos_embed,
            target_grid=self.pos_embed_grid,
            pos_embed_key="pos_embed",
        )

    def adapt_checkpoint_input_channels(self, state_dict: Mapping[str, torch.Tensor]):
        return _adapt_3dino_patch_embed_channels(
            state_dict=state_dict,
            n_modalities=self.n_modalities,
            proj_keys=self.patch_embed_proj_keys,
        )

    def load_state_dict(
        self, state_dict: Mapping[str, Any], strict: bool = True, assign: bool = False
    ):
        state_dict = possibly_clean_3dino_sd(state_dict)
        state_dict = self._drop_ignored_checkpoint_keys(state_dict)
        state_dict = self.adapt_checkpoint_input_channels(state_dict)
        state_dict = self.adapt_checkpoint_pos_embed(state_dict)
        incompatible = super().load_state_dict(state_dict, strict=False, assign=assign)
        if strict:
            missing = [
                key
                for key in incompatible.missing_keys
                if not (key.startswith("head.") or key == "mask_token")
            ]
            unexpected = list(incompatible.unexpected_keys)
            if missing or unexpected:
                messages = []
                if missing:
                    messages.append("Missing key(s): " + ", ".join(repr(k) for k in missing))
                if unexpected:
                    messages.append("Unexpected key(s): " + ", ".join(repr(k) for k in unexpected))
                raise RuntimeError(
                    "Error(s) loading 3DINO-ViT checkpoint:\n\t" + "\n\t".join(messages)
                )
        return incompatible

    def additional_trainable(self):
        default_ = ["head"]
        return default_


@register_model("3dino_vit_a_3d")
def three_dino_vit_a_3d(**kwargs):
    kwargs.setdefault("patch_embed_size", (16, 16, 16))
    kwargs.setdefault("input_shape", (112, 112, 112))
    return ThreeDINOViTAdaption(**kwargs)
