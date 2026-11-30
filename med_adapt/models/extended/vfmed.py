from __future__ import annotations

from functools import partial
from typing import Any, Literal, Mapping, Optional, Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F

from med_adapt.layers import Block, MemEffAttention
from med_adapt.models.base.vit2d import ViTv2
from med_adapt.models.extended.primusm import UNETRDecoder
from med_adapt.registry import register_model
from med_adapt.utils.config import get_logger
from med_adapt.utils.triplane import (
    IMAGENET_MEAN,
    IMAGENET_STD,
    PLANES,
    minmax_imagenet_normalise,
    teacher_forward_plane,
)

logger = get_logger(__name__)

VITV2_PATCH_EMBED_PROJ_KEYS: tuple[str, ...] = ("patch_embed.proj.weight",)


def round_up_to_power_of_2(n: int) -> int:
    """Round up to the nearest power of 2 (e.g., 14 -> 16, 16 -> 16, 17 -> 32)."""
    if n < 1:
        raise ValueError(f"n must be a positive integer, got {n}")
    return 1 << (n - 1).bit_length()


def possibly_clean_lightning_sd(state_dict, prefix="model"):
    if "state_dict" in state_dict:
        possibly_clean_sd = state_dict["state_dict"]
    else:
        possibly_clean_sd = dict(state_dict)
    sd = {
        k.replace(f"{prefix}.", ""): v
        for (k, v) in possibly_clean_sd.items()
        if k.startswith(prefix)
    }
    return sd if sd else possibly_clean_sd


def _adapt_patch_embed_channels(
    state_dict: Mapping[str, torch.Tensor],
    in_channels: int,
    proj_keys: Sequence[str] = VITV2_PATCH_EMBED_PROJ_KEYS,
) -> dict[str, torch.Tensor]:
    new_state_dict = dict(state_dict)
    found = [key for key in proj_keys if key in new_state_dict]
    if not found:
        logger.warning(
            "No known ViTv2 patch-embed projection key found. Skipping input-channel adaptation."
        )
        return new_state_dict
    for key in found:
        weight = new_state_dict[key]
        if weight.ndim != 4:
            raise ValueError(
                f"Expected {key} to have shape [out, in, kh, kw], got {tuple(weight.shape)}"
            )
        ckpt_inch = int(weight.shape[1])
        if ckpt_inch == in_channels:
            continue
        logger.info(f"{key}: in_ch {ckpt_inch} -> {in_channels}")
        mean_w = weight.mean(dim=1, keepdim=True)
        new_state_dict[key] = mean_w.repeat(1, in_channels, 1, 1) * (ckpt_inch / in_channels)
    return new_state_dict


class ViTv2Adaption(ViTv2):
    patch_embed_proj_keys = VITV2_PATCH_EMBED_PROJ_KEYS

    def __init__(
        self,
        *,
        n_modalities,
        task: Literal["regression", "classification", "segmentation", "none"],
        classes: int,
        planes: tuple[str, ...] = PLANES,
        pred_from: Optional[int] = None,
        num_q_tokens: Optional[int] = None,
        chunk_size: int = 16,
        **kwargs,
    ):
        if kwargs.get("block_chunks", 0):
            raise NotImplementedError("ViTv2Adaption does not support block_chunks")

        kwargs["in_chans"] = 3 if n_modalities == 1 else n_modalities

        super(ViTv2Adaption, self).__init__(**kwargs)

        self.task = task
        self.planes = planes
        self.classes = classes
        self.chunk_size = chunk_size
        self.n_modalities = n_modalities
        if pred_from is not None or num_q_tokens is not None:
            logger.info("pred_from / num_q_tokens are accepted but no longer used")
        self.pred_from = pred_from
        self.num_q_tokens = num_q_tokens

        mean = torch.tensor(IMAGENET_MEAN)
        std = torch.tensor(IMAGENET_STD)
        if self.in_channels != 3:
            mean = torch.full((self.in_channels,), mean.mean().item())
            std = torch.full((self.in_channels,), std.mean().item())
        self.register_buffer("norm_mean", mean.view(1, -1, 1, 1, 1), persistent=False)
        self.register_buffer("norm_std", std.view(1, -1, 1, 1, 1), persistent=False)

        depth = len(self.blocks)
        if task == "segmentation":
            if depth % UNETRDecoder.N_TAPS:
                raise ValueError(
                    f"segmentation needs depth % {UNETRDecoder.N_TAPS} == 0, got {depth}"
                )
            stage_len = depth // UNETRDecoder.N_TAPS
            self.tap_indices = [stage_len * k - 1 for k in range(1, UNETRDecoder.N_TAPS + 1)]
            self.head = UNETRDecoder(
                patch_size=(round_up_to_power_of_2(self.patch_size),) * 3,
                embed_dim=self.embed_dim,
                out_chans=classes,
                in_chans=n_modalities,
            )
        elif task in ("classification", "regression", "none"):
            self.tap_indices = [depth - 1]
            self.head = (
                nn.Linear(self.embed_dim, classes)
                if task in ("classification", "regression")
                else None
            )
            if task == "regression":
                nn.init.constant_(self.head.bias, 5e1)
        else:
            raise ValueError(f"Unknown task {task!r}")

    def _forward_taps(self, x, taps):
        h_p, w_p = x.shape[-2] // self.patch_size, x.shape[-1] // self.patch_size
        n_prefix = self.num_register_tokens + 1

        tokens = self.prepare_tokens(x)
        captured = []
        for i, blk in enumerate(self.blocks):
            tokens = blk(tokens)
            if i in taps:
                captured.append(tokens)

        cls_token = self.norm(captured[-1][:, 0])
        patches = torch.cat(
            [
                self.norm(t[:, n_prefix:]).unflatten(1, (h_p, w_p)).permute(0, 3, 1, 2)
                for t in captured
            ],
            dim=1,
        )
        return cls_token, patches

    def _triplane_features(self, x, taps):
        h, w, d = x.shape[-3:]
        p = self.patch_size
        stack_targets = {"axial": d // p, "coronal": w // p, "sagittal": h // p}

        vol_norm = minmax_imagenet_normalise(x, mean=self.norm_mean, std=self.norm_std)

        clss, feats = [], []
        for plane in self.planes:
            cls_token, spatial = teacher_forward_plane(
                self._forward_taps,
                vol_norm,
                plane=plane,
                chunk_size=self.chunk_size,
                stack_target=stack_targets.get(plane),
                taps=taps,
            )
            clss.append(cls_token)
            feats.append(spatial)

        return torch.stack(clss).mean(0), torch.stack(feats).mean(0)

    def forward_features(self, x):
        """Return ``{"latent": [B, C], "patch_latent": [B, C, g, g, g]}`` from the last block."""
        cls_token, spatial = self._triplane_features(x, taps=(len(self.blocks) - 1,))
        return {"latent": cls_token, "patch_latent": spatial}

    def forward(self, x, **kwargs):
        del kwargs
        cls_token, spatial = self._triplane_features(x, taps=self.tap_indices)
        if self.task == "segmentation":
            skips = list(spatial.chunk(len(self.tap_indices), dim=1))
            logits = self.head(skips, x)
            if logits.shape[2:] != x.shape[2:]:
                logits = F.interpolate(
                    logits, size=x.shape[2:], mode="trilinear", align_corners=False
                )
            return logits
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
            in_channels=self.in_channels,
            proj_keys=self.patch_embed_proj_keys,
        )

    def additional_trainable(self):
        return ["head"]

    def do_not_load(self):
        return None


@register_model("vitv2_a_3d_small")
def vitv2_a_3d_small(n_modalities: int = 1, patch_size=14, num_register_tokens=4, **kwargs):
    if "init_values" not in kwargs:
        kwargs["init_values"] = 0.1
    return ViTv2Adaption(
        n_modalities=n_modalities,
        patch_size=patch_size,
        embed_dim=384,
        depth=12,
        num_heads=6,
        mlp_ratio=4,
        block_fn=partial(Block, attn_class=MemEffAttention),
        num_register_tokens=num_register_tokens,
        **kwargs,
    )
