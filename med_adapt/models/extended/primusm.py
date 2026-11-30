from __future__ import annotations

import math
from typing import Any, Literal, Mapping, Optional, Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F
from dynamic_network_architectures.architectures.primus import PrimusM
from einops import rearrange

from med_adapt.registry import register_model
from med_adapt.utils.config import get_logger

logger = get_logger(__name__)

PRIMUS_PATCH_PROJ_KEYS: tuple[str, ...] = ("down_projection.proj.weight",)


def possibly_clean_lightning_sd(state_dict, prefix="model"):
    if "state_dict" in state_dict:
        possibly_clean_sd = state_dict["state_dict"]
    elif "network_weights" in state_dict:
        possibly_clean_sd = state_dict["network_weights"]
    else:
        possibly_clean_sd = dict(state_dict)
    sd = {
        k.replace(f"{prefix}.", ""): v
        for (k, v) in possibly_clean_sd.items()
        if k.startswith(prefix)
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


def _infer_cubic_grid(n_tokens: int) -> tuple[int, int, int]:
    side = round(n_tokens ** (1.0 / 3.0))
    if side**3 != n_tokens:
        raise ValueError(f"Cannot infer cubic positional-embedding grid from {n_tokens} tokens")
    return side, side, side


def _adapt_pos_embed(
    state_dict: Mapping[str, torch.Tensor],
    target_pos_embed: torch.Tensor,
    target_grid: tuple[int, int, int],
    pos_embed_key: str = "eva.pos_embed",
) -> dict[str, torch.Tensor]:
    new_state_dict = dict(state_dict)
    if pos_embed_key not in new_state_dict:
        return new_state_dict
    source = new_state_dict[pos_embed_key]
    if source.shape == target_pos_embed.shape:
        logger.info(f"Keeping original positional embedding: {source.shape}")
        return new_state_dict
    if source.ndim != 3:
        raise ValueError(f"Expected {pos_embed_key} to have shape [1, N, C], got {source.shape}")
    if target_pos_embed.ndim != 3:
        raise ValueError(
            f"Expected target positional embedding to have shape [1, N, C], got {target_pos_embed.shape}"
        )
    if source.shape[0] != 1 or target_pos_embed.shape[0] != 1:
        raise ValueError("Positional embedding interpolation currently expects batch dimension 1")
    if source.shape[-1] != target_pos_embed.shape[-1]:
        raise ValueError(
            f"Cannot resize positional embedding because embedding dimensions differ: checkpoint={source.shape[-1]}, model={target_pos_embed.shape[-1]}"
        )
    source_grid = _infer_cubic_grid(source.shape[1])
    if math.prod(target_grid) != target_pos_embed.shape[1]:
        raise ValueError(
            f"Target grid {target_grid} contains {math.prod(target_grid)} positions but model positional embedding has {target_pos_embed.shape[1]} tokens"
        )
    logger.info(f"Resizing positional embedding: {source_grid} -> {target_grid}")
    source = source.reshape(1, *source_grid, source.shape[-1]).permute(0, 4, 1, 2, 3)
    if all(t <= s for (s, t) in zip(source_grid, target_grid)):
        mode = "area"
        source = F.interpolate(source, size=target_grid, mode=mode)
    else:
        mode = "trilinear"
        source = F.interpolate(source, size=target_grid, mode=mode, align_corners=False)
    logger.info(f"Positional embedding interpolation mode: {mode}")
    source = source.permute(0, 2, 3, 4, 1).reshape(1, math.prod(target_grid), source.shape[1])
    new_state_dict[pos_embed_key] = source
    return new_state_dict


def _adapt_patch_embed_channels(
    state_dict: Mapping[str, torch.Tensor],
    n_modalities: int,
    proj_keys: Sequence[str] = PRIMUS_PATCH_PROJ_KEYS,
) -> dict[str, torch.Tensor]:
    new_state_dict = dict(state_dict)
    found = [key for key in proj_keys if key in new_state_dict]
    if not found:
        logger.warning(
            "No known PrimusM input projection key was found. Skipping checkpoint input-channel adaptation."
        )
        return new_state_dict
    ckpt_channels = {_checkpoint_input_channels(new_state_dict, key) for key in found}
    if len(ckpt_channels) != 1:
        details = {key: _checkpoint_input_channels(new_state_dict, key) for key in found}
        raise ValueError(f"PrimusM patch-embedding weights disagree on input channels: {details}")
    ckpt_inch = ckpt_channels.pop()
    if ckpt_inch == n_modalities:
        logger.info(f"Keeping original trained patch_embed: {ckpt_inch}")
        return new_state_dict
    logger.info(f"in_ch: {ckpt_inch} -> {n_modalities}")
    for proj_key in found:
        weight = new_state_dict[proj_key]
        mean_w = weight.mean(dim=1, keepdim=True)
        new_state_dict[proj_key] = mean_w.repeat(1, n_modalities, 1, 1, 1) * (
            ckpt_inch / n_modalities
        )
    return new_state_dict


class UNETRDecoder(nn.Module):
    N_TAPS = 4

    def __init__(
        self,
        patch_size,
        embed_dim: int,
        out_chans: int,
        in_chans: int,
        base_dim: int = 64,
    ):
        super().__init__()
        exps = [round(math.log2(p)) for p in patch_size]
        if any(2**e != p for (e, p) in zip(exps, patch_size)) or max(exps) < 1:
            raise ValueError(f"UNETRDecoder needs power-of-two patch sizes >= 2, got {patch_size}")
        n_up = max(exps)
        factors = [tuple(2 if i >= n_up - e else 1 for e in exps) for i in range(n_up)]
        dims = [max(base_dim << n_up - i, base_dim) for i in range(n_up + 1)]
        self.n_up = n_up
        self.skip_idx = [max(self.N_TAPS - 2 - i, 0) for i in range(n_up)]

        def conv_block(cin, cout, k=1, p=0):
            return nn.Sequential(
                nn.Conv3d(cin, cout, k, padding=p), nn.InstanceNorm3d(cout), nn.GELU()
            )

        self.bottleneck = conv_block(embed_dim, dims[0])
        self.skip_proj = nn.ModuleList([conv_block(embed_dim, dims[i + 1]) for i in range(n_up)])
        self.ups = nn.ModuleList(
            [
                nn.ConvTranspose3d(dims[i], dims[i + 1], kernel_size=f, stride=f)
                for (i, f) in enumerate(factors)
            ]
        )
        self.fuse = nn.ModuleList(
            [
                conv_block(dims[i + 1] * (3 if i == n_up - 1 else 2), dims[i + 1], k=3, p=1)
                for i in range(n_up)
            ]
        )
        self.input_proj = conv_block(in_chans, dims[-1], k=3, p=1)
        self.head = nn.Conv3d(dims[-1], out_chans, kernel_size=1)

    def forward(self, skips, x_in):
        x = self.bottleneck(skips[-1])
        for i in range(self.n_up):
            x = self.ups[i](x)
            s = self.skip_proj[i](skips[self.skip_idx[i]])
            if s.shape[2:] != x.shape[2:]:
                s = F.interpolate(s, size=x.shape[2:], mode="trilinear", align_corners=False)
            parts = [x, s]
            if i == self.n_up - 1:
                input_skip = self.input_proj(x_in)
                if input_skip.shape[2:] != x.shape[2:]:
                    input_skip = F.interpolate(
                        input_skip,
                        size=x.shape[2:],
                        mode="trilinear",
                        align_corners=False,
                    )
                parts.append(input_skip)
            x = self.fuse[i](torch.cat(parts, dim=1))
        return self.head(x)


class PrimusMAdaption(PrimusM):
    patch_embed_proj_keys = PRIMUS_PATCH_PROJ_KEYS

    def __init__(
        self,
        *,
        n_modalities,
        task: Literal["regression", "classification", "segmentation", "none"],
        classes: int,
        pred_from: Optional[int] = None,
        num_q_tokens: Optional[int] = None,
        **kwargs,
    ):
        if pred_from is not None or num_q_tokens is not None:
            print("pred_from / num_q_tokens are accepted but no longer used")
        self.task = task
        self.classes = classes
        self.n_modalities = n_modalities
        self.pred_from = pred_from
        self.num_q_tokens = num_q_tokens
        patch_embed_size = kwargs.pop("patch_embed_size", (8, 8, 8))
        input_shape = kwargs.pop("input_shape", (160, 160, 160))
        kwargs.pop("input_channels", None)
        kwargs.pop("output_channels", None)
        super(PrimusMAdaption, self).__init__(
            input_channels=n_modalities,
            output_channels=classes,
            patch_embed_size=patch_embed_size,
            input_shape=input_shape,
            **kwargs,
        )
        self.patch_size = tuple(patch_embed_size)
        self.input_shape = tuple(input_shape)
        if hasattr(self, "up_projection"):
            del self.up_projection
        blocks = self._get_eva_blocks()
        if task == "segmentation":
            if self.eva.patch_drop is not None:
                raise ValueError(
                    "PrimusMAdaption segmentation requires patch_drop_rate=0 because UNETR taps must retain the full spatial token grid"
                )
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
            raise AttributeError("PrimusMAdaption expects PrimusM.eva.blocks")
        return blocks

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

    def _strip_register_tokens(self, tokens):
        if self.register_tokens is None:
            return tokens
        n_registers = self.register_tokens.shape[1]
        return tokens[:, n_registers:, :]

    def _tokens_to_spatial(self, tokens, grid):
        tokens = self._strip_register_tokens(tokens)
        tokens = self.eva.norm(tokens)
        expected = math.prod(grid)
        if tokens.shape[1] != expected:
            raise ValueError(
                f"Expected {expected} spatial tokens for grid={grid}, got {tokens.shape[1]}"
            )
        return tokens.unflatten(1, grid).permute(0, -1, 1, 2, 3)

    def _mean_pool_spatial_tokens(self, tokens):
        tokens = self._strip_register_tokens(tokens)
        tokens = self.eva.norm(tokens)
        return tokens.mean(dim=1)

    def _run_encoder(self, x):
        x = self.down_projection(x)
        _, _, w, h, d = x.shape
        grid = w, h, d
        tokens = rearrange(x, "b c w h d -> b (w h d) c")
        if self.register_tokens is not None:
            tokens = torch.cat(
                (self.register_tokens.expand(tokens.shape[0], -1, -1), tokens), dim=1
            )
        captured = {}
        handles = []
        if self.task == "segmentation":
            wanted = set(self.tap_indices)
            for i, block in enumerate(self._get_eva_blocks()):
                if i not in wanted:
                    continue

                def hook_fn(_module, _inputs, output, idx=i):
                    captured[idx] = self._extract_token_tensor(output)

                handles.append(block.register_forward_hook(hook_fn))
        try:
            encoded, keep_indices = self.eva(tokens)
        finally:
            for handle in handles:
                handle.remove()
        if keep_indices is not None:
            n_spatial = math.prod(grid)
            if self.register_tokens is not None:
                n_registers = self.register_tokens.shape[1]
                register_tokens = encoded[:, :n_registers]
                spatial_tokens = encoded[:, n_registers:]
            else:
                register_tokens = None
                spatial_tokens = encoded
            spatial_tokens, _ = self.restore_full_sequence(spatial_tokens, keep_indices, n_spatial)
            if register_tokens is not None:
                encoded = torch.cat((register_tokens, spatial_tokens), dim=1)
            else:
                encoded = spatial_tokens
        return encoded, captured, grid

    def forward_features(self, x):
        """Return ``{"latent": [B, C], "patch_latent": [B, C, h, w, d]}``.

        There is no CLS token, so ``latent`` is the mean of the spatial tokens,
        as used by the classification head.
        """
        encoded, _, grid = self._run_encoder(x)
        spatial_tokens = self._strip_register_tokens(encoded)
        patch_latent = spatial_tokens.unflatten(1, grid).permute(0, 4, 1, 2, 3)
        return {
            "latent": spatial_tokens.mean(dim=1),
            "patch_latent": patch_latent.contiguous(),
        }

    def forward(self, x, **kwargs):
        del kwargs
        encoded, captured, grid = self._run_encoder(x)
        if self.task == "segmentation":
            skips = [self._tokens_to_spatial(captured[i], grid) for i in self.tap_indices]
            return self.head(skips, x)
        spatial_tokens = self._strip_register_tokens(encoded)
        representation = spatial_tokens.mean(dim=1)
        return self.head(representation) if self.head is not None else representation

    def do_not_load(self):
        return "up_projection", "patch_decode"

    def _drop_ignored_checkpoint_keys(self, state_dict: Mapping[str, Any]):
        ignored = self.do_not_load()
        return {
            key: value
            for (key, value) in state_dict.items()
            if not any(key == prefix or key.startswith(f"{prefix}.") for prefix in ignored)
        }

    def adapt_checkpoint_pos_embed(self, state_dict: Mapping[str, torch.Tensor]):
        if not hasattr(self.eva, "pos_embed") or self.eva.pos_embed is None:
            return dict(state_dict)
        target_grid = tuple(s // p for (s, p) in zip(self.input_shape, self.patch_size))
        return _adapt_pos_embed(
            state_dict=state_dict,
            target_pos_embed=self.eva.pos_embed,
            target_grid=target_grid,
            pos_embed_key="eva.pos_embed",
        )

    def adapt_checkpoint_input_channels(self, state_dict: Mapping[str, torch.Tensor]):
        return _adapt_patch_embed_channels(
            state_dict=state_dict,
            n_modalities=self.n_modalities,
            proj_keys=self.patch_embed_proj_keys,
        )

    def load_state_dict(
        self, state_dict: Mapping[str, Any], strict: bool = True, assign: bool = False
    ):
        state_dict = possibly_clean_lightning_sd(state_dict)
        state_dict = self._drop_ignored_checkpoint_keys(state_dict)
        state_dict = self.adapt_checkpoint_input_channels(state_dict)
        state_dict = self.adapt_checkpoint_pos_embed(state_dict)
        return super().load_state_dict(state_dict, strict=strict, assign=assign)

    def additional_trainable(self):
        default_ = ["head"]
        return default_


@register_model("primusm_a_3d")
def primusm_a_3d(**kwargs):
    kwargs.setdefault("patch_embed_size", (8, 8, 8))
    kwargs.setdefault("input_shape", (96, 96, 96))
    return PrimusMAdaption(**kwargs)
