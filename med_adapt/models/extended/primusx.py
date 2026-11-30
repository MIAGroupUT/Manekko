from __future__ import annotations

import math
from typing import Any, Literal, Mapping, Optional

import torch
import torch.nn as nn
from dynamic_network_architectures.architectures.primus import Primus
from einops import rearrange

from med_adapt.models.extended.primusm import (
    PRIMUS_PATCH_PROJ_KEYS,
    UNETRDecoder,
    _adapt_patch_embed_channels,
    _adapt_pos_embed,
    possibly_clean_lightning_sd,
)
from med_adapt.utils.config import get_logger

logger = get_logger(__name__)


class NNFoundation(Primus):
    patch_embed_proj_keys = PRIMUS_PATCH_PROJ_KEYS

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
                "pred_from / num_q_tokens are accepted for compatibility but are not used by PrimusXAdaption"
            )
        self.task = task
        self.classes = classes
        self.n_modalities = n_modalities
        self.pred_from = pred_from
        self.num_q_tokens = num_q_tokens
        patch_embed_size = tuple(kwargs.pop("patch_embed_size", (8, 8, 8)))
        input_shape = tuple(kwargs.pop("input_shape", (192, 192, 192)))
        embed_dim = kwargs.pop("embed_dim", 1056)
        eva_depth = kwargs.pop("eva_depth", kwargs.pop("encoder_eva_depth", 40))
        eva_numheads = kwargs.pop("eva_numheads", kwargs.pop("encoder_eva_numheads", 16))
        kwargs.pop("decoder_eva_depth", None)
        kwargs.pop("decoder_eva_numheads", None)
        kwargs.pop("input_channels", None)
        kwargs.pop("output_channels", None)
        kwargs.pop("num_classes", None)
        kwargs.pop("patch_drop_rate", None)
        patch_drop_rate = 0.0
        kwargs.setdefault("drop_path_rate", 0.2)
        kwargs.setdefault("attn_drop_rate", 0.0)
        kwargs.setdefault("init_values", 0.1)
        kwargs.setdefault("scale_attn_inner", True)
        super().__init__(
            input_channels=n_modalities,
            embed_dim=embed_dim,
            patch_embed_size=patch_embed_size,
            num_classes=classes,
            eva_depth=eva_depth,
            eva_numheads=eva_numheads,
            input_shape=input_shape,
            patch_drop_rate=patch_drop_rate,
            **kwargs,
        )
        self.patch_size = patch_embed_size
        self.input_shape = input_shape
        if self.embed_dim != 1056:
            logger.warning(
                f"nnFoundationViT was pretrained with embed_dim=1056, but got embed_dim={self.embed_dim}"
            )
        blocks = self._get_eva_blocks()
        if len(blocks) != 40:
            logger.warning(
                f"nnFoundationViT was pretrained with 40 EVA blocks, but instantiated {len(blocks)}"
            )
        if hasattr(self, "up_projection"):
            del self.up_projection
        if task == "segmentation":
            depth = len(blocks)
            if depth % UNETRDecoder.N_TAPS:
                raise ValueError(
                    f"segmentation requires encoder depth divisible by {UNETRDecoder.N_TAPS}, got {depth}"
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
            if task in ("classification", "regression"):
                self.head = nn.Linear(self.embed_dim, classes)
            else:
                self.head = None
            if task == "regression":
                nn.init.constant_(self.head.bias, 5e1)

    def _get_eva_blocks(self):
        blocks = getattr(self.eva, "blocks", None)
        if blocks is None:
            raise AttributeError("PrimusXAdaption expects Primus.eva.blocks")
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
        return tokens.unflatten(1, grid).permute(0, 4, 1, 2, 3).contiguous()

    def _mean_pool_spatial_tokens(self, tokens):
        tokens = self._strip_register_tokens(tokens)
        tokens = self.eva.norm(tokens)
        return tokens.mean(dim=1)

    def _run_encoder(self, x):
        x = self.down_projection(x)
        _, _, w, h, d = x.shape
        grid = w, h, d
        n_spatial = math.prod(grid)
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
            missing = [i for i in self.tap_indices if i not in captured]
            if missing:
                raise RuntimeError(f"Failed to capture EVA blocks {missing}")
            skips = [self._tokens_to_spatial(captured[i], grid) for i in self.tap_indices]
            return self.head(skips, x)
        representation = self._mean_pool_spatial_tokens(encoded)
        if self.head is None:
            return representation
        return self.head(representation)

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
