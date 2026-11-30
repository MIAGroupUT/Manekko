from __future__ import annotations

from typing import Tuple, Union

import torch
from dynamic_network_architectures.building_blocks.patch_encode_decode import (
    PatchEmbedDeeperControlled,
)
from dynamic_network_architectures.initialization.weight_init import InitWeights_He
from einops import rearrange
from torch import nn

from med_adapt.models.base.eva import Eva
from med_adapt.registry import register_model

TUP3 = Tuple[int, int, int]
INT_TUP3 = Union[int, TUP3]


def set_requires_grad(module, value, original_values=None):
    current_values = []

    if original_values is not None:
        for p, v in zip(module.parameters(), original_values):
            p.requires_grad_(v)
        return None
    else:
        for p in module.parameters():
            current_values.append(p.requires_grad)
            p.requires_grad_(value)
    return current_values


def _maybe_to_3_tuple(size, name="tuple"):
    if isinstance(size, tuple):
        if len(size) != 3:
            raise ValueError(f"Incorrect length for tuple: {name}={len(size)=}, {size}")
        else:
            return size
    else:
        return size, size, size


class ManekkoEncoder(nn.Module):
    def __init__(
        self,
        volume_size: INT_TUP3 = (192, 192, 192),
        volume_patch_size: INT_TUP3 = (8, 8, 8),
        med_in_channels: int = 1,
        use_patch_decode: bool = False,
        use_mask: bool = False,
        embed_dim: int = 768,
        depth: int = 12,
        num_heads: int = 12,
        mlp_ratio: float = 4.0,
        num_register_tokens: int = 0,
        use_rot_pos_emb: bool = True,
        use_abs_pos_embed: bool = False,
        drop_path_rate: float = 0.2,
        proj_drop_rate: float = 0.0,
        attn_drop_rate: float = 0.0,
        rope_kwargs=None,
        init_values: float | None = 0.1,
        depth_per_level: Tuple[int, ...] = (1, 1, 1),
        ch_per_level: Tuple[int, ...] = (32, 64, 256, 1024),
        add_skips: bool = True,
        nonlin=nn.LeakyReLU,
        *args,
        **kwargs,
    ):
        super().__init__()

        del args, kwargs

        self.volume_size = _maybe_to_3_tuple(volume_size, "volume_size")
        self.patch_size = _maybe_to_3_tuple(volume_patch_size, "volume_patch_size")
        self.med_in_channels = med_in_channels
        self.embed_dim = embed_dim
        self.depth = depth
        self.num_heads = num_heads
        self.mlp_ratio = mlp_ratio
        self.num_register_tokens = num_register_tokens

        del use_patch_decode

        ref_feat_shape = tuple(v // p for v, p in zip(self.volume_size, self.patch_size))

        self.patch_embed = PatchEmbedDeeperControlled(
            input_channels=med_in_channels,
            embed_dim=embed_dim,
            depth_per_level=depth_per_level,
            ch_per_level=ch_per_level,
            add_skips=add_skips,
            nonlin=nonlin,
        )
        self.patch_embed.apply(InitWeights_He(1e-2))

        self.eva = Eva(
            embed_dim=embed_dim,
            depth=depth,
            num_heads=num_heads,
            ref_feat_shape=ref_feat_shape,
            num_reg_tokens=num_register_tokens,
            use_rot_pos_emb=use_rot_pos_emb,
            use_abs_pos_emb=use_abs_pos_embed,
            mlp_ratio=mlp_ratio,
            drop_path_rate=drop_path_rate,
            proj_drop_rate=proj_drop_rate,
            attn_drop_rate=attn_drop_rate,
            rope_kwargs=rope_kwargs,
            init_values=init_values,
        )

        self.use_mask = use_mask
        if self.use_mask:
            self.mask_token = torch.nn.Parameter(torch.zeros(1, self.embed_dim), requires_grad=True)

        if num_register_tokens > 0:
            self.register_tokens = nn.Parameter(torch.zeros(1, num_register_tokens, embed_dim))
            nn.init.normal_(self.register_tokens, std=1e-6)
        else:
            self.register_tokens = None

        self.init_weights()

    def init_weights(self):
        def _init(m):
            if isinstance(m, nn.Linear):
                nn.init.trunc_normal_(m.weight, std=0.02)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
            elif isinstance(m, nn.Conv3d):
                nn.init.trunc_normal_(m.weight, std=0.02)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
            elif isinstance(m, nn.LayerNorm):
                if m.weight is not None:
                    nn.init.ones_(m.weight)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)

        self.apply(_init)

        if getattr(self, "register_tokens", None) is not None:
            nn.init.trunc_normal_(self.register_tokens, std=0.02)

        if getattr(self, "mask_token", None) is not None:
            nn.init.trunc_normal_(self.mask_token, std=0.02)

    def forward(
        self,
        x: torch.Tensor,
        distill_from: int = -1,
        mask=None,
        return_dict: bool = False,
        **kwargs,
    ):
        del distill_from, kwargs

        x = self.patch_embed(x)
        _, _, h, w, d = x.shape

        x = rearrange(x, "b c h w d -> b (h w d) c")

        if mask is not None:
            x = torch.where(
                mask.reshape(x.shape[:2]).unsqueeze(-1).bool(), self.mask_token.to(x.dtype), x
            )

        if self.register_tokens is not None:
            x = torch.cat(
                (self.register_tokens.expand(x.shape[0], -1, -1), x),
                dim=1,
            )

        x = self.eva(x, feat_shape=(h, w, d))

        latent = x[:, 0]
        x = x[:, 1:]

        # Remove register tokens.
        if self.register_tokens is not None:
            x = x[:, self.num_register_tokens :]

        patch_latent = rearrange(x, "b (h w d) c -> b c h w d", h=h, w=w, d=d)

        if return_dict:
            return {"latent": latent, "patch_latent": patch_latent}

        return latent, patch_latent


@register_model("p_small")
@register_model("manekko_encoder_small")
def manekko_encoder_small(
    volume_size: INT_TUP3 = 192,
    volume_patch_size: INT_TUP3 = 8,
    med_in_channels: int = 1,
    num_register_tokens: int = 0,
    **kwargs,
):
    if "init_values" not in kwargs:
        kwargs["init_values"] = 0.1

    return ManekkoEncoder(
        volume_size=volume_size,
        volume_patch_size=volume_patch_size,
        med_in_channels=med_in_channels,
        embed_dim=384,
        depth=12,
        num_heads=6,
        mlp_ratio=4,
        num_register_tokens=num_register_tokens,
        **kwargs,
    )


primus_3d_small = manekko_encoder_small
