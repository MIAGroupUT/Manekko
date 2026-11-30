from __future__ import annotations

import math
from typing import Callable, Literal, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn.functional as F
from torch import Tensor, nn
from torch.utils.checkpoint import checkpoint

from med_adapt.layers import DropPath, LayerScale, Mlp

try:
    from xformers.ops import memory_efficient_attention

    XFORMERS_AVAILABLE = True
except ImportError:
    memory_efficient_attention = None
    XFORMERS_AVAILABLE = False

Shape3D = Tuple[int, int, int]


def _to_3tuple(x: Sequence[int]) -> Shape3D:
    if len(x) != 3:
        raise ValueError(f"Expected a 3D shape, got {tuple(x)}")
    return int(x[0]), int(x[1]), int(x[2])


def _rope_rotate_half(x: Tensor) -> Tensor:
    x1, x2 = x.chunk(2, dim=-1)
    return torch.cat((-x2, x1), dim=-1)


def _rope_apply(x: Tensor, sin: Tensor, cos: Tensor) -> Tensor:
    n_tokens = x.shape[-2]
    n_spatial = sin.shape[-2]
    n_prefix = n_tokens - n_spatial
    if n_prefix < 0:
        raise ValueError(
            f"RoPE has {n_spatial} spatial positions but attention only has {n_tokens} tokens."
        )

    rotary_dim = sin.shape[-1]
    if rotary_dim > x.shape[-1]:
        raise ValueError(
            f"RoPE dimension {rotary_dim} exceeds attention head dimension {x.shape[-1]}."
        )

    prefix = x[:, :, :n_prefix]
    spatial = x[:, :, n_prefix:]

    spatial_rot = spatial[..., :rotary_dim]
    spatial_tail = spatial[..., rotary_dim:]

    input_dtype = spatial_rot.dtype
    rope_dtype = sin.dtype

    spatial_rot = spatial_rot.to(dtype=rope_dtype)
    spatial_rot = spatial_rot * cos + _rope_rotate_half(spatial_rot) * sin
    spatial_rot = spatial_rot.to(dtype=input_dtype)

    spatial = torch.cat((spatial_rot, spatial_tail), dim=-1)
    return torch.cat((prefix, spatial), dim=-2)


class RopePositionEmbedding3D(nn.Module):
    def __init__(
        self,
        head_dim: int,
        *,
        base: Optional[float] = 100.0,
        min_period: Optional[float] = None,
        max_period: Optional[float] = None,
        normalize_coords: Literal["min", "max", "separate"] = "separate",
        shift_coords: Optional[float] = None,
        jitter_coords: Optional[float] = None,
        rescale_coords: Optional[float] = 2.0,
        dtype: torch.dtype = torch.float32,
    ) -> None:
        super().__init__()

        both_periods = min_period is not None and max_period is not None
        if (base is None and not both_periods) or (base is not None and both_periods):
            raise ValueError("Provide either `base` or both `min_period` and `max_period`.")

        rotary_dim = (head_dim // 6) * 6
        if rotary_dim < 6:
            raise ValueError(f"head_dim={head_dim} is too small for axial 3D RoPE.")

        self.head_dim = int(head_dim)
        self.rotary_dim = int(rotary_dim)
        self.axis_dim = self.rotary_dim // 3
        self.num_periods = self.axis_dim // 2

        self.base = base
        self.min_period = min_period
        self.max_period = max_period
        self.normalize_coords = normalize_coords
        self.shift_coords = shift_coords
        self.jitter_coords = jitter_coords
        self.rescale_coords = rescale_coords
        self.rope_dtype = dtype

        self.register_buffer(
            "periods",
            torch.empty(self.num_periods, dtype=dtype),
            persistent=True,
        )
        self._init_periods()

    def _init_periods(self) -> None:
        device = self.periods.device
        dtype = self.periods.dtype

        if self.base is not None:
            periods = self.base ** (
                2 * torch.arange(self.num_periods, device=device, dtype=dtype) / self.axis_dim
            )
        else:
            assert self.min_period is not None and self.max_period is not None
            base = self.max_period / self.min_period
            exponents = torch.linspace(
                0,
                1,
                self.num_periods,
                device=device,
                dtype=dtype,
            )
            periods = base**exponents
            periods = periods / base
            periods = periods * self.max_period

        self.periods.data.copy_(periods)

    def _axis_coords(self, size: int, denom: float, *, device) -> Tensor:
        return (
            torch.arange(
                0.5,
                size,
                device=device,
                dtype=self.rope_dtype,
            )
            / denom
        )

    def forward(self, feat_shape: Shape3D) -> tuple[Tensor, Tensor]:
        h, w, d = _to_3tuple(feat_shape)
        device = self.periods.device

        if self.normalize_coords == "max":
            denom = float(max(h, w, d))
            coords_h = self._axis_coords(h, denom, device=device)
            coords_w = self._axis_coords(w, denom, device=device)
            coords_d = self._axis_coords(d, denom, device=device)
        elif self.normalize_coords == "min":
            denom = float(min(h, w, d))
            coords_h = self._axis_coords(h, denom, device=device)
            coords_w = self._axis_coords(w, denom, device=device)
            coords_d = self._axis_coords(d, denom, device=device)
        elif self.normalize_coords == "separate":
            coords_h = self._axis_coords(h, float(h), device=device)
            coords_w = self._axis_coords(w, float(w), device=device)
            coords_d = self._axis_coords(d, float(d), device=device)
        else:
            raise ValueError(f"Unknown normalize_coords={self.normalize_coords!r}")

        coords = torch.stack(
            torch.meshgrid(coords_h, coords_w, coords_d, indexing="ij"),
            dim=-1,
        ).reshape(-1, 3)
        coords = 2.0 * coords - 1.0

        if self.training and self.shift_coords is not None:
            shift = torch.empty(
                3,
                device=device,
                dtype=self.rope_dtype,
            ).uniform_(-self.shift_coords, self.shift_coords)
            coords = coords + shift[None]

        if self.training and self.jitter_coords is not None:
            jitter_max = math.log(self.jitter_coords)
            jitter = (
                torch.empty(
                    3,
                    device=device,
                    dtype=self.rope_dtype,
                )
                .uniform_(-jitter_max, jitter_max)
                .exp()
            )
            coords = coords * jitter[None]

        if self.training and self.rescale_coords is not None:
            rescale_max = math.log(self.rescale_coords)
            rescale = (
                torch.empty(
                    1,
                    device=device,
                    dtype=self.rope_dtype,
                )
                .uniform_(-rescale_max, rescale_max)
                .exp()
            )
            coords = coords * rescale

        angles = 2.0 * math.pi * coords[:, :, None] / self.periods[None, None, :]
        angles = angles.flatten(1, 2)
        angles = angles.tile(2)

        return torch.sin(angles), torch.cos(angles)


class MemEffAttention3D(nn.Module):
    def __init__(
        self,
        dim: int,
        num_heads: int,
        qkv_bias: bool = True,
        proj_bias: bool = True,
        attn_drop: float = 0.0,
        proj_drop: float = 0.0,
        head_dim: Optional[int] = None,
    ) -> None:
        super().__init__()

        self.dim = int(dim)
        self.num_heads = int(num_heads)

        if self.dim % self.num_heads != 0:
            raise ValueError(f"dim ({self.dim}) must be divisible by num_heads ({self.num_heads})")

        self.head_dim = self.dim // self.num_heads
        self.attn_dim = self.dim
        self.attn_drop = float(attn_drop)

        self.qkv = nn.Linear(dim, 3 * self.attn_dim, bias=qkv_bias)
        self.proj = nn.Linear(self.attn_dim, dim, bias=proj_bias)
        self.proj_drop = nn.Dropout(proj_drop)

    def forward(
        self,
        x: Tensor,
        *,
        rope: Optional[tuple[Tensor, Tensor]] = None,
        attn_bias=None,
    ) -> Tensor:
        b, n, _ = x.shape

        qkv = self.qkv(x).reshape(
            b,
            n,
            3,
            self.num_heads,
            self.head_dim,
        )
        q, k, v = torch.unbind(qkv, dim=2)

        # [B, N, H, D] -> [B, H, N, D] for RoPE / SDPA.
        q = q.transpose(1, 2)
        k = k.transpose(1, 2)
        v_heads = v.transpose(1, 2)

        if rope is not None:
            sin, cos = rope
            q = _rope_apply(q, sin, cos)
            k = _rope_apply(k, sin, cos)

        dropout = self.attn_drop if self.training else 0.0
        if attn_bias is None or isinstance(attn_bias, Tensor):
            out = F.scaled_dot_product_attention(
                q, k, v_heads, attn_mask=attn_bias, dropout_p=dropout
            ).transpose(1, 2)
        else:
            if not XFORMERS_AVAILABLE:
                raise ValueError("xFormers is required for non-tensor attention biases")
            out = memory_efficient_attention(
                q.transpose(1, 2), k.transpose(1, 2), v, attn_bias=attn_bias, p=dropout
            )
        out = out.reshape(b, n, self.attn_dim)

        return self.proj_drop(self.proj(out))


class EvaBlock3D(nn.Module):
    def __init__(
        self,
        dim: int,
        num_heads: int,
        mlp_ratio: float = 4.0,
        qkv_bias: bool = True,
        proj_bias: bool = True,
        ffn_bias: bool = True,
        proj_drop: float = 0.0,
        attn_drop: float = 0.0,
        drop_path: float = 0.0,
        norm_layer: Callable[..., nn.Module] = nn.LayerNorm,
        init_values: Optional[float] = None,
        head_dim: Optional[int] = None,
        **kwargs,
    ) -> None:
        super().__init__()
        del kwargs

        self.norm1 = norm_layer(dim)
        self.attn = MemEffAttention3D(
            dim=dim,
            num_heads=num_heads,
            qkv_bias=qkv_bias,
            proj_bias=proj_bias,
            attn_drop=attn_drop,
            proj_drop=proj_drop,
            head_dim=head_dim,
        )
        self.ls1 = (
            LayerScale(dim, init_values=init_values) if init_values is not None else nn.Identity()
        )
        self.drop_path1 = DropPath(drop_path) if drop_path > 0.0 else nn.Identity()

        self.norm2 = norm_layer(dim)
        self.mlp = Mlp(
            in_features=dim,
            hidden_features=int(dim * mlp_ratio),
            out_features=dim,
            act_layer=nn.GELU,
            drop=proj_drop,
            bias=ffn_bias,
        )
        self.ls2 = (
            LayerScale(dim, init_values=init_values) if init_values is not None else nn.Identity()
        )
        self.drop_path2 = DropPath(drop_path) if drop_path > 0.0 else nn.Identity()

    def forward(
        self,
        x: Tensor,
        *,
        rope: Optional[tuple[Tensor, Tensor]] = None,
    ) -> Tensor:
        x = x + self.drop_path1(self.ls1(self.attn(self.norm1(x), rope=rope)))
        x = x + self.drop_path2(self.ls2(self.mlp(self.norm2(x))))
        return x


class PatchDropout(nn.Module):
    """Drop only spatial tokens while preserving all prefix tokens."""

    def __init__(self, prob: float, num_prefix_tokens: int) -> None:
        super().__init__()
        if not 0.0 <= prob < 1.0:
            raise ValueError(f"patch dropout must be in [0, 1), got {prob}")
        self.prob = float(prob)
        self.num_prefix_tokens = int(num_prefix_tokens)

    def forward(self, x: Tensor) -> tuple[Tensor, Optional[Tensor]]:
        if not self.training or self.prob == 0.0:
            return x, None

        prefix = x[:, : self.num_prefix_tokens]
        patches = x[:, self.num_prefix_tokens :]

        b, n, c = patches.shape
        n_keep = max(1, int(n * (1.0 - self.prob)))
        noise = torch.rand(b, n, device=x.device)
        keep_indices = noise.argsort(dim=1)[:, :n_keep]
        keep_indices = keep_indices.sort(dim=1).values

        patches = torch.gather(
            patches,
            dim=1,
            index=keep_indices[..., None].expand(-1, -1, c),
        )
        return torch.cat((prefix, patches), dim=1), keep_indices


class Eva(nn.Module):
    def __init__(
        self,
        embed_dim: int = 1024,
        depth: int = 24,
        num_heads: int = 16,
        qkv_bias: bool = True,
        qkv_fused: bool = False,
        mlp_ratio: float = 4.0,
        swiglu_mlp: bool = False,
        scale_mlp: bool = False,
        scale_attn_inner: bool = False,
        pos_drop_rate: float = 0.0,
        proj_drop_rate: float = 0.0,
        attn_drop_rate: float = 0.0,
        drop_path_rate: float = 0.0,
        norm_layer: Callable[..., nn.Module] = nn.LayerNorm,
        init_values: Optional[float] = None,
        use_abs_pos_emb: bool = False,
        use_rot_pos_emb: bool = True,
        dynamic_img_size: bool = True,
        ref_feat_shape: Optional[Shape3D] = None,
        num_reg_tokens: int = 0,
        rope_impl=None,
        rope_kwargs: Optional[dict] = None,
        block_fn: Optional[Callable[..., nn.Module]] = None,
        head_dim: Optional[int] = None,
    ) -> None:
        super().__init__()

        # Retained in the signature for drop-in compatibility with Primus/EVA.
        del qkv_fused, swiglu_mlp, scale_mlp, scale_attn_inner, rope_impl

        self.num_features = self.embed_dim = int(embed_dim)
        self.num_heads = int(num_heads)
        self.num_reg_tokens = int(num_reg_tokens)
        self.num_prefix_tokens = 1 + self.num_reg_tokens
        self.dynamic_img_size = bool(dynamic_img_size)
        self.grad_checkpointing = False

        if ref_feat_shape is not None:
            ref_feat_shape = _to_3tuple(ref_feat_shape)
        self.ref_feat_shape = ref_feat_shape

        self.cls_token = nn.Parameter(torch.zeros(1, 1, embed_dim))

        if use_abs_pos_emb:
            if ref_feat_shape is None:
                raise ValueError("ref_feat_shape is required when use_abs_pos_emb=True.")
            num_patches = int(np.prod(ref_feat_shape))
            self.pos_embed = nn.Parameter(
                torch.zeros(
                    1,
                    self.num_prefix_tokens + num_patches,
                    embed_dim,
                )
            )
        else:
            self.pos_embed = None

        self.pos_drop = nn.Dropout(pos_drop_rate)

        if embed_dim % num_heads != 0:
            raise ValueError(
                f"embed_dim ({embed_dim}) must be divisible by num_heads ({num_heads})"
            )

        head_dim = embed_dim // num_heads

        if use_rot_pos_emb:
            rope_kwargs = {} if rope_kwargs is None else dict(rope_kwargs)
            self.rope = RopePositionEmbedding3D(
                head_dim=head_dim,
                **rope_kwargs,
            )
        else:
            self.rope = None

        dpr = np.linspace(0.0, drop_path_rate, depth)
        block_fn = EvaBlock3D if block_fn is None else block_fn

        self.blocks = nn.ModuleList(
            [
                block_fn(
                    dim=embed_dim,
                    num_heads=num_heads,
                    qkv_bias=qkv_bias,
                    mlp_ratio=mlp_ratio,
                    proj_drop=proj_drop_rate,
                    attn_drop=attn_drop_rate,
                    drop_path=float(dpr[i]),
                    norm_layer=norm_layer,
                    init_values=init_values,
                    head_dim=head_dim,
                )
                for i in range(depth)
            ]
        )
        self.norm = norm_layer(embed_dim)

        self.init_weights()
        self.fix_init_weight()

    def init_weights(self) -> None:
        def _init(m: nn.Module) -> None:
            if isinstance(m, nn.Linear):
                nn.init.trunc_normal_(m.weight, std=0.02)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
            elif isinstance(m, nn.LayerNorm):
                if m.weight is not None:
                    nn.init.ones_(m.weight)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)

        self.apply(_init)
        nn.init.trunc_normal_(self.cls_token, std=0.02)
        if self.pos_embed is not None:
            nn.init.trunc_normal_(self.pos_embed, std=0.02)

    def fix_init_weight(self) -> None:
        def rescale(param: Tensor, layer_id: int) -> None:
            param.div_(math.sqrt(2.0 * layer_id))

        with torch.no_grad():
            for layer_id, layer in enumerate(self.blocks, start=1):
                if hasattr(layer, "attn") and hasattr(layer.attn, "proj"):
                    rescale(layer.attn.proj.weight, layer_id)
                if hasattr(layer, "mlp") and hasattr(layer.mlp, "fc2"):
                    rescale(layer.mlp.fc2.weight, layer_id)

    @torch.jit.ignore
    def no_weight_decay(self):
        return {"pos_embed", "cls_token"}

    @torch.jit.ignore
    def set_grad_checkpointing(self, enable: bool = True) -> None:
        self.grad_checkpointing = enable

    def _interpolate_abs_pos_embed(self, feat_shape: Shape3D) -> Tensor:
        assert self.pos_embed is not None
        assert self.ref_feat_shape is not None

        if feat_shape == self.ref_feat_shape:
            return self.pos_embed

        prefix = self.pos_embed[:, : self.num_prefix_tokens]
        patch_pos = self.pos_embed[:, self.num_prefix_tokens :]

        rh, rw, rd = self.ref_feat_shape
        patch_pos = patch_pos.reshape(1, rh, rw, rd, self.embed_dim)
        patch_pos = patch_pos.permute(0, 4, 1, 2, 3)
        patch_pos = F.interpolate(
            patch_pos,
            size=feat_shape,
            mode="trilinear",
            align_corners=False,
        )
        patch_pos = patch_pos.permute(0, 2, 3, 4, 1).reshape(
            1,
            -1,
            self.embed_dim,
        )
        return torch.cat((prefix, patch_pos), dim=1)

    def _prepare_tokens(
        self,
        x: Tensor,
        feat_shape: Shape3D,
    ) -> tuple[Tensor, Optional[Tensor]]:
        b, n, _ = x.shape

        cls_token = self.cls_token.expand(b, -1, -1)
        x = torch.cat((cls_token, x), dim=1)

        if self.pos_embed is not None:
            x = x + self._interpolate_abs_pos_embed(feat_shape).to(dtype=x.dtype)

        x = self.pos_drop(x)

        return x

    def forward_features(
        self,
        x: Tensor,
        feat_shape: Optional[Shape3D] = None,
    ) -> tuple[Tensor, Optional[Tensor]]:
        if feat_shape is None:
            if self.ref_feat_shape is None:
                raise ValueError(
                    "feat_shape must be passed when ref_feat_shape was not configured."
                )
            feat_shape = self.ref_feat_shape
        feat_shape = _to_3tuple(feat_shape)

        x = self._prepare_tokens(x, feat_shape)
        rope = self.rope(feat_shape) if self.rope is not None else None

        for blk in self.blocks:
            if self.grad_checkpointing and not torch.jit.is_scripting():
                x = checkpoint(
                    lambda inp: blk(inp, rope=rope),
                    x,
                    use_reentrant=False,
                )
            else:
                x = blk(x, rope=rope)

        return self.norm(x)

    def forward(
        self,
        x: Tensor,
        feat_shape: Optional[Shape3D] = None,
    ) -> tuple[Tensor, Optional[Tensor]]:
        return self.forward_features(x, feat_shape=feat_shape)
