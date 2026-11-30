from __future__ import annotations

from typing import Callable, Optional, Sequence

import torch
import torch.nn.functional as F
from einops import rearrange

PLANES: tuple[str, ...] = ("axial", "coronal", "sagittal")

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


def euclidean_medoid_sq(x: torch.Tensor) -> torch.Tensor:
    xx = (x**2).sum(-1, keepdim=True)
    d2 = xx + xx.transpose(1, 2) - 2 * (x @ x.transpose(1, 2))
    d2 = d2.clamp_min_(0)

    costs = d2.sqrt_().sum(-1)
    idx = costs.argmin(-1)

    medoids = x[torch.arange(x.shape[0], device=x.device), idx]
    return medoids


def cosine_heatmap(query: torch.Tensor, features: torch.Tensor) -> torch.Tensor:
    query = F.normalize(query, dim=1)
    features = F.normalize(features, dim=1)

    # broadcast query across spatial dimensions
    query = query.view(query.shape[0], query.shape[1], *([1] * (features.ndim - 2)))

    # dot product over channel dimension
    return (query * features).sum(dim=1)


def minmax_imagenet_normalise(
    volume: torch.Tensor,
    mean: Optional[torch.Tensor] = None,
    std: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    if mean is None:
        mean = torch.tensor(IMAGENET_MEAN, device=volume.device).view(1, 3, 1, 1, 1)
    if std is None:
        std = torch.tensor(IMAGENET_STD, device=volume.device).view(1, 3, 1, 1, 1)

    ch_min = volume.amin(dim=(1, 2, 3, 4), keepdim=True)
    ch_max = volume.amax(dim=(1, 2, 3, 4), keepdim=True)

    denom = ch_max - ch_min
    denom = torch.where(denom < 0.1, 1.0, denom)

    vol_norm = (volume - ch_min) / denom
    return (vol_norm - mean) / std


def get_plane_slices(vol: torch.Tensor, plane: str, start: int, end: int):
    if plane == "axial":
        return rearrange(vol[..., start:end], "b c h w d -> (b d) c h w")
    if plane == "coronal":
        return rearrange(vol[:, :, :, start:end, :], "b c h w d -> (b w) c h d")
    if plane == "sagittal":
        return rearrange(vol[:, :, start:end, :, :], "b c h w d -> (b h) c w d")
    raise ValueError(f"Unknown plane: {plane}")


def restore_plane_features(features: torch.Tensor, plane: str, b: int):
    if plane == "axial":
        return rearrange(features, "(b d) c h w -> b c h w d", b=b)
    if plane == "coronal":
        return rearrange(features, "(b w) c h d -> b c h w d", b=b)
    if plane == "sagittal":
        return rearrange(features, "(b h) c w d -> b c h w d", b=b)
    raise ValueError(f"Unknown plane: {plane}")


def num_plane_slices(vol: torch.Tensor, plane: str) -> int:
    _, _, h, w, d = vol.shape
    return {"axial": d, "coronal": w, "sagittal": h}[plane]


def collapse_plane_to_grid(x: torch.Tensor, plane: str, target_size: int):
    if plane == "axial":
        output_size = (x.shape[2], x.shape[3], target_size)
    elif plane == "coronal":
        output_size = (x.shape[2], target_size, x.shape[4])
    elif plane == "sagittal":
        output_size = (target_size, x.shape[3], x.shape[4])
    else:
        raise ValueError(plane)
    return F.adaptive_avg_pool3d(x, output_size=output_size)


def resize_slices(slices: torch.Tensor, size: Optional[Sequence[int]]):
    if size is None:
        return slices
    return F.interpolate(slices, size=tuple(size), mode="bicubic", align_corners=False)


def teacher_forward_plane(
    teacher: Callable,
    vol_norm: torch.Tensor,
    plane: str,
    chunk_size: int = 16,
    teacher_resize: Optional[Sequence[int]] = None,
    return_slice_cls: bool = False,
    stack_target: Optional[int] = None,
    **teacher_kwargs,
):
    b = vol_norm.shape[0]
    num_slices = num_plane_slices(vol_norm, plane)
    reference_axis = {"axial": -2, "coronal": -1, "sagittal": -1}[plane]

    chunks = []
    clss = []

    for start in range(0, num_slices, chunk_size):
        end = min(start + chunk_size, num_slices)

        slice_vol = get_plane_slices(vol_norm, plane, start, end)
        slice_vol = resize_slices(slice_vol, teacher_resize)

        cls, intermediate_patch = teacher(slice_vol, **teacher_kwargs)
        chunks.append(restore_plane_features(intermediate_patch, plane, b))
        clss.append(rearrange(cls, "(b n) c -> b n c", b=b))

    concat_dim = {
        "axial": -1,  # D
        "coronal": -2,  # W
        "sagittal": -3,  # H
    }[plane]

    concat_vol = torch.cat(chunks, dim=concat_dim)
    planar_clss = torch.cat(clss, dim=1)

    resized_vol_feats = collapse_plane_to_grid(
        concat_vol,
        plane,
        target_size=(
            stack_target if stack_target is not None else concat_vol.size(reference_axis)
        ),  # old behaviour
    )
    medoid_cls = euclidean_medoid_sq(planar_clss)

    if return_slice_cls:
        return medoid_cls, resized_vol_feats, planar_clss
    return medoid_cls, resized_vol_feats


def triplane_forward(
    teacher: Callable,
    vol_norm: torch.Tensor,
    chunk_size: int = 16,
    teacher_resize: Optional[Sequence[int]] = None,
    return_planes: bool = False,
    **teacher_kwargs,
):
    planes = {}
    for plane in PLANES:
        planes[plane] = teacher_forward_plane(
            teacher,
            vol_norm,
            plane=plane,
            chunk_size=chunk_size,
            teacher_resize=teacher_resize,
            return_slice_cls=True,
            **teacher_kwargs,
        )

    shapes = {plane: tuple(planes[plane][1].shape) for plane in PLANES}
    if len(set(shapes.values())) != 1:
        raise RuntimeError(
            f"Tri-plane features do not share a common grid, use a cubic input: {shapes}"
        )

    spatial_full = torch.stack([planes[p][1] for p in PLANES], dim=0).mean(dim=0)
    affinity_full = torch.stack(
        [cosine_heatmap(planes[p][0], planes[p][1]) for p in PLANES], dim=0
    ).mean(0)

    if return_planes:
        return affinity_full, spatial_full, planes
    return affinity_full, spatial_full


FOREGROUND_MODES: tuple[str, ...] = ("greater", "lesser")


def affinity_foreground(affinity: torch.Tensor, mode: str = "greater") -> torch.Tensor:
    spatial_dims = tuple(range(1, affinity.ndim))
    affinity_min = affinity.amin(dim=spatial_dims, keepdim=True)
    affinity_max = affinity.amax(dim=spatial_dims, keepdim=True)
    threshold = (affinity_min + affinity_max) * 0.5
    if mode in ("greater",):
        return affinity >= threshold
    elif mode in ("lesser",):
        return affinity <= threshold
    raise ValueError(f"Unknown foreground mode {mode!r}, expected {FOREGROUND_MODES}")
