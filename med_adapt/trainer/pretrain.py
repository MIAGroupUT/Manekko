from __future__ import annotations

from pathlib import Path
from typing import Sequence, Union

import lightning as pl
import numpy as np
import torch
import torch.distributed as dist
import torch.nn.functional as F
from einops import rearrange
from lightning import Callback
from ml_collections import ConfigDict

from med_adapt.layers import RunningNorm
from med_adapt.optim import init_optims_from_config
from med_adapt.scheduling import Schedule, Scheduler
from med_adapt.utils import get_models_path
from med_adapt.utils.config import get_logger
from med_adapt.utils.masking import generate_masks

logger = get_logger(__name__)


def apply_lr_multiplier(loc, step, sched):
    return loc.get("lr_multiplier", 1.0) * sched(step)


def apply_wd_multiplier(loc, step, sched):
    return loc.get("wd_multiplier", 1.0) * sched(step)


def get_per_sample_range(low, high, *, batch_size):
    world_size = dist.get_world_size() if dist.is_initialized() else 1
    rank = dist.get_rank() if dist.is_initialized() else 0
    global_batch = batch_size * world_size
    global_values = np.linspace(low, high, global_batch)
    start = rank * batch_size
    end = start + batch_size
    return global_values[[start, end - 1]]


def cosine_loss_to_angle_safe(loss):
    loss = torch.nan_to_num(loss, nan=4.0, posinf=4.0, neginf=0.0)
    cos_theta = torch.clamp(1.0 - loss / 2.0, -1.0, 1.0)
    return torch.acos(cos_theta)


def cosine_loss_to_angle_deg(loss):
    theta = cosine_loss_to_angle_safe(loss)
    return torch.rad2deg(theta)


def euclidean_medoid_sq(x):
    xx = (x**2).sum(-1, keepdim=True)
    d2 = xx + xx.transpose(1, 2) - 2 * (x @ x.transpose(1, 2))
    d2 = d2.clamp_min_(0)
    costs = d2.sqrt_().sum(-1)
    idx = costs.argmin(-1)
    medoids = x[torch.arange(x.shape[0], device=x.device), idx]
    return medoids


def cosine_heatmap(query, features):
    query = F.normalize(query, dim=1)
    features = F.normalize(features, dim=1)
    query = query.view(query.shape[0], query.shape[1], *[1] * (features.ndim - 2))
    return (query * features).sum(dim=1)


class PretrainTrainer(pl.LightningModule):
    def __init__(
        self,
        config: ConfigDict,
        model: torch.nn.Module,
        teacher_model: torch.nn.Module,
        *,
        load_reference: bool = True,
    ):
        super().__init__()
        self.config = config
        self.distill_from = self.config.distill_from
        self.model = model
        self.teacher_model = teacher_model
        self.running_norm = RunningNorm(
            self.teacher_model.embed_dim, channel_dim=1, momentum=0.01, eps=1e-06
        )
        if load_reference:
            self._load_reference()
        self.teacher_model.requires_grad_(False).eval()
        self.optims, self.scheduler = self.make_opt_sched()
        self.teacher_resize = self.config.data.get("teacher_resize", None)
        logger.info(f"Using teacher resize: {self.teacher_resize}")
        self.register_buffer(
            "imagenet_mean", torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1, 1)
        )
        self.register_buffer(
            "imagenet_std", torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1, 1)
        )
        self.mask_enabled = self.config.model.use_mask
        mask_cfg = getattr(self.config.model, "mask", None) or {}
        self.mask_prob = mask_cfg.get("mask_prob", 0.75)
        self.per_sample_range = tuple(mask_cfg.get("per_sample_range", [0.05, 0.1]))

    def _load_reference(self) -> None:
        ckpt_path = Path(self.config.pretrained.checkpoint).expanduser()
        if not ckpt_path.is_absolute():
            ckpt_path = get_models_path() / ckpt_path
        state_dict = torch.load(ckpt_path, map_location="cpu", weights_only=True)
        state_dict = state_dict.get("state_dict", state_dict)
        self.teacher_model.load_state_dict(state_dict, strict=True)
        logger.info("Loaded reference checkpoint from {}", ckpt_path)

    def get_modules_for_opt(self):
        return [self.model]

    def make_opt_sched(self) -> tuple[list[torch.optim.Optimizer], Scheduler]:
        opt = init_optims_from_config(self.config, self.get_modules_for_opt())
        scheduler = Scheduler()
        sched_config = self.config.scheduler
        for key, sched in sched_config:
            if key == "lr":
                for group_num in range(len(opt.param_groups)):
                    scheduler.add(
                        opt.param_groups[group_num],
                        key,
                        Schedule.parse(sched),
                        apply_lr_multiplier,
                    )
            if key == "weight_decay":
                for group_num in range(len(opt.param_groups)):
                    scheduler.add(
                        opt.param_groups[group_num],
                        key,
                        Schedule.parse(sched),
                        apply_wd_multiplier,
                    )
            if key == "rm_momentum":
                scheduler.add(
                    self.running_norm,
                    "momentum",
                    Schedule.parse(sched),
                    helpful_name=key,
                )
        return [opt], scheduler

    def _teacher_forward_plane(self, vol_norm: torch.Tensor, plane: str, chunk_size: int = 16):
        b, c, h, w, d = vol_norm.shape
        if plane == "axial":
            num_slices = d
            reference_axis = -2

            def get_chunk(start, end):
                return rearrange(vol_norm[..., start:end], "b c h w d -> (b d) c h w")

            def restore(features):
                return rearrange(features, "(b d) c h w -> b c h w d", b=b)

        elif plane == "coronal":
            num_slices = w
            reference_axis = -1

            def get_chunk(start, end):
                return rearrange(vol_norm[:, :, :, start:end, :], "b c h w d -> (b w) c h d")

            def restore(features):
                return rearrange(features, "(b w) c h d -> b c h w d", b=b)

        elif plane == "sagittal":
            num_slices = h
            reference_axis = -1

            def get_chunk(start, end):
                return rearrange(vol_norm[:, :, start:end, :, :], "b c h w d -> (b h) c w d")

            def restore(features):
                return rearrange(features, "(b h) c w d -> b c h w d", b=b)

        else:
            raise ValueError(f"Unknown plane: {plane}")
        chunks = []
        clss = []
        for start in range(0, num_slices, chunk_size):
            end = min(start + chunk_size, num_slices)
            slice_vol = get_chunk(start, end)
            if self.teacher_resize is not None:
                slice_vol = F.interpolate(
                    slice_vol,
                    size=self.teacher_resize,
                    mode="bicubic",
                    align_corners=False,
                )
            cls, intermediate_patch = self.teacher_model(slice_vol, distill_from=self.distill_from)
            chunks.append(restore(intermediate_patch))
            clss.append(rearrange(cls, "(b n) c -> b n c", b=b))
        concat_dim = {"axial": -1, "coronal": -2, "sagittal": -3}[plane]
        concat_vol = torch.cat(chunks, dim=concat_dim)
        planar_clss = torch.cat(clss, dim=1)
        resized_vol_feats = self._collapse_plane_to_grid(
            concat_vol, plane, target_size=concat_vol.size(reference_axis)
        )
        medoid_cls = euclidean_medoid_sq(planar_clss)
        return medoid_cls, resized_vol_feats

    def _collapse_plane_to_grid(self, x: torch.Tensor, plane: str, target_size: int):
        if plane == "axial":
            return F.adaptive_avg_pool3d(x, output_size=(x.shape[2], x.shape[3], target_size))
        elif plane == "coronal":
            return F.adaptive_avg_pool3d(x, output_size=(x.shape[2], target_size, x.shape[4]))
        elif plane == "sagittal":
            return F.adaptive_avg_pool3d(x, output_size=(target_size, x.shape[3], x.shape[4]))
        raise ValueError(plane)

    def _teacher_forward(self, volume: torch.Tensor, chunk_size: int = 16):
        ch_min = volume.amin(dim=(1, 2, 3, 4), keepdim=True)
        ch_max = volume.amax(dim=(1, 2, 3, 4), keepdim=True)
        denom = ch_max - ch_min
        denom = torch.where(denom < 0.1, 1.0, denom)
        vol_norm = (volume - ch_min) / denom
        vol_norm = (vol_norm - self.imagenet_mean) / self.imagenet_std
        axial_cls, axial = self._teacher_forward_plane(
            vol_norm, plane="axial", chunk_size=chunk_size
        )
        coronal_cls, coronal = self._teacher_forward_plane(
            vol_norm, plane="coronal", chunk_size=chunk_size
        )
        sagittal_cls, sagittal = self._teacher_forward_plane(
            vol_norm, plane="sagittal", chunk_size=chunk_size
        )
        spatial_full = torch.stack([axial, coronal, sagittal], dim=0).mean(dim=0)
        affinity_full = torch.stack(
            [
                cosine_heatmap(axial_cls, axial),
                cosine_heatmap(coronal_cls, coronal),
                cosine_heatmap(sagittal_cls, sagittal),
            ],
            dim=0,
        ).mean(0)
        spatial_dims = tuple(range(1, affinity_full.ndim))
        affinity_min = affinity_full.amin(dim=spatial_dims, keepdim=True)
        affinity_max = affinity_full.amax(dim=spatial_dims, keepdim=True)
        affinity_mid = (affinity_min + affinity_max) * 0.5
        affinity_mask = affinity_full >= affinity_mid
        affinity_mask = affinity_mask.unsqueeze(1)
        spatial_full = self.running_norm(spatial_full, mask=affinity_mask)
        return affinity_full, spatial_full

    def _distill_loss(self, t_affinity, t_patch, s_cls, s_patch):
        token_l2 = (t_patch - s_patch).square().mean()
        affinity_l2 = (t_affinity - cosine_heatmap(s_cls, s_patch)).square().mean()
        with torch.no_grad():
            t_pn, s_pn = (
                F.normalize(t_patch, p=2, eps=1e-06, dim=1),
                F.normalize(s_patch, p=2, eps=1e-06, dim=1),
            )
            token_cos = 2 - 2 * (t_pn * s_pn).sum(dim=1).mean(dim=(1, 2, 3)).mean()
            token_angle = cosine_loss_to_angle_deg(token_cos)
        loss_dict = {
            "loss": token_l2 + affinity_l2,
            "token_cos": token_cos,
            "token_l2": token_l2,
            "aff_l2": affinity_l2,
            "angle": token_angle,
        }
        return loss_dict

    def forward(self, x, *args, **kwargs):
        return self.model(x, *args, **kwargs)

    def _generate_masks(self, image: torch.Tensor) -> torch.Tensor:
        patch_resolution = tuple(
            size // patch for size, patch in zip(image.shape[-3:], self.model.patch_size)
        )
        batch_size = image.shape[0]
        masks = generate_masks(
            patch_resolution=patch_resolution,
            number_of_samples=batch_size,
            mask_prob=self.mask_prob,
            per_sample_range=get_per_sample_range(*self.per_sample_range, batch_size=batch_size),
        )
        return masks.to(image.device)

    def batch_to_loss(self, batch, train=False):
        image = batch["image"]
        self.teacher_model.eval()
        with torch.no_grad():
            t_aff, t_patch = self._teacher_forward(image)
        mask = None
        if self.mask_enabled and train:
            mask = self._generate_masks(image)
        s_cls, s_patch = self(image, distill_from=self.distill_from, mask=mask)
        loss_dict = self._distill_loss(t_aff, t_patch, s_cls, s_patch)
        return loss_dict

    def log_loss(self, loss, prefix, prog_bar, on_epoch, on_step):
        if isinstance(loss, dict):
            for key, value in loss.items():
                if (
                    isinstance(value, torch.Tensor)
                    or isinstance(value, float)
                    or isinstance(value, int)
                ):
                    self.log(
                        f"{prefix}/{key}",
                        value,
                        prog_bar=prog_bar,
                        on_epoch=on_epoch,
                        on_step=on_step,
                        sync_dist=on_epoch,
                    )
            return loss["loss"]
        else:
            self.log(
                f"{prefix}/loss",
                loss,
                prog_bar=prog_bar,
                on_epoch=on_epoch,
                on_step=on_step,
                sync_dist=on_epoch,
            )
            return loss

    def training_step(self, batch, batch_idx):
        loss = self.batch_to_loss(batch, train=True)
        return self.log_loss(loss, prefix="train", prog_bar=True, on_epoch=False, on_step=True)

    def validation_step(self, batch, batch_idx):
        loss = self.batch_to_loss(batch, train=False)
        return self.log_loss(loss, prefix="val", prog_bar=True, on_epoch=True, on_step=False)

    def configure_optimizers(self):
        return self.optims, []

    def configure_callbacks(self) -> Union[Sequence[Callback], Callback]:
        return [self.scheduler]
