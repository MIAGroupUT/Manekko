import torch
import torch.distributed as dist
import torch.nn as nn


class RunningNorm(nn.Module):
    def __init__(
        self,
        num_features: int,
        channel_dim: int = 1,
        momentum: float = 0.1,
        eps: float = 1e-5,
    ):
        super().__init__()

        self.channel_dim = channel_dim
        self.momentum = momentum
        self.eps = eps

        self.register_buffer("running_mean", torch.zeros(num_features))
        self.register_buffer("running_var", torch.ones(num_features))

    def _compute_global_stats(self, x, mask=None):
        channel_dim = self.channel_dim % x.ndim
        reduce_dims = tuple(d for d in range(x.ndim) if d != channel_dim)

        stats_dtype = torch.float32
        x_stats = x.to(stats_dtype)

        if mask is None:
            count = torch.tensor(
                x.numel() // x.shape[channel_dim],
                dtype=stats_dtype,
                device=x.device,
            )

            sum_ = x_stats.sum(dim=reduce_dims)
            sum_sq = x_stats.square().sum(dim=reduce_dims)

        else:
            mask = mask.to(device=x.device, dtype=stats_dtype)

            count = mask.sum()

            sum_ = (x_stats * mask).sum(dim=reduce_dims)
            sum_sq = (x_stats.square() * mask).sum(dim=reduce_dims)

        # Synchronize sufficient statistics across DDP ranks.
        if dist.is_available() and dist.is_initialized():
            dist.all_reduce(count, op=dist.ReduceOp.SUM)
            dist.all_reduce(sum_, op=dist.ReduceOp.SUM)
            dist.all_reduce(sum_sq, op=dist.ReduceOp.SUM)

        # Protect against a completely empty mask.
        count = count.clamp_min(1.0)

        mean = sum_ / count
        var = sum_sq / count - mean.square()

        # Numerical roundoff can produce tiny negative values.
        var = var.clamp_min(0.0)

        return mean, var

    def forward(self, x, mask=None):
        if self.training and self.momentum > 0:
            mean, var = self._compute_global_stats(x, mask=mask)

            with torch.no_grad():
                self.running_mean.lerp_(
                    mean.to(self.running_mean.dtype),
                    self.momentum,
                )
                self.running_var.lerp_(
                    var.to(self.running_var.dtype),
                    self.momentum,
                )
        else:
            mean = self.running_mean
            var = self.running_var

        shape = [1] * x.ndim
        shape[self.channel_dim] = -1

        mean = mean.view(shape)
        var = var.view(shape)

        return (x - mean) * torch.rsqrt(var + self.eps)
