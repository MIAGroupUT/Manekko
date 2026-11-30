import argparse
from importlib import import_module
from pathlib import Path

import lightning as pl
import torch
from lightning.pytorch.callbacks import LearningRateMonitor, ModelCheckpoint
from lightning.pytorch.loggers import CSVLogger

from med_adapt.datasets import build_synthetic_dataloaders
from med_adapt.models import manekko_encoder_small, vitv2_small
from med_adapt.trainer import PretrainTrainer
from med_adapt.utils.config import get_config
from med_adapt.utils.paths import get_results_path


def build_model(config):
    if config.model.size != "small":
        raise ValueError("The release provides the small Manekko encoder and reference model.")
    crop_size = tuple(config.data.crop_size)
    patch_size = tuple(config.model.volume_patch_size)
    reference_patch_size = 14
    if patch_size != (8, 8, 8):
        raise ValueError("The released encoder uses an 8 × 8 × 8 patch stride.")
    if len(crop_size) != 3 or len(set(crop_size)) != 1 or crop_size[0] < 16 or crop_size[0] % 8:
        raise ValueError(
            "Pretraining requires cubic crops with a side divisible by 8 and at least 16."
        )
    reference_side = crop_size[0] // patch_size[0] * reference_patch_size
    if tuple(config.data.teacher_resize) != (reference_side, reference_side):
        raise ValueError(f"Set data.teacher_resize to [{reference_side}, {reference_side}].")

    teacher = vitv2_small(img_size=518, patch_size=reference_patch_size, in_chans=3)
    student = manekko_encoder_small(
        volume_size=crop_size,
        volume_patch_size=patch_size,
        use_mask=config.model.use_mask,
    )
    return teacher, student


def main():
    parser = argparse.ArgumentParser(description="Pretrain a Manekko encoder.")
    parser.add_argument("--config", type=Path, required=True)
    data_source = parser.add_mutually_exclusive_group(required=True)
    data_source.add_argument("--data-factory", metavar="MODULE:FUNCTION")
    data_source.add_argument("--smoke-test", action="store_true")
    args = parser.parse_args()

    config = get_config(args.config.resolve())
    pl.seed_everything(config.seed, workers=True)
    torch.set_float32_matmul_precision("medium")

    if args.smoke_test:
        config.data.crop_size = [16, 16, 16]
        config.data.teacher_resize = [28, 28]
        config.data.batch_size = 1
        config.data.num_workers = 0
        config.trainer = {
            "accelerator": "cpu",
            "devices": 1,
            "fast_dev_run": True,
        }
        train_loader, val_loader = build_synthetic_dataloaders(config)
    else:
        module_name, separator, function_name = args.data_factory.partition(":")
        if not separator or not module_name or not function_name:
            parser.error("--data-factory requires MODULE:FUNCTION")
        factory = getattr(import_module(module_name), function_name)
        train_loader, val_loader = factory(config)

    teacher, student = build_model(config)
    trainer = PretrainTrainer(config, student, teacher, load_reference=not args.smoke_test)
    trainer_options = config.trainer.to_dict()
    if args.smoke_test:
        runner = pl.Trainer(**trainer_options)
    else:
        run_logger = CSVLogger(get_results_path(), name=config.data.dataset_name)
        runner = pl.Trainer(
            default_root_dir=get_results_path(),
            callbacks=[
                ModelCheckpoint(
                    dirpath=Path(run_logger.log_dir) / "checkpoints",
                    filename="step={step}-val_loss={val/loss:.3f}",
                    monitor="val/loss",
                    auto_insert_metric_name=False,
                    save_top_k=-1,
                    save_last=True,
                    save_weights_only=True,
                ),
                LearningRateMonitor(logging_interval="step"),
            ],
            logger=run_logger,
            **trainer_options,
        )
    runner.fit(trainer, train_dataloaders=train_loader, val_dataloaders=val_loader)


if __name__ == "__main__":
    main()
