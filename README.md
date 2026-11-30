# Manekko

**Training Small but Foundational 3D Medical Models by Mimicking Natural Vision Model Features**

Puru Vaish, Michael Baumgartner, Tobias Heimann, Jelmer M. Wolterink, and Christoph Brune

[Paper](https://arxiv.org/abs/2611.37538) · [Hugging Face model collection](https://huggingface.co/collections/Tenbatsu2424/manekko-3d-volume-features-6afec9043062848ccb05469c)

Manekko learns 3D volume representations from a frozen 2D natural-image encoder. It combines patch features and global-to-local affinities from axial, coronal, and sagittal slices. The affinity map identifies foreground locations for estimating feature normalization statistics. A 3D student then regresses the normalized patch features and the fused affinities. The two models share an architecture and are pretrained separately on brain MRI and multi-anatomy CT.

![Manekko pretraining diagram showing tri-plane reference extraction, foreground normalization, and the patch and affinity objectives](assets/manekko-method.png)

## Models

| Model      | Pretraining data                    | Model card                                                                     |
|------------|-------------------------------------|--------------------------------------------------------------------------------|
| OM-Manekko | OpenMind, 113,880 brain MRI volumes | [Manekko_OpenMind](https://huggingface.co/Tenbatsu2424/Manekko_OpenMind)       |
| PC-Manekko | PanCancerCT, 21,802 CT volumes      | [Manekko_PanCancerCT](https://huggingface.co/Tenbatsu2424/Manekko_PanCancerCT) |

Both models use a Primus-S encoder with 12 blocks, 6 attention heads, 384 feature channels, 68.4 million encoder parameters, and an effective patch size of 8 × 8 × 8. The local training implementation uses `ManekkoEncoder` and the `manekko_encoder_small()` factory. The Hugging Face package exposes the encoder as `ManekkoModel`.

### Extract volume features

Use Python 3.12 and install the inference dependencies from this checkout.

```bash
python -m pip install -e '.[inference]'
```

The example loads OM-Manekko. Set `model_id` to `Tenbatsu2424/Manekko_PanCancerCT` to use PC-Manekko.

```python
import numpy as np
import torch
from transformers import AutoModel

model_id = "Tenbatsu2424/Manekko_OpenMind"
model = AutoModel.from_pretrained(model_id, trust_remote_code=True).eval()

volume = np.load("preprocessed_volume.npy", allow_pickle=False)  # [D, H, W]
x = torch.from_numpy(volume).float()[None, None]  # [B, 1, D, H, W]

with torch.inference_mode():
    features = model.forward_features(x)

global_features = features["latent"]        # [B, 384]
spatial_features = features["patch_latent"]  # [B, 384, D/8, H/8, W/8]
patch_tokens = features["patch_tokens"]      # [B, (D/8)*(H/8)*(W/8), 384]
```

Supply a preprocessed, single-channel floating-point volume. Each spatial dimension must be divisible by 8, with at least two patches overall. Rectangular inputs are supported. The model preserves the supplied axis order and leaves resizing and intensity normalization to the caller. The global token is suitable for volume-level probes. The spatial grid preserves patch locations for dense tasks.

## Segmentation results

Mean foreground Dice similarity coefficient (DSC, %) over 15 validation datasets. The frozen setting trains a UNETR decoder while keeping the encoder fixed. Full fine-tuning updates the entire model. Both settings use 150 epochs and the same nnU-Net preprocessing and splits. The dataset-level results are in Table 2. [Paper](https://arxiv.org/html/2611.37538v1#S4)

| Method | Frozen encoder | Full fine-tuning |
| --- | ---: | ---: |
| Random initialization | 49.7 | 64.8 |
| Slice reference | 60.1 | 57.9 |
| Tri-plane reference | 62.7 | 61.6 |
| PC-Manekko | 66.3 | 71.9 |
| **OM-Manekko** | **68.0** | **73.1** |
| MAE | 62.6 | 69.0 |
| SimMIM | 59.9 | 67.8 |
| 3DINO | 60.6 | 55.8 |
| nnFoundation | 66.5 | 72.6 |

## Installation

Use Python 3.12. For GPU pretraining, install the PyTorch build appropriate for your CUDA environment first.

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -e '.[dev]'
make lint
make smoke
```

`make lint` checks Python 3.12 style, and `make format` applies it. `make smoke` runs one CPU training step and one validation step using deterministic synthetic volumes and a randomly initialized reference. It exercises the loss and data interface without requiring data or weights.

### Configure local paths

From the Manekko checkout, copy [`.env.example`](.env.example) and edit `.env` to point to your directories. To use the example's relative paths, run the commands from the checkout root. Use absolute paths if you run commands from another directory.

```bash
cp .env.example .env
```

| Variable | Used for |
| --- | --- |
| `MED_ADAPT_MODELS` | NeCo reference weights for pretraining and Manekko encoder weights for segmentation |
| `MED_ADAPT_RESULTS` | Pretraining CSV logs and Lightning checkpoints |
| `nnUNet_raw` | Raw nnU-Net datasets with `dataset.json`, `imagesTr/`, and `labelsTr/` |
| `nnUNet_preprocessed` | Preprocessed data and plans created by nnU-Net |
| `nnUNet_results` | nnU-Net segmentation checkpoints and validation outputs |

Manekko's Python code reads `.env`. For commands that use these variables in the shell, including nnU-Net commands, export them in each new terminal after editing the file.

```bash
set -a
. ./.env
set +a
```

## Pretraining on your volumes

### Prepare the reference encoder

Download the DINOv2-R ViT-S/14 teacher from NeCo's release. The Manekko loader expects the encoder state dict. This example exports the parameters used by the local reference architecture, then checks that they load strictly. [NeCo teacher checkpoint](https://huggingface.co/FunAILab/NeCo/blob/main/vit-small/dinov2-architectures/neco_on_dinov2r_vit14_teacher.ckpt)

```bash
curl --fail --location \
  'https://huggingface.co/FunAILab/NeCo/resolve/main/vit-small/dinov2-architectures/neco_on_dinov2r_vit14_teacher.ckpt' \
  --output neco_on_dinov2r_vit14_teacher.ckpt

python - <<'PYTHON'
import os
from pathlib import Path

import torch

from med_adapt.models import vitv2_small

reference = vitv2_small(img_size=518, patch_size=14, in_chans=3)
state = torch.load(
    "neco_on_dinov2r_vit14_teacher.ckpt", map_location="cpu", weights_only=True
)
state = state.get("state_dict", state)
encoder_weights = {key: state[key] for key in reference.state_dict()}
reference.load_state_dict(encoder_weights)

output = Path(os.environ["MED_ADAPT_MODELS"]) / "small/neco/encoder_teacher.ckpt"
output.parent.mkdir(parents=True, exist_ok=True)
torch.save(encoder_weights, output)
PYTHON
```

Both presets load that path by default. To use a compatible encoder checkpoint elsewhere, set `pretrained.checkpoint` in the JSON to its absolute path.

### Provide training and validation data

The release includes the pretraining strategy, configurations, and a [synthetic dataset](med_adapt/datasets.py). Implement a data factory for your own dataset. It takes the parsed config and returns a pair of PyTorch data loaders. Each loader must yield a dictionary with an `image` tensor shaped `[B, 1, D, H, W]`. The trainer reads only `image`.

```python
# my_data.py
import os
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader


def build_dataloaders(config):
    root = Path(os.environ["VOLUME_CROPS"])
    loaders = []
    for split in ("train", "val"):
        files = sorted((root / split).glob("*.npy"))
        if not files:
            raise ValueError(f"No volumes found in {root / split}")
        samples = [
            {"image": torch.from_numpy(np.load(path, allow_pickle=False)).float()[None]}
            for path in files
        ]
        loaders.append(
            DataLoader(
                samples,
                batch_size=config.data.batch_size,
                num_workers=config.data.num_workers,
                shuffle=split == "train",
            )
        )
    return tuple(loaders)
```

This small example loads prepared crops into memory. For full pretraining, use a lazy `Dataset` with disjoint training and validation splits. Return single-channel, intensity-normalized crops with consistent anatomical axes and the size specified by `data.crop_size`. The paper uses 192 × 192 × 192 crops and applies random resized cropping, flips, axis permutations, and 90° rotations during training. The [spatial transforms](med_adapt/augs/custom.py) can operate on the same sample dictionaries. Apply them before collation so the teacher and student receive the same geometry. For CT, use the anatomy-specific clipping and standardization from the paper supplement. The trainer handles the separate unit-range and ImageNet normalization for the reference. [Paper](https://arxiv.org/abs/2611.37538)

Save the loader example as `my_data.py` in the checkout root. Put the prepared `.npy` crops under separate `train/` and `val/` subdirectories of `VOLUME_CROPS`. Store each crop as a three-dimensional array. The loader adds the channel dimension.

```bash
export VOLUME_CROPS=/path/to/preprocessed/crops
python train.py --config configs/ddp_0_om.json --data-factory my_data:build_dataloaders
# For CT, use configs/ddp_0_pc.json.
```

The [OpenMind](configs/ddp_0_om.json) and [PanCancerCT](configs/ddp_0_pc.json) presets use 30,000 AdamW steps, mixed bfloat16 precision, 4 volumes per GPU, and 2 gradient accumulation steps. Eight GPUs give an effective batch size of 64. Adjust `trainer.devices`, `data.batch_size`, and `trainer.accumulate_grad_batches` for your hardware. The 192³ input and 8³ patch stride give a 24³ patch grid, so the ViT-S/14 reference reads each slice at 336 × 336. The [pretraining module](med_adapt/trainer/pretrain.py) implements tri-plane target extraction, foreground running normalization, and the two regression losses. Lightning writes CSV metrics and checkpoints under `$MED_ADAPT_RESULTS`. Its checkpoint contains the student weights under `state_dict` with the prefix `model.`.

## Segmentation with nnU-Net

Install Manekko and upstream nnU-Net in the same Python environment. For OM-Manekko and PC-Manekko, copy just [`manekko_trainers.py`](nnunetv2/training/nnUNetTrainer/vit3d/manekko_trainers.py) into an external trainer directory and point nnU-Net at it. The other files under `vit3d` are baseline trainers. [nnU-Net trainer discovery](https://github.com/MIC-DKFZ/nnUNet/blob/v2.8.1/nnunetv2/utilities/find_objects.py)

```bash
python -m pip install -e '.[segmentation]'
mkdir -p "$nnUNet_raw" "$nnUNet_preprocessed" "$nnUNet_results"
mkdir -p "$nnUNet_results/manekko_trainers"
cp nnunetv2/training/nnUNetTrainer/vit3d/manekko_trainers.py "$nnUNet_results/manekko_trainers/"
export nnUNet_extTrainer="$nnUNet_results/manekko_trainers"
```

Download `model.safetensors` from the matching model repo and save it in `$MED_ADAPT_MODELS` with the filename below. For example, to download OM-Manekko:

```bash
mkdir -p "$MED_ADAPT_MODELS"
curl --fail --location \
  'https://huggingface.co/Tenbatsu2424/Manekko_OpenMind/resolve/main/model.safetensors' \
  --output "$MED_ADAPT_MODELS/om-manekko.safetensors"
```

| Model | Local encoder filename | Frozen encoder trainer | Full fine-tuning trainer |
| --- | --- | --- | --- |
| OM-Manekko | `om-manekko.safetensors` | `OMManekkoDecOnlyTrainer` | `OMManekkoFullTrainer` |
| PC-Manekko | `pc-manekko.safetensors` | `PCManekkoDecOnlyTrainer` | `PCManekkoFullTrainer` |

Once the dataset is in nnU-Net format, plan and preprocess it. Check that the `3d_fullres` patch size is divisible by 8 along all three axes before training. Replace `DATASET_ID` with your dataset ID and `0` with the desired fold. The trainer attaches a UNETR decoder. Keep `nnUNet_extTrainer` set when running prediction with the trained model. [nnU-Net documentation](https://github.com/MIC-DKFZ/nnUNet)

```bash
nnUNetv2_plan_and_preprocess -d DATASET_ID --verify_dataset_integrity
nnUNetv2_train DATASET_ID 3d_fullres 0 -tr OMManekkoDecOnlyTrainer
```

## Citation

Citation metadata is available in [`CITATION.cff`](CITATION.cff).

```bibtex
@article{vaish2026manekko,
  title   = {Manekko: Training Small but Foundational 3D Medical Models by Mimicking Natural Vision Model Features},
  author  = {Vaish, Puru and Baumgartner, Michael and Heimann, Tobias and Wolterink, Jelmer M. and Brune, Christoph},
  journal = {arXiv preprint arXiv:2611.37538},
  year    = {2026},
  doi     = {10.48550/arXiv.2611.37538}
}
```
