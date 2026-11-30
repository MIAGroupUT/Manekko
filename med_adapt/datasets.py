import torch
from torch.utils.data import DataLoader, Dataset


class SyntheticVolumeDataset(Dataset):
    def __init__(self, crop_size, length, seed):
        self.crop_size = tuple(crop_size)
        self.length = length
        self.seed = seed

    def __len__(self):
        return self.length

    def __getitem__(self, index):
        generator = torch.Generator().manual_seed(self.seed + index)
        return {"image": torch.rand((1, *self.crop_size), generator=generator)}


def build_synthetic_dataloaders(config):
    batch_size = config.data.batch_size
    train = SyntheticVolumeDataset(config.data.crop_size, batch_size, config.seed)
    val = SyntheticVolumeDataset(config.data.crop_size, batch_size, config.seed + batch_size)
    return (
        DataLoader(train, batch_size=batch_size, num_workers=config.data.num_workers),
        DataLoader(val, batch_size=batch_size, num_workers=config.data.num_workers),
    )
