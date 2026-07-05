# models/dataset/dataloader.py

from torch.utils.data import DataLoader
from torchvision import transforms
from .msp60k_dataset import MSP60kDataset


def get_dataloader(root_dir, split, batch_size, num_workers=4):
    
    transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(
            mean=[0.48145466, 0.4578275, 0.40821073],   # CLIP mean
            std=[0.26862954, 0.26130258, 0.27577711],   # CLIP std
        ),
    ])

    dataset = MSP60kDataset(
        root_dir=root_dir,
        split=split,
        transform=transform,
    )

    loader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=(split == "train"),
        num_workers=num_workers,
        pin_memory=True,
    )

    return loader