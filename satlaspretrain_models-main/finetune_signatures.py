import io
import os
import torch
import rasterio
import zipfile
import requests
import torch.nn
import torchvision
from torch.utils.data import Dataset, DataLoader

import torchvision.transforms.functional as TF
import torch.nn.functional as F
from PIL import Image
import numpy as np

import satlaspretrain_models

import random
import matplotlib.pyplot as plt

#CUDA_LAUNCH_BLOCKING=1

class SegmentationDataset(Dataset):
    def __init__(self, image_dir, label_dir, transform=None):
        self.image_dir = image_dir
        self.label_dir = label_dir
        self.transform = transform
        self.images = [img for img in os.listdir(image_dir) if img.endswith('.tif')]

    def __len__(self):
        return len(self.images)

    def __getitem__(self, idx):
        img_name = self.images[idx]
        img_path = os.path.join(self.image_dir, img_name)
        label_path = os.path.join(self.label_dir, img_name)

        # Load image
        with rasterio.open(img_path) as src:
            image = src.read([1, 2, 3])  # Read RGB bands
        
        # Normalize image to [0, 1] range
        image = image.astype(np.float32) / 255.0
        
        # Convert to PyTorch tensor and rearrange dimensions
        image = torch.from_numpy(image).float()

        # Load label
        with rasterio.open(label_path) as src:
            label = src.read(1)  # Read the first band for label
        label = torch.from_numpy(label).long()

        if self.transform:
            image = self.transform(image)

        return image, label

train_dataset = SegmentationDataset(image_dir='/bask/projects/v/vjgo8416-demoland/satellite_demoland/data/images/england/224_train_images_norm', label_dir='/bask/projects/v/vjgo8416-demoland/satellite_demoland/data/images/england/224_train_labels')
val_dataset = SegmentationDataset(image_dir='/bask/projects/v/vjgo8416-demoland/satellite_demoland/data/images/england/224_val_images_norm', label_dir='/bask/projects/v/vjgo8416-demoland/satellite_demoland/data/images/england/224_val_labels')

# Experiment arguments.
device = torch.device('cuda')
num_epochs = 10
criterion = torch.nn.CrossEntropyLoss()
val_step = 10  # evaluate every val_step epochs

save_path = 'weights/'  # where to save model weights
os.makedirs(save_path, exist_ok=True)

# Initialize the train and validation datasets.
#train_dataset = Dataset('EuroSAT_RGB/')
#val_dataset = Dataset('EuroSAT_RGB/', val=True)

# Dataloaders.
train_dataloader = DataLoader(
    train_dataset,
    batch_size=16,
    shuffle=True,
    num_workers=0
)
val_dataloader = DataLoader(
    val_dataset,
    batch_size=16,
    shuffle=False,
    num_workers=0
)

# Initialize a pretrained model, using the SatlasPretrain single-image Swin-v2-Base Sentinel-2 image model weights
# with a classification head with num_categories=10, since EuroSAT has 10 classes.
weights_manager = satlaspretrain_models.Weights()
model = weights_manager.get_pretrained_model("Sentinel2_SwinB_SI_RGB", fpn=True, head=satlaspretrain_models.Head.SEGMENT, 
                                                num_categories=14, device='cuda')
model = model.to(device)


optimizer = torch.optim.Adam(model.parameters(), lr=0.001)

# Training loop.
for epoch in range(num_epochs):
    print("Starting Epoch...", epoch)

    for data, target in train_dataloader:
        print(data.shape)
        print(target.shape)
        data = data.to(device)
        target = target.to(device)

        output, loss = model(data, target)
        print("Train Loss = ", loss)

        loss.backward()
        optimizer.step()
        optimizer.zero_grad()
        torch.cuda.empty_cache()
        break

    # Validation.
    if epoch % val_step == 0:
        model.eval()

        for val_data, val_target in val_dataloader:
            val_data = val_data.to(device)
            val_target = val_target.to(device)

            val_output, val_loss = model(val_data, val_target)

            val_accuracy = (val_output.argmax(dim=1) == val_target).float().mean().item()
            print("Validation accuracy = ", val_accuracy)
            torch.cuda.empty_cache()

        # Save the model checkpoint at the end of each epoch.
        torch.save(model.state_dict(), save_path + str(epoch) + '_model_weights.pth')
        