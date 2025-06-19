import os
import glob
import numpy as np
import geopandas as gpd
import pandas as pd

import torch
import torch.nn as nn
from torch import optim
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms, models
from torchvision.ops import FeaturePyramidNetwork

from PIL import Image
from sklearn.model_selection import train_test_split
from sklearn.metrics import explained_variance_score

import collections
from shapely.geometry import Point
from PIL import Image

import satlaspretrain_models

from PIL import ImageFile
from torch.utils.tensorboard import SummaryWriter
#from tensorboardX import SummaryWriter

ImageFile.LOAD_TRUNCATED_IMAGES = True


class AirQualityDataset(Dataset):
    def __init__(self, dataframe, image_dir, transform=None):
        self.dataframe = dataframe
        self.image_dir = image_dir
        self.transform = transform

    def __len__(self):
        return len(self.dataframe)

    def __getitem__(self, idx):
        img_name = os.path.join(self.image_dir, self.dataframe.iloc[idx, 0])
        image = Image.open(img_name).convert('RGB')
        label = self.dataframe.iloc[idx, 1]

        if self.transform:
            image = self.transform(image)

        return image, label


def calculate_r2(predictions, targets):
    ss_res = torch.sum((targets - predictions) ** 2)
    ss_tot = torch.sum((targets - torch.mean(targets)) ** 2)
    r2 = 1 - (ss_res / ss_tot)
    return r2.item()


def calculate_explained_variance(predictions, targets):
    return explained_variance_score(targets.cpu().numpy(), predictions.cpu().numpy())


def save_checkpoint(state, filename="/bask/projects/v/vjgo8416-demoland/satellite_demoland/data/checkpoints/best_checkpoint.pth.tar"):
    print("=> Saving checkpoint")
    torch.save(state, filename)


def load_checkpoint(filename, model, optimizer):
    print("=> Loading checkpoint")
    checkpoint = torch.load(filename)
    model.load_state_dict(checkpoint['model_state_dict'])
    optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
    epoch = checkpoint['epoch']
    best_val_loss = checkpoint['best_val_loss']
    return model, optimizer, epoch, best_val_loss


# Define image transformations
transform = transforms.Compose([
    transforms.Resize((256, 256)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
])

# Prepare dataset and dataloaders
dataframe = pd.read_csv('/bask/projects/v/vjgo8416-demoland/satellite_demoland/data/2018trainMergedSample.csv')
train_df, val_df = train_test_split(dataframe, test_size=0.2)
train_dataset = AirQualityDataset(train_df, '/bask/projects/v/vjgo8416-demoland/satellite_demoland/data/images', transform)
val_dataset = AirQualityDataset(val_df, '/bask/projects/v/vjgo8416-demoland/satellite_demoland/data/images', transform)

train_dataloader = DataLoader(train_dataset, batch_size=32, shuffle=True)
val_dataloader = DataLoader(val_dataset, batch_size=32, shuffle=False)

# Define model
model = models.resnet18(pretrained=True)
num_ftrs = model.fc.in_features
model.fc = nn.Linear(num_ftrs, 1)  # Assuming a regression task

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model = model.to(device)

# Define loss function and optimizer
criterion = nn.MSELoss()
optimizer = optim.Adam(model.parameters(), lr=0.001)

# Load checkpoint if exists
checkpoint_path = "/bask/projects/v/vjgo8416-demoland/satellite_demoland/data/checkpoints/best_checkpoint.pth.tar"
if os.path.exists(checkpoint_path):
    model, optimizer, start_epoch, best_val_loss = load_checkpoint(checkpoint_path, model, optimizer)
else:
    start_epoch = 0
    best_val_loss = float('inf')

# Training loop
num_epochs = 25
val_step = 1  # How often to validate
for epoch in range(start_epoch, num_epochs):
    model.train()
    running_loss = 0.0
    for inputs, labels in train_dataloader:
        inputs = inputs.to(device)
        labels = labels.to(device).float().view(-1, 1)  # Ensure labels are of the correct shape and type

        optimizer.zero_grad()
        outputs = model(inputs)
        loss = criterion(outputs, labels)
        loss.backward()
        optimizer.step()
        running_loss += loss.item() * inputs.size(0)

    epoch_loss = running_loss / len(train_dataloader.dataset)
    print(f"Epoch {epoch}/{num_epochs - 1}, Loss: {epoch_loss:.4f}")

    # Validation
    if epoch % val_step == 0:
        model.eval()
        val_losses = []
        val_mae = []
        val_explained_variance = []
        val_r2_scores = []

        with torch.no_grad():
            for val_data, val_target in val_dataloader:
                val_data = val_data.to(device)
                val_target = val_target.to(device).float().view(-1, 1)  # Ensure target is of the correct shape and type

                val_output = model(val_data)
                val_loss = criterion(val_output, val_target)
                val_losses.append(val_loss.item())

                # Calculate Mean Absolute Error (MAE)
                mae = torch.abs(val_output - val_target).mean().item()
                val_mae.append(mae)

                # Calculate Explained Variance
                explained_variance = calculate_explained_variance(val_output, val_target)
                val_explained_variance.append(explained_variance)
                
                # Calculate R²
                r2 = calculate_r2(val_output, val_target)
                val_r2_scores.append(r2)

        mean_val_loss = np.mean(val_losses)
        mean_val_mae = np.mean(val_mae)
        mean_val_explained_variance = np.mean(val_explained_variance)
        mean_val_r2 = np.mean(val_r2_scores)

        print(f"Epoch {epoch} - Validation Loss: {mean_val_loss:.4f}, Validation MAE: {mean_val_mae:.4f}, "
              f"Explained Variance: {mean_val_explained_variance:.4f}, R²: {mean_val_r2:.4f}")

        # Save the checkpoint if the validation loss is the best we've seen so far
        if mean_val_loss < best_val_loss:
            best_val_loss = mean_val_loss
            checkpoint = {
                'epoch': epoch,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'best_val_loss': best_val_loss
            }
            save_checkpoint(checkpoint)
