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
# from tensorboardX import SummaryWriter

ImageFile.LOAD_TRUNCATED_IMAGES = True

class HPDataset(Dataset):
    def __init__(self, dataframe, image_dir, transform=None):
        self.dataframe = dataframe
        self.image_dir = image_dir
        self.transform = transform

    def __len__(self):
        return len(self.dataframe)

    def __getitem__(self, idx):
        img_name = os.path.join(self.image_dir, self.dataframe.iloc[idx, 0])
        image = Image.open(img_name).convert('RGB')
        label = self.dataframe.iloc[idx, 2]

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
    
    
def save_checkpoint(state, filename="/bask/projects/v/vjgo8416-demoland/satellite_demoland/data/checkpoints/best_checkpoint_HP.pth.tar"):
    print("=> Saving checkpoint")
    torch.save(state, filename)
    

class RegressionHead(nn.Module):
    def __init__(self, in_channels):
        super(RegressionHead, self).__init__()
        self.global_avg_pool = nn.AdaptiveAvgPool2d(1)
        self.fc = nn.Sequential(
            nn.Flatten(),
            nn.Linear(in_channels, 1)
        )
        
    def forward(self, x):
        x = self.global_avg_pool(x)
        x = self.fc(x)
        return x

class Sentinel2RegressionModel(nn.Module):
    def __init__(self, backbone, feature_channels=128):
        super(Sentinel2RegressionModel, self).__init__()
        self.backbone = backbone
        self.regression_head = RegressionHead(feature_channels)
        
    def forward(self, x):
        # Get the feature maps from the backbone
        feature_maps = self.backbone(x)
        
        # Use the highest resolution feature map for regression
        highest_res_feature_map = feature_maps[0]
        
        # Pass it through the regression head
        output = self.regression_head(highest_res_feature_map)
        return output
        
        
        
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
# Define image transformations
transform = transforms.Compose([
    transforms.Resize((256, 256)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
])


## DATA PREP
dat = pd.read_csv('/bask/projects/v/vjgo8416-demoland/satellite_demoland/data/vectors/outcomes_filenames.csv', index_col='hex_id')

val = pd.read_csv('/bask/projects/v/vjgo8416-demoland/satellite_demoland/data/vectors/test_dataframe.csv', index_col='hex_id')
val_id = val.index


mask = dat.house_price_index.notna()
dat['hp'] = np.log(dat.house_price_index[mask])
data_df = dat.copy()

train_df = data_df.drop(index=val_id)
val_df = data_df.loc[val_id]

# Create datasets and dataloaders
image_dir = '/bask/projects/v/vjgo8416-demoland/satellite_demoland/data/images/england/tiles/unmasked_fin'
train_dataset = HPDataset(train_df, image_dir, transform=transform)
val_dataset = HPDataset(val_df, image_dir, transform=transform)

train_loader = DataLoader(train_dataset, batch_size=64, shuffle=True, num_workers=4, pin_memory=True)
val_loader = DataLoader(val_dataset, batch_size=64, shuffle=False, num_workers=4, pin_memory=True)


# Initialize a pretrained model, using the SatlasPretrain single-image Swin-v2-Base Sentinel-2 image model weights
weights_manager = satlaspretrain_models.Weights()
backbone = weights_manager.get_pretrained_model("Sentinel2_SwinB_SI_RGB", fpn=True, device=device)
model = Sentinel2RegressionModel(backbone)

# Loss function and optimizer
criterion = nn.MSELoss()
optimizer = optim.Adam(model.parameters(), lr=1e-4)

# Training loop
num_epochs = 10
for epoch in range(num_epochs):
    model.train()
    running_loss = 0.0
    for images, labels in train_loader:
        optimizer.zero_grad()
        
        outputs = model(images)
        loss = criterion(outputs, labels.unsqueeze(1).float())
        
        loss.backward()
        optimizer.step()
        
        running_loss += loss.item() * images.size(0)
    
    epoch_loss = running_loss / len(train_loader.dataset)
    print(f'Epoch [{epoch+1}/{num_epochs}], Loss: {epoch_loss:.4f}')

    # Validation step
    model.eval()
    val_loss = 0.0
    with torch.no_grad():
        for images, labels in val_loader:
            outputs = model(images)
            loss = criterion(outputs, labels.unsqueeze(1).float())
            val_loss += loss.item() * images.size(0)
    
    val_loss /= len(val_loader.dataset)
    print(f'Validation Loss: {val_loss:.4f}')
    
    # Save checkpoint
    save_checkpoint({
        'epoch': epoch + 1,
        'state_dict': model.state_dict(),
        'optimizer': optimizer.state_dict(),
    })
    
    
    
    '''
    save_checkpoint(state, filename="/bask/projects/v/vjgo8416-demoland/satellite_demoland/data/checkpoints/best_checkpoint.pth.tar"):
    print("=> Saving checkpoint")
    torch.save(state, filename)


# Define image transformations
transform = transforms.Compose([
    transforms.Resize((256, 256)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
])


# Experiment arguments.
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
num_epochs = 20
criterion = torch.nn.MSELoss()
val_step = 1  # evaluate every val_step epochs

save_path = '/bask/projects/v/vjgo8416-demoland/satellite_demoland/data/weights'  # where to save model weights
os.makedirs(save_path, exist_ok=True)

# Initialize tensorboard writer
writer = SummaryWriter('/bask/projects/v/vjgo8416-demoland/satellite_demoland/logs')


## DATA PREP
dat = pd.read_csv('/bask/projects/v/vjgo8416-demoland/satellite_demoland/data/vectors/outcomes_filenames.csv', index_col='hex_id')

val = pd.read_csv('/bask/projects/v/vjgo8416-demoland/satellite_demoland/data/vectors/test_dataframe.csv', index_col='hex_id')
val_id = val.index

data_df = dat.copy()
train_df = data_df.drop(index=val_id)
val_df = data_df.loc[val_id]

# Create datasets and dataloaders
image_dir = '/bask/projects/v/vjgo8416-demoland/satellite_demoland/data/images/england/tiles/unmasked_fin'
train_dataset = AirQualityDataset(train_df, image_dir, transform=transform)
val_dataset = AirQualityDataset(val_df, image_dir, transform=transform)

train_dataloader = DataLoader(train_dataset, batch_size=64, shuffle=True, num_workers=4, pin_memory=True)
val_dataloader = DataLoader(val_dataset, batch_size=64, shuffle=False, num_workers=4, pin_memory=True)

# Initialize a pretrained model, using the SatlasPretrain single-image Swin-v2-Base Sentinel-2 image model weights
weights_manager = satlaspretrain_models.Weights()
model = weights_manager.get_pretrained_model("Sentinel2_SwinB_SI_RGB", fpn=True, num_categories=1, head=satlaspretrain_models.Head.REGRESSION, device=device)

# Use DataParallel to use multiple GPUs
if torch.cuda.device_count() > 1:
    print(f"Using {torch.cuda.device_count()} GPUs")
    model = nn.DataParallel(model)
model = model.to(device)

# Optimizer
optimizer = torch.optim.Adam(model.parameters(), lr=0.0001)
criterion = torch.nn.MSELoss()

best_val_loss = float("inf")

for epoch in range(num_epochs):
    print(f"Starting Epoch {epoch}...")
    model.train()  # Ensure the model is in training mode

    train_losses = []
    for data, target in train_dataloader:
        data = data.to(device)
        target = target.to(device).float().view(-1, 1)  # Ensure target is of the correct shape and type

        output, loss = model(data, target)
        train_losses.append(loss.item())

        loss.backward()
        optimizer.step()
        optimizer.zero_grad()

    mean_train_loss = np.mean(train_losses)
    writer.add_scalar('Loss/train', mean_train_loss, epoch)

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

                val_output, val_loss = model(val_data, val_target)
                val_losses.append(val_loss.item())

'''