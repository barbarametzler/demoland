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

        # Get the dimensions of the image (C, H, W)
        _, height, width = image.size()

        # Convert the label to a tensor and expand it to match the image dimensions
        label_tensor = torch.tensor(label).float().unsqueeze(0).expand(height, width)

        return image, label_tensor


def calculate_r2(predictions, targets):
    ss_res = torch.sum((targets - predictions) ** 2)
    ss_tot = torch.sum((targets - torch.mean(targets)) ** 2)
    r2 = 1 - (ss_res / ss_tot)
    return r2.item()


def calculate_explained_variance(predictions, targets):
    return explained_variance_score(targets.cpu().numpy(), predictions.cpu().numpy())


def save_checkpoint(state, filename="/bask/projects/v/vjgo8416-demoland/satellite_demoland/data/checkpoints/checkpoint_regress.pth.tar"):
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
model = weights_manager.get_pretrained_model("Sentinel2_SwinB_SI_RGB", fpn=True, num_categories=1, head=satlaspretrain_models.Head.REGRESS, device=device)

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

        writer.add_scalar('Loss/val', mean_val_loss, epoch)
        writer.add_scalar('MAE/val', mean_val_mae, epoch)
        writer.add_scalar('ExplainedVariance/val', mean_val_explained_variance, epoch)
        writer.add_scalar('R2/val', mean_val_r2, epoch)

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

writer.close()



'''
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

def calculate_r2(output, target):
    ss_res = torch.sum((target - output) ** 2)
    ss_tot = torch.sum((target - torch.mean(target)) ** 2)
    r2 = 1 - ss_res / ss_tot
    return r2.item()

def save_checkpoint(state, filename="/bask/projects/v/vjgo8416-demoland/satellite_demoland/data/checkpoints/test_checkpoint.pth.tar"):
    print("=> Saving checkpoint")
    torch.save(state, filename)
    
    
# Define image transformations
transform = transforms.Compose([
    transforms.Resize((256, 256)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
])


# Experiment arguments.
device = torch.device('cuda')
num_epochs = 20
criterion = torch.nn.MSELoss() 
val_step = 1  # evaluate every val_step epochs

save_path = '/bask/projects/v/vjgo8416-demoland/satellite_demoland/data/weights'  # where to save model weights
os.makedirs(save_path, exist_ok=True)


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

train_dataloader = DataLoader(train_dataset, batch_size=64, shuffle=True)
val_dataloader = DataLoader(val_dataset, batch_size=64, shuffle=False)

# Initialize a pretrained model, using the SatlasPretrain single-image Swin-v2-Base Sentinel-2 image model weights
# with a classification head with num_categories=10, since EuroSAT has 10 classes.
weights_manager = satlaspretrain_models.Weights()
model = weights_manager.get_pretrained_model("Sentinel2_SwinB_SI_RGB", fpn=True,num_categories=1, head=satlaspretrain_models.Head.REGRESSION, device='cuda')
model = model.to(device)

# Optimizer
optimizer = torch.optim.Adam(model.parameters(), lr=0.0001)
criterion = torch.nn.MSELoss() 

num_epochs = 10
best_val_loss = float("inf")

for epoch in range(num_epochs):
    print("Starting Epoch...", epoch)
    model.train()  # Ensure the model is in training mode

    for data, target in train_dataloader:
        data = data.to(device)
        target = target.to(device).float().view(-1, 1)  # Ensure target is of the correct shape and type

        output, loss = model(data, target)
        print("Train Loss =", loss.item())

        loss.backward()
        optimizer.step()
        optimizer.zero_grad()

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

'''

