import os
import geopandas as gpd
import pandas as pd
import torch
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms, models
from PIL import Image
from sklearn.model_selection import train_test_split
from torch import nn, optim
from tqdm import tqdm

import satlaspretrain_models

# Experiment arguments.
device = torch.device('cuda')
num_epochs = 20
criterion = torch.nn.MSELoss() 
val_step = 1  # evaluate every val_step epochs

save_path = 'weights/'  # where to save model weights
os.makedirs(save_path, exist_ok=True)


