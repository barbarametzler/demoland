import argparse

import geopandas as gpd
import pandas as pd
import numpy as np
import glob
from sklearn.preprocessing import LabelEncoder

from tqdm import tqdm  # Import tqdm for progress tracking
import dask.bag as dbag
import dask.dataframe as dd


import pandas as pd
import rasterio
from rasterio.plot import show
from shapely.geometry import box
import sys

import matplotlib.pyplot as plt

sys.path.insert(1, '/bask/projects/v/vjgo8416-demoland/satellite_demoland/code')

import tools_sat_ss as tools


parser = argparse.ArgumentParser(description="Process satellite images.")
parser.add_argument("--size", type=int, default=20, help="Size of the subset.")
parser.add_argument("--mask", type=bool, default=True, help="Apply mask or not.")
parser.add_argument("--vrt_file", type=str, required=True, help="Path to VRT file.")
parser.add_argument("--folder", type=str, required=True, help="Path to folder.")

args = parser.parse_args()


grid_25 = gpd.read_file('/bask/homes/f/fedu7800/vjgo8416-demoland/satellite_demoland/data/vectors/25_25_grid_clipped.geojson')

# Load vector data
gpkg = '/bask/homes/f/fedu7800/vjgo8416-demoland/satellite_demoland/data/vectors/spatial_signatures_GB_clean.gpkg'
ss_gdf = gpd.read_file(gpkg, layer='spatial_signatures_GB_clean')
# Filter out 'outlier' types
ss_gdf = ss_gdf[ss_gdf['type'] != 'outlier']

# Define urbanity classes
urbanity_classes = [
    'Local urbanity', 'Regional urbanity', 'Metropolitan urbanity', 
    'Concentrated urbanity', 'Hyper concentrated urbanity'
]

# Function to replace urbanity classes with 'Urbanity'
def replace_with_urbanity(signature_type):
    if signature_type in urbanity_classes:
        return 'Urbanity'
    else:
        return signature_type

ss_gdf['type_clean'] = ss_gdf['type'].apply(replace_with_urbanity)

# Encode the 'type_clean' column
le = LabelEncoder()
ss_gdf['type_clean_encode'] = le.fit_transform(ss_gdf['type_clean'])


# Perform spatial join
overlap_25 = gpd.sjoin(
    ss_gdf,  
    grid_25,
    how='inner', 
    predicate='contains'
)

sel = grid_25[grid_25['id'].isin(overlap_25['id_right'])]


# Function to calculate integer centroids for a chunk of geometries
def calculate_centroids_chunk(chunk):
    return [(int(geom.centroid.x), int(geom.centroid.y)) for geom in chunk]

# Define chunk size
chunk_size = 10000  # Adjust as needed
centroids = []

# Progress bar for tracking
for i in tqdm(range(0, len(sel), chunk_size), desc="Calculating integer centroids", unit="chunk"):
    chunk = sel.geometry.iloc[i:i + chunk_size]
    centroids.extend(calculate_centroids_chunk(chunk))

# Assign integer centroids back to the GeoDataFrame
sel['X'], sel['Y'] = zip(*centroids)

print(len(sel))


# Perform spatial join\n",
#sel_25 = gpd.sjoin(ss_gdf, sel, how='inner', predicate='contains')

sel_ddf = dd.from_pandas(sel, npartitions=10)
sel_25_ddf = sel_ddf.map_partitions(lambda chunk: gpd.sjoin(ss_gdf, chunk, how='inner', predicate='contains'))
sel_25_ddf.map_partitions(lambda chunk: tools.spilled_bag_of_chips(chunk, specs, npartitions=1)).compute()


size = args.size
mask = args.mask
vrt_file = args.vrt_file
folder = args.folder

specs = {'chip_size': 25,
             'bands': [1, 2, 3],  # RGB
             'mosaic_p': (
                 vrt_file
             ),
             'folder': (
                 folder
             ),
            'normalize': True,  # Set to True or False depending on whether you want normalization
        'normalization_ranges': [(350, 1600), (500, 1600), (600, 1800)]  # Ranges used for normalization
             }


df = sel_25.copy()
#df['X'] = oc['x'].astype(int)
#df['Y'] = oc['y'].astype(int)

tools.spilled_bag_of_chips(df, specs, npartitions=16)

print('done')
