import argparse
import geopandas as gpd
import pandas as pd
import numpy as np
import glob
from sklearn.preprocessing import LabelEncoder
from tqdm import tqdm  # Import tqdm for progress tracking
import dask.bag as dbag
import pandas as pd
import rasterio
from rasterio.plot import show
from shapely.geometry import box
import sys
import os
import tools_sat_ss as tools
import pyarrow.parquet as pq

# Use Dask if available
import dask_geopandas as dgpd


# Argument parsing setup
parser = argparse.ArgumentParser(description="Process satellite images.")
parser.add_argument("--size", type=int, default=20, help="Size of the subset.")
parser.add_argument("--mask", type=bool, default=True, help="Apply mask or not.")
parser.add_argument("--vrt_file", type=str, required=True, help="Path to VRT file.")
parser.add_argument("--folder", type=str, required=True, help="Path to folder.")
args = parser.parse_args()


# Load grid and spatial signatures
grid_25 = gpd.read_file('/bask/homes/f/fedu7800/vjgo8416-demoland/satellite_demoland/data/vectors/25_25_grid_clipped.geojson')
gpkg = '/bask/homes/f/fedu7800/vjgo8416-demoland/satellite_demoland/data/vectors/spatial_signatures_GB_clean.gpkg'
ss_gdf = gpd.read_file(gpkg, layer='spatial_signatures_GB_clean')
ss_gdf = ss_gdf[ss_gdf['type'] != 'outlier']

# Define urbanity classes and clean 'type' column
urbanity_classes = ['Local urbanity', 'Regional urbanity', 'Metropolitan urbanity', 'Concentrated urbanity', 'Hyper concentrated urbanity']
ss_gdf['type_clean'] = ss_gdf['type'].apply(lambda x: 'Urbanity' if x in urbanity_classes else x)
le = LabelEncoder()
ss_gdf['type_clean_encode'] = le.fit_transform(ss_gdf['type_clean'])


# Convert to Dask GeoDataFrames
ss_gdf = dgpd.from_geopandas(ss_gdf[['geometry', 'type_clean']], npartitions=4)
grid_25 = dgpd.from_geopandas(grid_25[['geometry', 'id']], npartitions=4)

# First spatial join
overlap_25 = dgpd.sjoin(ss_gdf, grid_25, how='inner', predicate='contains').compute()
sel = grid_25[grid_25['id'].isin(overlap_25['id_right'])]

# Calculate centroids in chunks and persist the results
chunk_size = 10000
centroids = []
for i in tqdm(range(0, len(sel), chunk_size), desc="Calculating integer centroids", unit="chunk"):
    chunk = sel.geometry.iloc[i:i + chunk_size]
    centroids.extend(calculate_centroids_chunk(chunk))

sel['X'], sel['Y'] = zip(*centroids)

# Second spatial join with Dask
sel_25 = dgpd.sjoin(ss_gdf, sel, how='inner', predicate='contains').compute()
sel_25 = sel_25[['X', 'Y', 'type_clean', 'geometry']]

print('Completed sel_25')


# Splitting `sel_25` into 10 parts and saving as Parquet
num_parts = 20
chunk_size = len(sel_25) // num_parts
output_folder = '/bask/homes/f/fedu7800/vjgo8416-demoland/satellite_demoland/data/vectors/sel_25_chunks'

os.makedirs(output_folder, exist_ok=True)

for i in range(num_parts):
    start_idx = i * chunk_size
    end_idx = (i + 1) * chunk_size if i < num_parts - 1 else len(sel_25)
    chunk = sel_25.iloc[start_idx:end_idx]
    
    # Save each chunk as a Parquet file
    chunk_file = os.path.join(output_folder, f'sel_25_chunk_{i}.parquet')
    chunk.to_parquet(chunk_file, engine='pyarrow')
    print(f"Saved chunk {i + 1} to {chunk_file}")



num_parts = 20
output_folder = '/bask/homes/f/fedu7800/vjgo8416-demoland/satellite_demoland/data/vectors/sel_25_chunks'


# Function to process each saved chunk
def process_chunk(file_path, specs):
    # Read the chunk
    #df = gpd.read_parquet(file_path)
    df = pd.read_parquet(file_path)
    
    # Convert to GeoDataFrame by setting the geometry column
    df = gpd.GeoDataFrame(df, geometry='geometry', crs="EPSG:27700")  # Replace with your CRS if different
    
    # Generate chips for each chunk
    tools.spilled_bag_of_chips(df, specs, npartitions=16)

# Define specs based on argparse arguments
size = args.size
mask = args.mask
vrt_file = args.vrt_file
folder = args.folder

specs = {
    'chip_size': 25,
    'bands': [1, 2, 3],  # RGB
    'mosaic_p': vrt_file,
    'folder': folder,
    'normalize': True,
    'normalization_ranges': [(350, 1600), (500, 1600), (600, 1800)]
}

# Load and process each chunk sequentially
for i in range(num_parts):
    chunk_file = os.path.join(output_folder, f'sel_25_chunk_{i}.parquet')
    print(f"Processing {chunk_file}")
    process_chunk(chunk_file, specs)
