import os
import sys
import geopandas as gpd
import rasterio
from rasterio.features import rasterize
from shapely.geometry import box
import cupy as cp  # GPU-accelerated library similar to NumPy
from sklearn.preprocessing import LabelEncoder
import fiona
from dask import delayed, compute
from multiprocessing import cpu_count

# Paths
satellite_dir = '/bask/homes/f/fedu7800/vjgo8416-demoland/satellite_demoland/data/images/england/224_tiles_notnorm/'
output_label_dir = '/bask/homes/f/fedu7800/vjgo8416-demoland/satellite_demoland/data/images/england/224_labels/'
vector_file = '/bask/homes/f/fedu7800/vjgo8416-demoland/satellite_demoland/data/vectors/224_grid_england_clipped.geojson'
#raster_grid_gdf = gpd.read_file('/bask/homes/f/fedu7800/vjgo8416demoland/satellite_demoland/data/vectors/224_raster_grid.geojson')
raster_grid_gdf = gpd.read_file('/bask/homes/f/fedu7800/vjgo8416-demoland/satellite_demoland/data/vectors/224_filenames.geojson')

# Ensure the output directory exists
os.makedirs(output_label_dir, exist_ok=True)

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

ss_joined = gpd.sjoin(ss_gdf, raster_grid_gdf, how="inner", predicate="intersects")

# Function to rasterize vector data to match a satellite image tile
def rasterize_tile(tile_path, geodf, output_label_path):
    with rasterio.open(tile_path) as src:
        transform = src.transform
        out_shape = (src.height, src.width)
        bounds = src.bounds
        geom = box(bounds.left, bounds.bottom, bounds.right, bounds.top)
        
        # Using spatial indexing for faster intersection
        cropped_index = geodf.sindex.query(geom, predicate='intersects')
        if len(cropped_index) == 0:
            # If no labels intersect the tile, save an empty mask
            label_array = cp.zeros(out_shape, dtype=cp.uint8)
        else:
            cropped_geodf = geodf.iloc[cropped_index]
            # Rasterize the cropped geodataframe
            label_array = rasterize(
                ((geom, value) for geom, value in zip(cropped_geodf.geometry, cropped_geodf['type_clean_encode'])),
                out_shape=out_shape,
                transform=transform,
                fill=999  # Background class
                # dtype='uint8'
            )
        
        # Convert label_array back to NumPy before saving
        label_array = cp.asnumpy(label_array)

        # Save the label raster
        with rasterio.open(
            output_label_path,
            'w',
            driver='GTiff',
            height=label_array.shape[0],
            width=label_array.shape[1],
            count=1,
            dtype=label_array.dtype,
            crs=src.crs,
            transform=src.transform,
        ) as dst:
            dst.write(label_array, 1)

# Function to process all tiles using Dask
def process_tiles_with_dask(satellite_dir, output_label_dir, geodf, npartitions=36):
    # Create a Dask delayed task for each tile
    tasks = []
    for tile_filename in os.listdir(satellite_dir):
        tile_path = os.path.join(satellite_dir, tile_filename)
        output_label_path = os.path.join(output_label_dir, tile_filename)
        task = delayed(rasterize_tile)(tile_path, geodf, output_label_path)
        tasks.append(task)
    
    # Compute the tasks in parallel using Dask
    with ProgressBar():
        compute(*tasks)

# Load the spatial index
ss_gdf.sindex

# Determine number of partitions based on available CPU cores
npartitions = min(len(ss_joined['tile_path'].unique()), cpu_count())
print(npartitions)

process_tiles_with_dask(ss_joined, npartitions=npartitions)