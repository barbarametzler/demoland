import argparse
import geopandas as gpd
import pandas as pd
import numpy as np
import glob
from sklearn.preprocessing import LabelEncoder
from tqdm import tqdm
import dask.bag as dbag
import pandas as pd
import rasterio
from rasterio.plot import show
from shapely.geometry import box
import sys
import matplotlib.pyplot as plt

sys.path.insert(1, '/bask/projects/v/vjgo8416-demoland/satellite_demoland/code')
import tools_sat_ss as tools

def main():
    parser = argparse.ArgumentParser(description="Process satellite images.")
    parser.add_argument("--size", type=int, default=20, help="Size of the subset.")
    parser.add_argument("--mask", type=bool, default=True, help="Apply mask or not.")
    parser.add_argument("--vrt_file", type=str, required=True, help="Path to VRT file.")
    parser.add_argument("--folder", type=str, required=True, help="Path to folder.")
    args = parser.parse_args()

    size = args.size
    mask = args.mask
    vrt_file = args.vrt_file
    folder = args.folder

    specs = {
        'chip_size': 25,
        'bands': [1, 2, 3],
        'mosaic_p': vrt_file,
        'folder': folder,
        'normalize': True,
        'normalization_ranges': [(350, 1600), (500, 1600), (600, 1800)]
    }

    grid_25 = gpd.read_file('/bask/homes/f/fedu7800/vjgo8416-demoland/satellite_demoland/data/vectors/25_25_grid_clipped.geojson')
    gpkg = '/bask/homes/f/fedu7800/vjgo8416-demoland/satellite_demoland/data/vectors/spatial_signatures_GB_clean.gpkg'
    ss_gdf = gpd.read_file(gpkg, layer='spatial_signatures_GB_clean')
    ss_gdf = ss_gdf[ss_gdf['type'] != 'outlier']

    urbanity_classes = [
        'Local urbanity', 'Regional urbanity', 'Metropolitan urbanity', 
        'Concentrated urbanity', 'Hyper concentrated urbanity'
    ]

    def replace_with_urbanity(signature_type):
        return 'Urbanity' if signature_type in urbanity_classes else signature_type

    ss_gdf['type_clean'] = ss_gdf['type'].apply(replace_with_urbanity)
    le = LabelEncoder()
    ss_gdf['type_clean_encode'] = le.fit_transform(ss_gdf['type_clean'])

    overlap_25 = gpd.sjoin(ss_gdf, grid_25, how='inner', predicate='contains')
    sel = grid_25[grid_25['id'].isin(overlap_25['id_right'])]

    # Calculate centroids with safer .loc indexing
    centroids = [(int(geom.centroid.x), int(geom.centroid.y)) for geom in sel.geometry]
    sel.loc[:, 'X'], sel.loc[:, 'Y'] = zip(*centroids)

    process_data(specs, sel, ss_gdf)


def process_data(specs, sel, ss_gdf):
    sel_records = sel.to_dict(orient="records")
    bag = dbag.from_sequence(sel_records, npartitions=16)

    def process_record(record, ss_gdf, specs):
        try:
            row_gdf = gpd.GeoDataFrame([record], columns=sel.columns, crs=sel.crs)
            sel_25_row = gpd.sjoin(ss_gdf, row_gdf, how='inner', predicate='contains')
            tools.spilled_bag_of_chips(sel_25_row, specs, npartitions=1)
        except Exception as e:
            return f"Error processing record {record['id']}: {e}"

    bag.map(lambda record: process_record(record, ss_gdf, specs)).compute()

if __name__ == "__main__":
    main()

