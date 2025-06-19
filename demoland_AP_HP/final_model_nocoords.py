import os
import geopandas as gpd
import numpy as np
import pandas as pd
import h3
from libpysal import graph
import xgboost as xgb
from sklearn.model_selection import GridSearchCV
from sklearn.metrics import mean_squared_error, r2_score
import json
import pickle
import argparse
from shapely.geometry import Point

def load_data_old():
    data = gpd.read_parquet("/bask/projects/v/vjgo8416-demoland/satellite_demoland/data/vectors/grid_complete.parquet")
    embeddings = pd.read_csv("/bask/projects/v/vjgo8416-demoland/satellite_demoland/embeddings/embeddings_england_pool_summask.csv")

    unm_df = pd.read_csv('/bask/projects/v/vjgo8416-demoland/satellite_demoland/data/masked_fin_list.csv', usecols=['file'])

    unm_df['filename'] = unm_df['file'].str.split('/').str[-1]
    unm_df['x'] = unm_df['filename'].str.split('_').str[0]
    unm_df['y'] = unm_df['filename'].str.split('_').str[1].str.replace('.tif', '')
    
    unmask_emb = embeddings.iloc[:,1:]
    unmask_emb['filename'] = unm_df['filename'].values
    geometry_un = [Point(xy) for xy in zip(unm_df['x'], unm_df['y'])]
    gdf_unma = gpd.GeoDataFrame(unm_df, geometry=geometry_un)
    gdf_unma.crs = 'epsg:27700'
    
    joined_gdf_unma = gpd.sjoin(data, gdf_unma, how="left", predicate="contains")
    joined_gdf_unma['hex_id'] = joined_gdf_unma.index
    
    return joined_gdf_unma, unmask_emb

def load_data():
    data = gpd.read_parquet("/bask/projects/v/vjgo8416-demoland/satellite_demoland/data/vectors/grid_complete.parquet")    
    embeddings = pd.read_csv("/bask/homes/f/fedu7800/vjgo8416-demoland/satellite_demoland/data/embeddings_england_pool_unmasked.csv")
    unmask_emb = embeddings.iloc[:,1:]
    unmask_emb['filename'] = unmask_emb['file_name'].str.split('/').str[-1]
    unmask_emb['x'] = unmask_emb['filename'].str.split('_').str[0]
    unmask_emb['y'] = unmask_emb['filename'].str.split('_').str[1].str.replace('.tif', '')

    geometry_un = [Point(xy) for xy in zip(unmask_emb['x'], unmask_emb['y'])]
    gdf_unma = gpd.GeoDataFrame(unmask_emb, geometry=geometry_un)
    gdf_unma.crs = 'epsg:27700'
    
    joined_gdf_unma = gpd.sjoin(data, gdf_unma, how="left", predicate="contains")
    joined_gdf_unma['hex_id'] = joined_gdf_unma.index
    
    return joined_gdf_unma, unmask_emb


def prepare_data(joined_gdf_unma, target, model_type, include_l3_coords=False):
    
    if model_type == 'a':
        gdf = joined_gdf_unma.iloc[:, 3:58]
        #gdf[['x', 'y']] = joined_gdf_unma[['x', 'y']].astype(float)
        gdf[target] = joined_gdf_unma[target].values
    
    elif model_type == 'b':
        gdf = joined_gdf_unma.iloc[:, 60:-5]
        #gdf[['x', 'y']] = joined_gdf_unma[['x', 'y']].astype(float)
        gdf[target] = joined_gdf_unma[target].values
    
    else:  # model_type == 'c'
        gdf_a = joined_gdf_unma.iloc[:, 3:58]
        gdf_b = joined_gdf_unma.iloc[:, 60:-5]
        
        gdf = joined_gdf_unma[gdf_a.columns.tolist() + gdf_b.columns.tolist()]
        #gdf[['x', 'y']] = joined_gdf_unma[['x', 'y']].astype(float)
        gdf[target] = joined_gdf_unma[target].values
        
    gdf.columns = gdf.columns.str.translate("".maketrans({"[":"{", "]":"}","<":"^"}))    
    exvars = gdf.columns.drop([target])
    
    if target == 'house_price_index':
        gdf = gdf[gdf[target] > 0].copy()
        gdf[target] = np.log(gdf[target])
    
    if include_l3_coords:
        parent_l3 = gdf.index.to_series().apply(lambda x: h3.h3_to_parent(x, 3))
        l3_coords = parent_l3.apply(lambda x: h3.h3_to_geo(x))
        gdf['l3_lat'] = l3_coords.apply(lambda x: x[0])
        gdf['l3_lon'] = l3_coords.apply(lambda x: x[1])
        exvars = exvars.append(pd.Index(['l3_lat', 'l3_lon']))
        
    exvars = exvars.intersection(gdf.columns)
        
    return gdf, exvars

    
def prepare_data_old(joined_gdf_unma, unmask_emb, target, model_type, include_l3_coords=False):
    if model_type == 'a':
        joined_gdf_unma[['x', 'y']] = joined_gdf_unma[['x', 'y']].astype(float)
        drop_columns = ['index_right', 'house_price_index' if target == 'air_quality_index' else 'air_quality_index', 
                        'geometry', 'file', 'filename', 'hex_id', 'signature_type', 'x', 'y']
        gdff = joined_gdf_unma.columns.drop(drop_columns)
        gdf = joined_gdf_unma[gdff]
        gdf[target] = joined_gdf_unma[target].values
        
    elif model_type == 'b':
        unmasked_gdf_all = pd.merge(joined_gdf_unma, unmask_emb, on='filename', how='right')
        gdf = unmasked_gdf_all.iloc[:, 65:]
        gdf.index = unmasked_gdf_all['hex_id']
        #gdf[['x', 'y']] = unmasked_gdf_all[['x', 'y']].astype(float)
        gdf[target] = joined_gdf_unma[target].values
        
    else:  # model_type == 'c'
        unmasked_gdf_all = pd.merge(joined_gdf_unma, unmask_emb, on='filename', how='right')
        gdff = unmasked_gdf_all.columns.drop(['index_right', 'air_quality_index' if target == 'house_price_index' else 'house_price_index', 
                                              'geometry', 'signature_type', 'file', 'filename', 'hex_id', 'x', 'y'])
        gdf = unmasked_gdf_all[gdff]
        gdf[target] = unmasked_gdf_all[target].values
        
    gdf.columns = gdf.columns.str.translate("".maketrans({"[":"{", "]":"}","<":"^"}))
    #gdf[target] = joined_gdf_unma[target] if model_type == 'a' else unmasked_gdf_all[target]
    #gdf[target] = joined_gdf_unma[target] if model_type == 'b' else unmasked_gdf_all[target]
    
    exvars = gdf.columns.drop([target])
    
    gdf.index = joined_gdf_unma['hex_id'] if model_type == 'a' else unmasked_gdf_all['hex_id']
    
    if target == 'house_price_index':
        gdf = gdf[gdf[target] > 0].copy()
        gdf[target] = np.log(gdf[target])
    
    if include_l3_coords:
        parent_l3 = gdf.index.to_series().apply(lambda x: h3.h3_to_parent(x, 3))
        l3_coords = parent_l3.apply(lambda x: h3.h3_to_geo(x))
        gdf['l3_lat'] = l3_coords.apply(lambda x: x[0])
        gdf['l3_lon'] = l3_coords.apply(lambda x: x[1])
        exvars = exvars.append(pd.Index(['l3_lat', 'l3_lon']))  # Correct way to append to Index
    
    # Ensure exvars only includes columns that are actually in gdf
    exvars = exvars.intersection(gdf.columns)
        
    return gdf, exvars

def create_fold_masks(data):
    parent_l6 = data.index.to_series().apply(lambda x: h3.h3_to_parent(x, 6))
    unique_l6 = parent_l6.unique()
    cv_ids = np.tile(np.arange(5), unique_l6.shape[0] // 5 + 1)[:unique_l6.shape[0]]
    rng = np.random.default_rng(0)
    rng.shuffle(cv_ids)
    
    fold_masks = {}
    for i in range(5):
        fold_masks[i] = parent_l6.isin(unique_l6[cv_ids == i])
    return fold_masks

def subset_graph(g, ids):
    masked_adj = g.adjacency[ids]
    filtered_adj = masked_adj[masked_adj.index.get_level_values("neighbor").isin(ids)]
    return graph.Graph.from_arrays(*_resolve_islands(
        filtered_adj.index.get_level_values("focal"),
        filtered_adj.index.get_level_values("neighbor"),
        ids,
        filtered_adj.values,
    ))

def _resolve_islands(heads, tails, ids, weights):
    islands = ids.difference(heads) 
    if islands.shape != (0,):
        heads = np.hstack((heads, islands))
        tails = np.hstack((tails, islands))
        weights = np.hstack((weights, np.zeros_like(islands, dtype=int)))
    
    adjacency = pd.Series(weights, index=pd.MultiIndex.from_arrays([heads, tails]))
    adjacency = adjacency.reindex(ids, level=0).reindex(ids, level=1)
    return (
        adjacency.index.get_level_values(0),
        adjacency.index.get_level_values(1),
        adjacency.values,
    )


def run_final_model(data, exvars, target, fold_masks, model_type, include_l3_coords=False):

    data_folder = '/bask/projects/v/vjgo8416-demoland/satellite_demoland/data/weights'
    output_folder = '/bask/projects/v/vjgo8416-demoland/satellite_demoland/data/final_models'
    os.makedirs(output_folder, exist_ok=True)

    matrix = graph.read_parquet(f"{data_folder}/h3/grid_adjacency_binary.parquet")

    parameters = {
        "n_estimators": [100, 300, 500],
        "max_depth": [3, 5, 7],
        "learning_rate": [0.01, 0.05, 0.1]
    }

    results = {}
    all_predictions = pd.DataFrame(index=data.index)

    for fold in range(5):
        print(f"Processing fold {fold}")
        test_weights = subset_graph(matrix, data.index[fold_masks[fold]]).transform("r")
        train_weights = subset_graph(matrix, data.index[~fold_masks[fold]]).transform("r")
        
        test_lags = []
        train_lags = []
        for var in exvars:
            test_lags.append(test_weights.lag(data.loc[fold_masks[fold]][var]))
            train_lags.append(train_weights.lag(data.loc[~fold_masks[fold]][var]))
        test_lags = pd.DataFrame(np.vstack(test_lags).T, index=data.index[fold_masks[fold]], columns=exvars + "_lag_binary")
        train_lags = pd.DataFrame(np.vstack(train_lags).T, index=data.index[~fold_masks[fold]], columns=exvars + "_lag_binary")
        
        regressor = xgb.XGBRegressor(
            objective='reg:squarederror',
            tree_method='hist',
            device='cuda',
            random_state=0
        )
        
        search = GridSearchCV(regressor, parameters, cv=5, verbose=1, n_jobs=-1)
        search.fit(
            pd.concat([data.loc[~fold_masks[fold], exvars], train_lags], axis=1),
            data[target][~fold_masks[fold]]
        )
        
        best = search.best_estimator_
        pred = best.predict(
            pd.concat([data.loc[fold_masks[fold], exvars], test_lags], axis=1)
        )
        
        results[fold] = {
            "best_params": search.best_params_,
            "mean_squared_error": mean_squared_error(data[target][fold_masks[fold]], pred),
            "r2": r2_score(data[target][fold_masks[fold]], pred)
        }
        
        all_predictions.loc[fold_masks[fold], 'predictions'] = pred
        
        # Save the model for this fold
        with open(f"{output_folder}/{model_type}_{target}_model_fold{fold}_nogeo.pkl", "wb") as f:
            pickle.dump(best, f)

    # Save overall results
    with open(f"{output_folder}/{model_type}_{target}_results_nogeo.json", "w") as f:
        json.dump(results, f)

    # Save all predictions
    all_predictions.to_csv(f"{output_folder}/{model_type}_{target}_predictions_nogeo.csv")

    return results, all_predictions


def main():
    parser = argparse.ArgumentParser(description="Run final model with best hyperparameters.")
    parser.add_argument("model_type", choices=["a", "b", "c"], help="Model type: 'a', 'b', or 'c'")
    parser.add_argument("target", choices=["house", "air"], help="Target variable: 'house' for house prices or 'air' for air quality")
    parser.add_argument("--include_l3_coords", action="store_true", help="Include H3 level 3 coordinates")
    args = parser.parse_args()

    target_var = "house_price_index" if args.target == "house" else "air_quality_index"
    
    joined_gdf_unma, unmask_emb = load_data()
    data, exvars = prepare_data(joined_gdf_unma, target_var, args.model_type, args.include_l3_coords)
    
    print(data.columns.to_list())
    
    fold_masks = create_fold_masks(data)
    results, predictions = run_final_model(data, exvars, target_var, fold_masks, args.model_type, args.include_l3_coords)
    
    print("Final Results:", results)
    print("Predictions shape:", predictions.shape)

if __name__ == "__main__":
    main()