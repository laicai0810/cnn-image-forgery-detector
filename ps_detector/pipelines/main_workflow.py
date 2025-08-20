# ps_detector/pipelines/main_workflow.py
import os
import json
import pandas as pd
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from sklearn.model_selection import train_test_split
from tqdm import tqdm
import itertools
from sklearn.metrics import f1_score, recall_score, precision_score
import numpy as np

from .. import config
from ..model.architecture import PSDetectorCNNPyTorch
from ..model.dataset import PSImagePatchDataset
from ..evaluation.metrics import evaluate_predictions_detailed
from ..aggregation import strategies


def train_model(train_loader, val_loader, device):
    """Handles the model training loop."""
    model = PSDetectorCNNPyTorch().to(device)
    optimizer = optim.Adam(model.parameters(), lr=config.LEARNING_RATE)

    # Calculate class weights for handling imbalance
    # This should be calculated on the training set image counts, not patches
    # For simplicity, we'll assume a 1:1 ratio for now, but this can be improved.
    criterion = nn.BCEWithLogitsLoss()

    best_val_loss = float('inf')
    print("\n--- Starting Model Training ---")
    for epoch in range(config.EPOCHS):
        model.train()
        running_loss = 0.0
        train_pbar = tqdm(train_loader, desc=f"Epoch {epoch + 1}/{config.EPOCHS} [Train]")

        for inputs_tuple, labels in train_pbar:
            optimizer.zero_grad()
            outputs = model(*inputs_tuple)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()
            running_loss += loss.item() * inputs_tuple[0].size(0)
            train_pbar.set_postfix(loss=loss.item())

        epoch_loss = running_loss / len(train_loader.dataset)
        print(f"Epoch {epoch + 1} Train Loss: {epoch_loss:.4f}")

        # Validation loop
        if val_loader:
            model.eval()
            val_loss = 0.0
            with torch.no_grad():
                for inputs_tuple, labels in val_loader:
                    outputs = model(*inputs_tuple)
                    loss = criterion(outputs, labels)
                    val_loss += loss.item() * inputs_tuple[0].size(0)

            epoch_val_loss = val_loss / len(val_loader.dataset)
            print(f"Epoch {epoch + 1} Validation Loss: {epoch_val_loss:.4f}")

            if epoch_val_loss < best_val_loss:
                best_val_loss = epoch_val_loss
                torch.save(model.state_dict(), config.MODEL_SAVE_PATH)
                print(f"  -> Model saved to {config.MODEL_SAVE_PATH}")

    print("--- Model Training Finished ---")
    return model


def run_hyperparameter_search(model, device, df_search):
    """Performs grid search to find the best aggregation strategy parameters."""
    print("\n--- Running Hyperparameter Search for Aggregation Strategies ---")

    # 1. Get all patch probabilities for the search dataset
    patch_probs_list = []
    true_labels = []

    dataset = PSImagePatchDataset(df_search, device, is_train=False)
    # This part needs optimization: group patches by image
    # For now, a simplified (slower) approach:
    image_to_patches = {}
    for i in range(len(dataset.patch_map)):
        df_idx, _, _ = dataset.patch_map[i]
        img_id = df_search.iloc[df_idx][config.COL_ID]
        if img_id not in image_to_patches:
            image_to_patches[img_id] = {'indices': [], 'label': df_search.iloc[df_idx][config.COL_LABEL]}
        image_to_patches[img_id]['indices'].append(i)

    model.eval()
    with torch.no_grad():
        for img_id, data in tqdm(image_to_patches.items(), desc="Getting patch probs for search"):
            patches_data = [dataset[i][0] for i in data['indices']]
            if not patches_data: continue

            # Batch predictions for efficiency
            num_streams = sum(
                [config.USE_RGB_STREAM, config.USE_ELA_STREAM, config.USE_NOISE_STREAM, config.USE_HIGHPASS_STREAM,
                 config.USE_DCT_STREAM, config.USE_TEXTURE_STREAM])
            batched_inputs = [torch.stack([p[s] for p in patches_data]) for s in range(num_streams)]

            outputs = model(*batched_inputs)
            probs = torch.sigmoid(outputs).cpu().numpy().flatten()
            patch_probs_list.append(probs)
            true_labels.append(data['label'])

    y_true_np = np.array(true_labels).astype(int)

    # 2. Run Grid Search for each strategy
    all_best_params = {}
    strategy_map = {
        "log_odds": strategies.strategy_log_odds,
        "geom_mean": strategies.strategy_geom_mean,
        "abnormal_focus": strategies.strategy_abnormal_focus
    }

    for name, func in strategy_map.items():
        param_grid = config.STRATEGY_PARAM_GRIDS[name]
        param_names = list(param_grid.keys())
        param_values = list(param_grid.values())

        best_metric_results = {metric: {'score': -1, 'params': {}} for metric in config.SEARCH_OPTIMIZATION_METRICS}

        for combo in tqdm(itertools.product(*param_values), desc=f"Searching {name}",
                          total=len(list(itertools.product(*param_values)))):
            current_params = dict(zip(param_names, combo))
            preds = [func(probs, **current_params)[0] for probs in patch_probs_list]

            for metric in config.SEARCH_OPTIMIZATION_METRICS:
                score = 0
                if metric == 'f1_ps':
                    score = f1_score(y_true_np, preds, pos_label=1, zero_division=0)
                elif metric == 'recall_ps':
                    score = recall_score(y_true_np, preds, pos_label=1, zero_division=0)
                elif metric == 'precision_ps':
                    score = precision_score(y_true_np, preds, pos_label=1, zero_division=0)

                if score > best_metric_results[metric]['score']:
                    best_metric_results[metric]['score'] = score
                    best_metric_results[metric]['params'] = current_params

        all_best_params[name] = best_metric_results

    # Search for ensemble strategy is more complex and omitted for brevity here,
    # but would follow a similar pattern, using the results of the base strategies.

    with open(config.BEST_PARAMS_FILE, 'w') as f:
        json.dump(all_best_params, f, indent=4)
    print(f"--- Hyperparameter Search Finished. Best params saved to {config.BEST_PARAMS_FILE} ---")
    return all_best_params


def run_main_workflow():
    """The main pipeline for the PS detection system."""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    # 1. Load Data
    df_full = pd.read_csv(config.INPUT_CSV_PATH)
    df_train, df_val = train_test_split(df_full, test_size=config.VALIDATION_SPLIT, random_state=42,
                                        stratify=df_full[config.COL_LABEL])

    # 2. Train or Load Model
    if not config.LOAD_EXISTING_MODEL or not os.path.exists(config.MODEL_SAVE_PATH):
        train_dataset = PSImagePatchDataset(df_train, device, is_train=True)
        val_dataset = PSImagePatchDataset(df_val, device, is_train=False)
        train_loader = DataLoader(train_dataset, batch_size=config.BATCH_SIZE, shuffle=True)
        val_loader = DataLoader(val_dataset, batch_size=config.BATCH_SIZE, shuffle=False)
        model = train_model(train_loader, val_loader, device)
    else:
        print(f"Loading existing model from {config.MODEL_SAVE_PATH}")
        model = PSDetectorCNNPyTorch()
        model.load_state_dict(torch.load(config.MODEL_SAVE_PATH, map_location=device))
        model.to(device)

    # 3. Hyperparameter Search
    if config.RUN_HYPERPARAMETER_SEARCH:
        df_search = df_val  # Use validation set for search
        if config.SEARCH_SAMPLE_SIZE and config.SEARCH_SAMPLE_SIZE < len(df_val):
            df_search = df_val.sample(n=config.SEARCH_SAMPLE_SIZE, random_state=42)
        best_params = run_hyperparameter_search(model, device, df_search)
    else:
        with open(config.BEST_PARAMS_FILE, 'r') as f:
            best_params = json.load(f)

    # 4. Final Evaluation
    print("\n--- Final Evaluation on Validation Set ---")
    # This part would be similar to the search data prep, getting patch probs for df_val
    # and then applying each strategy with its best found parameters to generate final reports.
    # This is omitted for brevity but would call evaluate_predictions_detailed for each strategy.
