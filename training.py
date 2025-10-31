"""
Training Script for Go Player Identification
Trains both LightGBM and CatBoost models with feature engineering.
"""

import argparse
import numpy as np
import pickle
import os
from pathlib import Path

from src.data_loader import GoDataLoader
from src.feature_engineering import GoFeatureExtractor
from src.model_lgbm import LightGBMPlayerMatcher
from src.model_catboost import CatBoostPlayerMatcher


def extract_features(players, extractor):
    """Extract features for all players."""
    features = []
    player_ids = []

    print(f"Extracting features for {len(players)} players...")
    for i, player_data in enumerate(players):
        feat = extractor.extract_player_features(player_data)
        features.append(feat)
        player_ids.append(player_data['player_id'])

        if (i + 1) % 20 == 0:
            print(f"Extracted features for {i + 1}/{len(players)} players")

    return np.array(features), player_ids


def train_lightgbm(args):
    """Train LightGBM model."""
    print("\n" + "="*50)
    print("Training LightGBM Model")
    print("="*50 + "\n")

    # Load data
    data_loader = GoDataLoader(dataset_dir=args.dataset_dir)
    train_players = data_loader.load_training_data(max_players=args.max_players)

    # Extract features
    extractor = GoFeatureExtractor()
    train_features, train_ids = extract_features(train_players, extractor)

    print(f"\nFeature shape: {train_features.shape}")
    print(f"Number of features: {train_features.shape[1]}")

    # Save feature extractor
    os.makedirs('models', exist_ok=True)
    with open('models/feature_extractor.pkl', 'wb') as f:
        pickle.dump(extractor, f)
    print("Feature extractor saved to models/feature_extractor.pkl")

    # Save training features for later use
    np.save('models/train_features.npy', train_features)
    np.save('models/train_ids.npy', train_ids)
    print("Training features saved")

    # Create pairwise training data
    matcher = LightGBMPlayerMatcher()
    X_train, y_train = matcher.create_pairwise_training_data(
        train_features,
        train_ids,
        negative_ratio=args.negative_ratio
    )

    # Split for validation
    val_split = int(len(X_train) * 0.1)
    indices = np.random.permutation(len(X_train))
    val_indices = indices[:val_split]
    train_indices = indices[val_split:]

    X_train_split = X_train[train_indices]
    y_train_split = y_train[train_indices]
    X_val = X_train[val_indices]
    y_val = y_train[val_indices]

    print(f"\nTraining set: {len(X_train_split)} pairs")
    print(f"Validation set: {len(X_val)} pairs")

    # Train model
    matcher.train(X_train_split, y_train_split, X_val, y_val)

    # Save model
    matcher.save_model('models/lightgbm_model.txt')
    print("\nLightGBM model saved to models/lightgbm_model.txt")


def train_catboost(args):
    """Train CatBoost model."""
    print("\n" + "="*50)
    print("Training CatBoost Model")
    print("="*50 + "\n")

    # Load data
    data_loader = GoDataLoader(dataset_dir=args.dataset_dir)
    train_players = data_loader.load_training_data(max_players=args.max_players)

    # Extract features
    if os.path.exists('models/feature_extractor.pkl'):
        print("Loading existing feature extractor...")
        with open('models/feature_extractor.pkl', 'rb') as f:
            extractor = pickle.load(f)
    else:
        extractor = GoFeatureExtractor()

    train_features, train_ids = extract_features(train_players, extractor)

    print(f"\nFeature shape: {train_features.shape}")
    print(f"Number of features: {train_features.shape[1]}")

    # Save feature extractor if not already saved
    if not os.path.exists('models/feature_extractor.pkl'):
        os.makedirs('models', exist_ok=True)
        with open('models/feature_extractor.pkl', 'wb') as f:
            pickle.dump(extractor, f)
        print("Feature extractor saved to models/feature_extractor.pkl")

    # Save training features for later use
    np.save('models/train_features_catboost.npy', train_features)
    np.save('models/train_ids_catboost.npy', train_ids)
    print("Training features saved")

    # Create pairwise training data
    matcher = CatBoostPlayerMatcher()
    X_train, y_train = matcher.create_pairwise_training_data(
        train_features,
        train_ids,
        negative_ratio=args.negative_ratio
    )

    # Split for validation
    val_split = int(len(X_train) * 0.1)
    indices = np.random.permutation(len(X_train))
    val_indices = indices[:val_split]
    train_indices = indices[val_split:]

    X_train_split = X_train[train_indices]
    y_train_split = y_train[train_indices]
    X_val = X_train[val_indices]
    y_val = y_train[val_indices]

    print(f"\nTraining set: {len(X_train_split)} pairs")
    print(f"Validation set: {len(X_val)} pairs")

    # Train model
    matcher.train(X_train_split, y_train_split, X_val, y_val)

    # Save model
    matcher.save_model('models/catboost_model.cbm')
    print("\nCatBoost model saved to models/catboost_model.cbm")


def main():
    parser = argparse.ArgumentParser(description='Train Go Player Identification Models')
    parser.add_argument('--model', type=str, required=True, default='lightgbm', choices=['lightgbm', 'catboost', 'both'],
                       help='Which model to train')
    parser.add_argument('--dataset-dir', type=str, default='dataset',
                       help='Path to dataset directory')
    parser.add_argument('--max-players', type=int, default=None,
                       help='Maximum number of players to load (for debugging)')
    parser.add_argument('--negative-ratio', type=int, default=3,
                       help='Ratio of negative to positive pairs')
    parser.add_argument('--seed', type=int, default=42,
                       help='Random seed')

    args = parser.parse_args()

    # Set random seed
    np.random.seed(args.seed)

    # Train specified model(s)
    if args.model == 'lightgbm':
        train_lightgbm(args)
    elif args.model == 'catboost':
        train_catboost(args)
    elif args.model == 'both':
        train_lightgbm(args)
        train_catboost(args)

    print("\n" + "="*50)
    print("Training completed!")
    print("="*50)


if __name__ == '__main__':
    main()
