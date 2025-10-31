"""
Q5.py - Main Inference Script for Go Player Identification

Quick Cosine Similarity Matcher
Directly use extracted features with different normalization and similarity methods.
Loads weights and generates submission.csv for Kaggle.

D13922024, Chung Yao, Ma, ML assignment 2-Q5, 2025-10-31

"""

import argparse
import pickle
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.preprocessing import MinMaxScaler, RobustScaler, StandardScaler

try:
    import lightgbm as lgb
except ImportError:  # pragma: no cover - LightGBM optional for weighting
    lgb = None

from src.data_loader import GoDataLoader
from src.feature_engineering import GoFeatureExtractor


def extract_features(players, extractor):
    """Extract features for all players."""
    features = []
    player_ids = []

    print(f"Extracting features for {len(players)} players...")
    for i, player_data in enumerate(players):
        feat = extractor.extract_player_features(player_data)
        features.append(feat)
        player_ids.append(player_data['player_id'])

        if (i + 1) % 100 == 0:
            print(f"  Progress: {i + 1}/{len(players)}")

    return np.array(features), np.array(player_ids)


def get_feature_weights(feature_dim: int, mode: str) -> Optional[np.ndarray]:
    """Load feature-level weights derived from the trained LightGBM model."""
    if mode == 'none':
        return None

    if mode == 'auto':
        mode = 'gbm_gain'

    if lgb is None:
        print("\n[Info] LightGBM is not available; skipping feature weighting.")
        return None

    model_path = Path('models/lightgbm_model.txt')
    if not model_path.exists():
        return None

    try:
        booster = lgb.Booster(model_file=str(model_path))
        importance = booster.feature_importance(importance_type='gain' if mode == 'gbm_gain' else 'split')
    except Exception as exc:  # pragma: no cover - guard against parsing issues
        print(f"\n[Warning] Failed to load LightGBM feature importances: {exc}")
        return None

    if importance.size == 0:
        return None

    if importance.size < feature_dim:
        # Pad with minimum importance if LightGBM saw fewer features (shouldn't happen, but be safe)
        pad_length = feature_dim - importance.size
        min_importance = importance.min() if importance.size else 0.0
        importance = np.pad(importance, (0, pad_length), constant_values=min_importance)
    elif importance.size > feature_dim:
        importance = importance[:feature_dim]

    importance = importance.astype(np.float32)
    importance = importance / (importance.sum() + 1e-8)
    # Guarantee strictly positive weights for cosine weighting
    importance = np.sqrt(importance + 1e-8)
    return importance


def normalize_features(query_features,
                       candidate_features,
                       method: str = 'standard',
                       fit_scope: str = 'query',
                       reference_features: Optional[np.ndarray] = None):
    """Apply feature normalization according to the selected method and scope."""
    print(f"\nNormalization method: {method} (scope={fit_scope})")

    if method not in {'standard', 'robust', 'minmax', 'l2', 'none'}:
        raise ValueError(f"Unsupported normalization method: {method}")

    if method == 'none':
        return query_features, candidate_features

    if method == 'l2':
        query_norm = query_features / (np.linalg.norm(query_features, axis=1, keepdims=True) + 1e-8)
        candidate_norm = candidate_features / (np.linalg.norm(candidate_features, axis=1, keepdims=True) + 1e-8)
        return query_norm, candidate_norm

    if method == 'standard':
        scaler = StandardScaler()
    elif method == 'robust':
        scaler = RobustScaler(quantile_range=(10.0, 90.0))
    else:
        scaler = MinMaxScaler()

    if fit_scope == 'train' and reference_features is not None:
        fit_data = reference_features
    elif fit_scope == 'all':
        fit_data = np.vstack([query_features, candidate_features])
    else:
        fit_data = query_features

    scaler.fit(fit_data)
    query_norm = scaler.transform(query_features)
    candidate_norm = scaler.transform(candidate_features)
    return query_norm, candidate_norm


def apply_feature_transform(query_features: np.ndarray,
                            candidate_features: np.ndarray,
                            transform: str = 'none',
                            n_components: Optional[int] = None,
                            reference_features: Optional[np.ndarray] = None,
                            random_state: int = 42) -> tuple[np.ndarray, np.ndarray, Optional[np.ndarray]]:
    """Optional feature transform (e.g., PCA whitening) before similarity."""
    if transform == 'none':
        return query_features, candidate_features, reference_features

    if transform not in {'pca', 'pca_whiten'}:
        raise ValueError(f"Unsupported feature transform: {transform}")

    print(f"\nApplying feature transform: {transform}")

    if reference_features is None:
        fit_data = np.vstack([query_features, candidate_features])
        reference_for_transform = None
    else:
        fit_data = reference_features
        reference_for_transform = reference_features

    n_features = fit_data.shape[1]
    if n_components is None or n_components <= 0 or n_components > n_features:
        n_components = n_features

    pca = PCA(n_components=n_components,
              whiten=(transform == 'pca_whiten'),
              random_state=random_state)
    pca.fit(fit_data)

    query_transformed = pca.transform(query_features)
    candidate_transformed = pca.transform(candidate_features)
    reference_transformed = None
    if reference_for_transform is not None:
        reference_transformed = pca.transform(reference_for_transform)

    print(f"  Components: {n_components}")
    print(f"  Explained variance ratio sum: {pca.explained_variance_ratio_.sum():.4f}")

    return query_transformed, candidate_transformed, reference_transformed


def match_by_cosine(query_features,
                    candidate_features,
                    normalize_method: str = 'standard',
                    fit_scope: str = 'query',
                    reference_features: Optional[np.ndarray] = None,
                    feature_weights: Optional[np.ndarray] = None,
                    top_k: int = 1):
    """
    Match using cosine similarity with different normalization methods.

    Args:
        normalize_method: 'standard', 'robust', 'minmax', 'l2', or 'none'
    """
    query_norm, candidate_norm = normalize_features(
        query_features=query_features,
        candidate_features=candidate_features,
        method=normalize_method,
        fit_scope=fit_scope,
        reference_features=reference_features,
    )

    if feature_weights is not None:
        query_norm = query_norm * feature_weights
        candidate_norm = candidate_norm * feature_weights

    # Compute cosine similarity
    similarity = cosine_similarity(query_norm, candidate_norm)

    if top_k <= 0:
        top_k = 1
    top_k = min(top_k, similarity.shape[1])

    # Retrieve top-k matches per query, sorted by similarity
    partition = np.argpartition(-similarity, kth=top_k - 1, axis=1)[:, :top_k]
    top_scores = np.take_along_axis(similarity, partition, axis=1)
    order = np.argsort(-top_scores, axis=1)
    top_indices = np.take_along_axis(partition, order, axis=1)
    top_scores_sorted = np.take_along_axis(top_scores, order, axis=1)

    # Get best matches from top-k list
    predictions = top_indices[:, 0]

    # Statistics
    max_sims = similarity.max(axis=1)
    print(f"Similarity stats: mean={max_sims.mean():.4f}, "
          f"min={max_sims.min():.4f}, max={max_sims.max():.4f}, std={max_sims.std():.4f}")

    return predictions, similarity, top_indices, top_scores_sorted


def load_lightgbm_booster(model_path: Path) -> Optional[lgb.Booster]:
    """Load LightGBM booster if available."""
    if lgb is None:
        print("\n[Warning] LightGBM is not installed; cannot rerank with booster.")
        return None

    if not model_path.exists():
        print(f"\n[Warning] LightGBM model not found at {model_path}; skipping rerank.")
        return None

    try:
        booster = lgb.Booster(model_file=str(model_path))
    except Exception as exc:  # pragma: no cover
        print(f"\n[Warning] Failed to load LightGBM model from {model_path}: {exc}")
        return None

    print(f"Loaded LightGBM model from {model_path} for reranking.")
    return booster


def rerank_with_lightgbm(top_indices: np.ndarray,
                         query_features: np.ndarray,
                         candidate_features: np.ndarray,
                         booster: 'lgb.Booster') -> np.ndarray:
    """Rerank cosine candidates using the LightGBM pairwise model."""
    reranked = []
    total_pairs = 0

    for i, cand_idx_row in enumerate(top_indices):
        seen = set()
        unique_indices = []
        for idx in cand_idx_row:
            idx_int = int(idx)
            if idx_int not in seen:
                unique_indices.append(idx_int)
                seen.add(idx_int)

        cand_idx_arr = np.asarray(unique_indices, dtype=int)
        query_vec = query_features[i]
        candidate_vecs = candidate_features[cand_idx_arr]

        query_tile = np.repeat(query_vec[np.newaxis, :], len(cand_idx_arr), axis=0)
        pair_features = np.concatenate([query_tile, candidate_vecs], axis=1)
        scores = booster.predict(pair_features)
        best_local = np.argmax(scores)
        reranked.append(cand_idx_arr[best_local])
        total_pairs += len(cand_idx_arr)

    print(f"LightGBM rerank evaluated {total_pairs} candidate pairs across {len(top_indices)} queries.")
    return np.array(reranked, dtype=int)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--dataset-dir', type=str, default='dataset')
    parser.add_argument('--normalize', type=str, default='robust',
                       choices=['standard', 'robust', 'minmax', 'l2', 'none'])
    parser.add_argument('--normalization-scope', type=str, default='train',
                        choices=['auto', 'query', 'all', 'train'],
                        help="Dataset used to fit the scaler (query/all/train/auto)")
    parser.add_argument('--feature-transform', type=str, default='pca_whiten',
                        choices=['none', 'pca', 'pca_whiten'],
                        help="Optional latent transform before similarity")
    parser.add_argument('--transform-components', type=int, default=200,
                        help="Number of PCA components (<=0 means keep full dimensionality)")
    parser.add_argument('--feature-weights', type=str, default='auto',
                        choices=['auto', 'none', 'gbm_gain', 'gbm_split'],
                        help="Apply feature-level weights derived from the LightGBM model")
    parser.add_argument('--rerank-topk', type=int, default=0,
                        help="Size of the candidate shortlist for LightGBM reranking (0 to disable)")
    parser.add_argument('--rerank-model', type=str, default='models/lightgbm_model.txt',
                        help="Path to the LightGBM model used for reranking")
    parser.add_argument('--output', type=str, default='submission.csv')
    args = parser.parse_args()

    # Load feature extractor
    print("Loading feature extractor...")
    with open('models/feature_extractor.pkl', 'rb') as f:
        extractor = pickle.load(f)

    # Load data
    print("\nLoading test data...")
    data_loader = GoDataLoader(args.dataset_dir)
    query_players = data_loader.load_test_data('query')
    candidate_players = data_loader.load_test_data('candidate')

    # Extract features
    print("\nExtracting query features...")
    query_features, query_ids = extract_features(query_players, extractor)

    print("\nExtracting candidate features...")
    candidate_features, candidate_ids = extract_features(candidate_players, extractor)

    print(f"\nFeature shapes:")
    print(f"  Query: {query_features.shape}")
    print(f"  Candidate: {candidate_features.shape}")

    raw_query_features = query_features.astype(np.float32, copy=True)
    raw_candidate_features = candidate_features.astype(np.float32, copy=True)

    reference_features = None
    scope = args.normalization_scope
    train_features = None
    train_feat_path = Path('models/train_features.npy')
    if train_feat_path.exists():
        print("\nLoading cached training features from disk...")
        train_features = np.load(train_feat_path)
        print(f"  Train features shape: {train_features.shape}")

    query_features, candidate_features, transformed_train = apply_feature_transform(
        query_features,
        candidate_features,
        transform=args.feature_transform,
        n_components=args.transform_components,
        reference_features=train_features,
    )

    reference_features = None
    scope = args.normalization_scope
    if args.normalization_scope in {'auto', 'train'}:
        if transformed_train is not None:
            reference_features = transformed_train
            scope = 'train' if args.normalization_scope == 'auto' else args.normalization_scope
        elif args.normalization_scope == 'train':
            print("\n[Warning] Requested training scope for normalization but 'models/train_features.npy' not found. "
                  "Fallback to 'all'.")
            scope = 'all'
    if args.normalization_scope == 'auto' and reference_features is None:
        scope = 'all'

    feature_weights = None
    if args.feature_transform != 'none' and args.feature_weights != 'none':
        print("\n[Info] Skipping feature weights because features were transformed.")
    elif args.feature_weights != 'none':
        feature_weights = get_feature_weights(
            feature_dim=query_features.shape[1],
            mode=args.feature_weights,
        )

        if feature_weights is not None:
            print("Applying feature weights to cosine similarity.")
        elif args.feature_weights in {'gbm_gain', 'gbm_split'}:
            print("\n[Warning] Could not load LightGBM feature importances; continuing without weights.")

    # Match
    print(f"\n{'='*70}")
    print("Matching queries to candidates...")
    print(f"{'='*70}")
    predictions, similarity, topk_indices, topk_scores = match_by_cosine(
        query_features,
        candidate_features,
        normalize_method=args.normalize,
        fit_scope=scope,
        reference_features=reference_features,
        feature_weights=feature_weights,
        top_k=max(1, args.rerank_topk)
    )

    cosine_predictions = predictions.copy()
    if args.rerank_topk > 0:
        booster = load_lightgbm_booster(Path(args.rerank_model))
        if booster is not None:
            print("\nApplying LightGBM reranking on cosine shortlist...")
            predictions = rerank_with_lightgbm(
                topk_indices,
                raw_query_features,
                raw_candidate_features,
                booster,
            )
            diff = np.sum(predictions != cosine_predictions)
            print(f"Rerank adjusted {diff} query assignments.")
        else:
            print("\n[Info] Skipping rerank; using cosine results.")

    # Convert to candidate IDs
    predicted_candidate_ids = candidate_ids[predictions]

    # Create submission
    submission = pd.DataFrame({
        'id': query_ids,
        'label': predicted_candidate_ids
    })
    submission = submission.sort_values('id').reset_index(drop=True)
    submission.to_csv(args.output, index=False)

    # Report
    print(f"\n{'='*70}")
    print(f"✅ Submission saved to: {args.output}")
    print(f"{'='*70}")
    print(f"Total predictions: {len(submission)}")
    print(f"Unique predictions: {submission['label'].nunique()}/600")

    # Check diversity
    counts = submission['label'].value_counts()
    print(f"\nPrediction diversity:")
    print(f"  Most common: {counts.iloc[0]} times")
    print(f"  Predictions appearing once: {(counts == 1).sum()}")
    print(f"\nTop 10 most common predictions:")
    print(counts.head(10))


if __name__ == '__main__':
    main()
