"""
CatBoost Model for Player Identification
Uses pairwise similarity learning to match players.
"""

import numpy as np
from catboost import CatBoostClassifier, Pool
from sklearn.metrics.pairwise import cosine_similarity
from typing import List, Dict, Tuple
import pickle
import os


class CatBoostPlayerMatcher:
    """CatBoost-based player matcher using similarity learning."""

    def __init__(self, params: Dict = None):
        """
        Initialize CatBoost matcher.

        Args:
            params: CatBoost parameters
        """
        if params is None:
            self.params = {
                'iterations': 1000,
                'learning_rate': 0.05,
                'depth': 8,
                'loss_function': 'Logloss',
                'eval_metric': 'Logloss',
                'random_seed': 42,
                'l2_leaf_reg': 3,
                'bagging_temperature': 1,
                'random_strength': 1,
                'od_type': 'Iter',
                'od_wait': 50,
                'verbose': 100,
                'thread_count': -1
            }
        else:
            self.params = params

        self.model = None

    def create_pairwise_training_data(self,
                                     features: np.ndarray,
                                     player_ids: List[int],
                                     negative_ratio: int = 3) -> Tuple[np.ndarray, np.ndarray]:
        """
        Create pairwise training data for similarity learning.

        Args:
            features: Feature matrix (n_players, n_features)
            player_ids: List of player IDs
            negative_ratio: Ratio of negative to positive pairs

        Returns:
            Tuple of (X_train, y_train) where X_train contains feature differences
        """
        n_players = len(player_ids)
        pairs_X = []
        pairs_y = []

        print(f"Creating pairwise training data for {n_players} players...")

        # Generate positive pairs by adding small noise to simulate same player variation
        for i in range(n_players):
            # Create synthetic positive samples by perturbing features
            for _ in range(2):  # Create 2 positive pairs per player
                noise = np.random.normal(0, 0.01, features.shape[1])
                perturbed_features = features[i] + noise

                # Concatenate original and perturbed features
                pair_features = np.concatenate([features[i], perturbed_features])
                pairs_X.append(pair_features)
                pairs_y.append(1)  # Same player

        # Generate negative pairs
        n_positive = len(pairs_y)
        n_negative = n_positive * negative_ratio

        negative_count = 0
        while negative_count < n_negative:
            i, j = np.random.choice(n_players, 2, replace=False)

            # Concatenate features from different players
            pair_features = np.concatenate([features[i], features[j]])
            pairs_X.append(pair_features)
            pairs_y.append(0)  # Different players

            negative_count += 1

        X_train = np.array(pairs_X)
        y_train = np.array(pairs_y)

        print(f"Created {len(y_train)} training pairs ({sum(y_train)} positive, {len(y_train) - sum(y_train)} negative)")

        return X_train, y_train

    def train(self, X_train: np.ndarray, y_train: np.ndarray,
             X_val: np.ndarray = None, y_val: np.ndarray = None):
        """
        Train CatBoost model.

        Args:
            X_train: Training features (pairwise)
            y_train: Training labels (1 for same player, 0 for different)
            X_val: Validation features
            y_val: Validation labels
        """
        print("Training CatBoost model...")

        self.model = CatBoostClassifier(**self.params)

        # Create Pool objects
        train_pool = Pool(X_train, y_train)

        eval_set = None
        if X_val is not None and y_val is not None:
            eval_set = Pool(X_val, y_val)

        # Train model
        self.model.fit(
            train_pool,
            eval_set=eval_set,
            use_best_model=True if eval_set is not None else False,
            plot=False
        )

        print("Training completed!")

        # Print feature importance
        if hasattr(self.model, 'get_feature_importance'):
            importance = self.model.get_feature_importance()
            print(f"Top 10 most important features: {importance[:10]}")

    def compute_similarity(self, features1: np.ndarray, features2: np.ndarray) -> float:
        """
        Compute similarity score between two feature vectors using trained model.

        Args:
            features1: First feature vector
            features2: Second feature vector

        Returns:
            Similarity score (higher = more similar)
        """
        if self.model is None:
            raise ValueError("Model not trained yet!")

        # Concatenate features
        pair_features = np.concatenate([features1, features2]).reshape(1, -1)

        # Predict probability of being the same player
        similarity = self.model.predict_proba(pair_features)[0][1]  # Probability of class 1

        return similarity

    def match_players(self,
                     query_features: np.ndarray,
                     candidate_features: np.ndarray) -> np.ndarray:
        """
        Match query players to candidate players.

        Args:
            query_features: Feature matrix for query players (n_query, n_features)
            candidate_features: Feature matrix for candidate players (n_cand, n_features)

        Returns:
            Array of predicted candidate indices for each query (n_query,)
        """
        print("Matching players...")
        n_query = query_features.shape[0]
        n_cand = candidate_features.shape[0]

        predictions = []

        for i in range(n_query):
            query_feat = query_features[i]

            # Compute similarity with all candidates
            similarities = []
            for j in range(n_cand):
                cand_feat = candidate_features[j]
                sim = self.compute_similarity(query_feat, cand_feat)
                similarities.append(sim)

            # Find best match
            best_match = np.argmax(similarities)
            predictions.append(best_match)

            if (i + 1) % 50 == 0:
                print(f"Matched {i + 1}/{n_query} query players")

        return np.array(predictions)

    def save_model(self, filepath: str):
        """Save trained model to file."""
        if self.model is None:
            raise ValueError("No model to save!")

        os.makedirs(os.path.dirname(filepath), exist_ok=True)
        self.model.save_model(filepath)
        print(f"Model saved to {filepath}")

    def load_model(self, filepath: str):
        """Load trained model from file."""
        self.model = CatBoostClassifier()
        self.model.load_model(filepath)
        print(f"Model loaded from {filepath}")


class CatBoostDirectMatcher:
    """
    Alternative CatBoost approach using direct feature comparison.
    Uses cosine similarity as baseline.
    """

    def __init__(self):
        self.query_features = None
        self.candidate_features = None

    def set_features(self, query_features: np.ndarray, candidate_features: np.ndarray):
        """
        Store query and candidate features.

        Args:
            query_features: Feature matrix for query players
            candidate_features: Feature matrix for candidate players
        """
        self.query_features = query_features
        self.candidate_features = candidate_features

    def match_players_cosine(self) -> np.ndarray:
        """
        Match players using cosine similarity.

        Returns:
            Array of predicted candidate indices for each query
        """
        print("Matching players using cosine similarity...")

        # Compute similarity matrix
        similarity_matrix = cosine_similarity(self.query_features, self.candidate_features)

        # Find best match for each query
        predictions = np.argmax(similarity_matrix, axis=1)

        return predictions

    def match_players_euclidean(self) -> np.ndarray:
        """
        Match players using Euclidean distance.

        Returns:
            Array of predicted candidate indices for each query
        """
        print("Matching players using Euclidean distance...")

        n_query = self.query_features.shape[0]
        n_cand = self.candidate_features.shape[0]

        predictions = []

        for i in range(n_query):
            query_feat = self.query_features[i]

            # Compute distances to all candidates
            distances = np.linalg.norm(self.candidate_features - query_feat, axis=1)

            # Find closest match (minimum distance)
            best_match = np.argmin(distances)
            predictions.append(best_match)

        return np.array(predictions)

    def match_players_manhattan(self) -> np.ndarray:
        """
        Match players using Manhattan distance.

        Returns:
            Array of predicted candidate indices for each query
        """
        print("Matching players using Manhattan distance...")

        n_query = self.query_features.shape[0]
        n_cand = self.candidate_features.shape[0]

        predictions = []

        for i in range(n_query):
            query_feat = self.query_features[i]

            # Compute Manhattan distances to all candidates
            distances = np.sum(np.abs(self.candidate_features - query_feat), axis=1)

            # Find closest match (minimum distance)
            best_match = np.argmin(distances)
            predictions.append(best_match)

        return np.array(predictions)

    def match_players_combined(self, weights: Dict[str, float] = None) -> np.ndarray:
        """
        Match players using combined similarity metrics.

        Args:
            weights: Dictionary of weights for different metrics

        Returns:
            Array of predicted candidate indices for each query
        """
        if weights is None:
            weights = {
                'cosine': 0.5,
                'euclidean': 0.3,
                'manhattan': 0.2
            }

        print("Matching players using combined metrics...")

        n_query = self.query_features.shape[0]
        n_cand = self.candidate_features.shape[0]

        # Compute cosine similarity
        cosine_sim = cosine_similarity(self.query_features, self.candidate_features)

        # Compute normalized Euclidean distance
        euclidean_dist = np.zeros((n_query, n_cand))
        for i in range(n_query):
            query_feat = self.query_features[i]
            distances = np.linalg.norm(self.candidate_features - query_feat, axis=1)
            euclidean_dist[i] = distances

        # Normalize and convert to similarity
        euclidean_sim = 1 - (euclidean_dist - euclidean_dist.min()) / (euclidean_dist.max() - euclidean_dist.min() + 1e-10)

        # Compute normalized Manhattan distance
        manhattan_dist = np.zeros((n_query, n_cand))
        for i in range(n_query):
            query_feat = self.query_features[i]
            distances = np.sum(np.abs(self.candidate_features - query_feat), axis=1)
            manhattan_dist[i] = distances

        # Normalize and convert to similarity
        manhattan_sim = 1 - (manhattan_dist - manhattan_dist.min()) / (manhattan_dist.max() - manhattan_dist.min() + 1e-10)

        # Combine metrics
        combined_sim = (weights['cosine'] * cosine_sim +
                       weights['euclidean'] * euclidean_sim +
                       weights['manhattan'] * manhattan_sim)

        # Find best match for each query
        predictions = np.argmax(combined_sim, axis=1)

        return predictions
