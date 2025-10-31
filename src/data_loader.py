"""
Data Loader for Go Player Identification Task
Loads training and test datasets from SGF files.
"""

import os
from pathlib import Path
from typing import List, Dict, Tuple
import numpy as np
from tqdm import tqdm

from .sgf_parser import SGFParser


class GoDataLoader:
    """Loads and manages Go game datasets for player identification."""

    def __init__(self, dataset_dir: str = "dataset"):
        """
        Initialize data loader.

        Args:
            dataset_dir: Path to the dataset directory
        """
        self.dataset_dir = Path(dataset_dir)
        if not self.dataset_dir.exists():
            project_root = Path(__file__).resolve().parent.parent
            fallback = project_root / dataset_dir
            if fallback.exists():
                self.dataset_dir = fallback
            else:
                raise FileNotFoundError(
                    f"Dataset directory '{dataset_dir}' not found. "
                    f"Tried '{self.dataset_dir.resolve()}' and '{fallback.resolve()}'."
                )
        self.parser = SGFParser()

        # Define paths
        self.train_dir = self.dataset_dir / "train_set"
        self.query_dir = self.dataset_dir / "test_set" / "query_set"
        self.cand_dir = self.dataset_dir / "test_set" / "cand_set"

    def load_training_data(self, max_players: int = None) -> List[Dict]:
        """
        Load training data from train_set directory.

        Args:
            max_players: Maximum number of players to load (for debugging)

        Returns:
            List of player dictionaries containing games and metadata
        """
        print("Loading training data...")
        players = []

        # Get all training files (1.sgf to 200.sgf)
        train_files = sorted(
            [f for f in self.train_dir.glob("*.sgf")],
            key=lambda x: int(x.stem)
        )

        if max_players:
            train_files = train_files[:max_players]

        for filepath in tqdm(train_files, desc="Loading training players"):
            player_id = int(filepath.stem)
            player_name, games = self.parser.parse_file(str(filepath))

            player_data = {
                'player_id': player_id,
                'player_name': player_name,
                'games': games,
                'num_games': len(games),
                'filepath': str(filepath)
            }
            players.append(player_data)

        print(f"Loaded {len(players)} training players")
        return players

    def load_test_data(self, test_type: str = 'query', max_players: int = None) -> List[Dict]:
        """
        Load test data (query or candidate sets).

        Args:
            test_type: Either 'query' or 'candidate'
            max_players: Maximum number of players to load (for debugging)

        Returns:
            List of player dictionaries
        """
        if test_type == 'query':
            test_dir = self.query_dir
            desc = "Loading query players"
        elif test_type == 'candidate':
            test_dir = self.cand_dir
            desc = "Loading candidate players"
        else:
            raise ValueError("test_type must be 'query' or 'candidate'")

        print(f"Loading {test_type} data...")
        players = []

        # Get all test files (player001.sgf to player600.sgf)
        test_files = sorted(test_dir.glob("*.sgf"))

        if max_players:
            test_files = test_files[:max_players]

        for filepath in tqdm(test_files, desc=desc):
            # Extract player number from filename (e.g., player001.sgf -> 1)
            player_num = int(filepath.stem.replace('player', ''))
            player_name, games = self.parser.parse_file(str(filepath))

            player_data = {
                'player_id': player_num,
                'player_name': player_name,
                'games': games,
                'num_games': len(games),
                'filepath': str(filepath)
            }
            players.append(player_data)

        print(f"Loaded {len(players)} {test_type} players")
        return players

    def get_player_games(self, player_data: Dict, target_player_name: str = None) -> List[Dict]:
        """
        Get games for a specific player, filtering by player name if provided.

        Args:
            player_data: Player dictionary from load_training_data or load_test_data
            target_player_name: Name of the target player (to filter games where they played)

        Returns:
            List of game dictionaries
        """
        games = player_data['games']

        if target_player_name is None:
            target_player_name = player_data['player_name']

        return games

    def get_player_moves(self, game: Dict, target_player_name: str) -> List[Tuple[int, str]]:
        """
        Extract moves made by the target player in a game.

        Args:
            game: Game dictionary from SGF parser
            target_player_name: Name of the player whose moves to extract

        Returns:
            List of (move_number, position) tuples
        """
        player_black = game['metadata']['player_black']
        player_white = game['metadata']['player_white']

        # Determine which color the target player was
        if player_black == target_player_name:
            return game['black_moves']
        elif player_white == target_player_name:
            return game['white_moves']
        else:
            # Player not found in this game, return empty list
            return []

    def create_validation_split(self, players: List[Dict],
                                val_ratio: float = 0.2,
                                random_seed: int = 42) -> Tuple[List[Dict], List[Dict]]:
        """
        Split training data into training and validation sets.

        Args:
            players: List of player dictionaries
            val_ratio: Ratio of validation data
            random_seed: Random seed for reproducibility

        Returns:
            Tuple of (train_players, val_players)
        """
        np.random.seed(random_seed)
        n_players = len(players)
        n_val = int(n_players * val_ratio)

        indices = np.random.permutation(n_players)
        val_indices = indices[:n_val]
        train_indices = indices[n_val:]

        train_players = [players[i] for i in train_indices]
        val_players = [players[i] for i in val_indices]

        print(f"Split: {len(train_players)} training, {len(val_players)} validation players")
        return train_players, val_players

    def get_dataset_stats(self, players: List[Dict]) -> Dict:
        """
        Compute statistics about the dataset.

        Args:
            players: List of player dictionaries

        Returns:
            Dictionary of statistics
        """
        total_games = sum(p['num_games'] for p in players)
        avg_games = total_games / len(players) if players else 0

        stats = {
            'num_players': len(players),
            'total_games': total_games,
            'avg_games_per_player': avg_games,
            'min_games': min(p['num_games'] for p in players) if players else 0,
            'max_games': max(p['num_games'] for p in players) if players else 0
        }

        return stats
