"""
Feature Engineering for Go Player Style Identification
Extracts features that capture individual playing styles.
"""

import numpy as np
from collections import Counter, defaultdict
from typing import List, Dict, Tuple
from .sgf_parser import SGFParser


class GoFeatureExtractor:
    """Extract features from Go games to identify player styles."""

    def __init__(self):
        self.parser = SGFParser()
        self.feature_names = []

    def extract_player_features(self, player_data: Dict) -> np.ndarray:
        """
        Extract all features for a player from their games.

        Args:
            player_data: Dictionary containing player games

        Returns:
            Feature vector as numpy array
        """
        games = player_data['games']
        player_name = player_data['player_name']

        if not games:
            return np.zeros(self._get_feature_count())

        # Extract features from all games
        features = []

        # 1. Opening Strategy Features
        opening_features = self._extract_opening_features(games, player_name)
        features.extend(opening_features)

        # 2. Move Distribution Features
        distribution_features = self._extract_distribution_features(games, player_name)
        features.extend(distribution_features)

        # 3. Playing Style Features
        style_features = self._extract_style_features(games, player_name)
        features.extend(style_features)

        # 4. Tactical Pattern Features
        tactical_features = self._extract_tactical_features(games, player_name)
        features.extend(tactical_features)

        # 5. Game Statistics Features
        stats_features = self._extract_statistics_features(games, player_name)
        features.extend(stats_features)

        # 6. Temporal Features
        temporal_features = self._extract_temporal_features(games, player_name)
        features.extend(temporal_features)

        return np.array(features, dtype=np.float32)

    def _get_player_moves(self, game: Dict, player_name: str) -> List[Tuple[int, str]]:
        """Extract moves made by the target player."""
        pb = game['metadata']['player_black']
        pw = game['metadata']['player_white']

        if pb == player_name:
            return game['black_moves']
        elif pw == player_name:
            return game['white_moves']
        return []

    def _extract_opening_features(self, games: List[Dict], player_name: str) -> List[float]:
        """Extract opening strategy features (30+ features)."""
        features = []

        # Collect first N moves statistics
        first_10_positions = []
        first_20_positions = []
        first_30_positions = []
        corner_counts = defaultdict(int)
        star_point_count = 0
        total_openings = 0

        for game in games:
            moves = self._get_player_moves(game, player_name)
            if not moves:
                continue

            total_openings += 1
            positions = [pos for _, pos in moves]

            # First move statistics
            if len(positions) >= 10:
                first_10_positions.extend(positions[:10])
            if len(positions) >= 20:
                first_20_positions.extend(positions[:20])
            if len(positions) >= 30:
                first_30_positions.extend(positions[:30])

            # First move analysis
            if positions:
                first_pos = positions[0]
                region = self.parser.get_board_region(first_pos)
                if 'corner' in region:
                    corner_counts[region] += 1
                if self.parser.is_star_point(first_pos):
                    star_point_count += 1

        # Feature 1-4: Corner preference for first move
        for corner in ['corner_tl', 'corner_tr', 'corner_bl', 'corner_br']:
            features.append(corner_counts[corner] / max(total_openings, 1))

        # Feature 5: Star point first move frequency
        features.append(star_point_count / max(total_openings, 1))

        # Feature 6-15: First 10 moves position diversity
        if first_10_positions:
            pos_counter = Counter(first_10_positions)
            features.append(len(pos_counter))  # Unique positions
            features.append(np.std(list(pos_counter.values())))  # Position diversity

            # Region distribution in first 10 moves
            region_counter = Counter([self.parser.get_board_region(p) for p in first_10_positions])
            for region in ['corner_tl', 'corner_tr', 'corner_bl', 'corner_br', 'edge_top', 'edge_bottom', 'edge_left', 'edge_right']:
                features.append(region_counter[region] / len(first_10_positions))
        else:
            features.extend([0] * 10)

        # Feature 16-20: First 20 moves statistics
        if first_20_positions:
            pos_counter = Counter(first_20_positions)
            features.append(len(pos_counter))
            features.append(np.std(list(pos_counter.values())))

            # Center vs edge preference
            center_count = sum(1 for p in first_20_positions if self.parser.get_board_region(p) == 'center')
            features.append(center_count / len(first_20_positions))

            # Corner position type analysis
            corner_types = []
            for pos in first_20_positions:
                ct = self.parser.get_corner_type(pos)
                if ct:
                    corner_types.append(ct)

            # 3-3, 3-4, 4-4 preference
            corner_counter = Counter(corner_types)
            features.append(corner_counter.get('3-3', 0) / max(len(corner_types), 1))
            features.append(corner_counter.get('3-4', 0) / max(len(corner_types), 1))
        else:
            features.extend([0] * 5)

        # Feature 21-25: First 30 moves analysis
        if first_30_positions:
            pos_counter = Counter(first_30_positions)
            features.append(len(pos_counter))
            features.append(np.mean(list(pos_counter.values())))
            features.append(np.std(list(pos_counter.values())))

            # Spatial spread
            coords = [self.parser.position_to_coords(p) for p in first_30_positions]
            if coords:
                rows, cols = zip(*coords)
                features.append(np.std(rows))
                features.append(np.std(cols))
            else:
                features.extend([0, 0])
        else:
            features.extend([0] * 5)

        return features

    def _extract_distribution_features(self, games: List[Dict], player_name: str) -> List[float]:
        """Extract move distribution features (25+ features)."""
        features = []

        all_positions = []
        region_counter = Counter()

        for game in games:
            moves = self._get_player_moves(game, player_name)
            for _, pos in moves:
                all_positions.append(pos)
                region = self.parser.get_board_region(pos)
                region_counter[region] += 1

        total_moves = len(all_positions)

        # Feature 1-9: Board region distribution
        for region in ['corner_tl', 'corner_tr', 'corner_bl', 'corner_br',
                      'edge_top', 'edge_bottom', 'edge_left', 'edge_right', 'center']:
            features.append(region_counter[region] / max(total_moves, 1))

        if all_positions:
            # Feature 10-13: Spatial statistics
            coords = [self.parser.position_to_coords(p) for p in all_positions]
            rows, cols = zip(*coords)

            features.append(np.mean(rows))
            features.append(np.std(rows))
            features.append(np.mean(cols))
            features.append(np.std(cols))

            # Feature 14-15: Distance from center
            center = 9  # Center of 19x19 board
            distances = [np.sqrt((r - center)**2 + (c - center)**2) for r, c in coords]
            features.append(np.mean(distances))
            features.append(np.std(distances))

            # Feature 16-19: Position entropy and diversity
            pos_counter = Counter(all_positions)
            features.append(len(pos_counter))  # Unique positions
            features.append(len(pos_counter) / total_moves)  # Diversity ratio

            # Calculate entropy
            pos_probs = np.array(list(pos_counter.values())) / total_moves
            entropy = -np.sum(pos_probs * np.log(pos_probs + 1e-10))
            features.append(entropy)
            features.append(np.max(pos_probs))  # Most frequent position probability

            # Feature 20-23: Edge vs center preference
            edge_positions = sum(1 for p in all_positions if 'edge' in self.parser.get_board_region(p))
            corner_positions = sum(1 for p in all_positions if 'corner' in self.parser.get_board_region(p))
            center_positions = sum(1 for p in all_positions if self.parser.get_board_region(p) == 'center')

            features.append(edge_positions / total_moves)
            features.append(corner_positions / total_moves)
            features.append(center_positions / total_moves)
            features.append((edge_positions + corner_positions) / total_moves)  # Periphery preference

            # Feature 24-25: Heatmap concentration
            row_entropy = -np.sum((np.bincount(rows, minlength=19) / len(rows)) *
                                 np.log(np.bincount(rows, minlength=19) / len(rows) + 1e-10))
            col_entropy = -np.sum((np.bincount(cols, minlength=19) / len(cols)) *
                                 np.log(np.bincount(cols, minlength=19) / len(cols) + 1e-10))
            features.append(row_entropy)
            features.append(col_entropy)
        else:
            features.extend([0] * 16)

        return features

    def _extract_style_features(self, games: List[Dict], player_name: str) -> List[float]:
        """Extract playing style features (20+ features)."""
        features = []

        game_lengths = []
        move_diversities = []
        early_aggression = []

        for game in games:
            moves = self._get_player_moves(game, player_name)
            if not moves:
                continue

            game_lengths.append(len(moves))

            # Move diversity within game
            positions = [pos for _, pos in moves]
            unique_positions = len(set(positions))
            move_diversities.append(unique_positions / len(positions) if positions else 0)

            # Early aggression (first 20 moves in corners vs center)
            if len(positions) >= 20:
                early_positions = positions[:20]
                corner_moves = sum(1 for p in early_positions if 'corner' in self.parser.get_board_region(p))
                early_aggression.append(corner_moves / 20)

        # Feature 1-5: Game length statistics
        if game_lengths:
            features.append(np.mean(game_lengths))
            features.append(np.std(game_lengths))
            features.append(np.min(game_lengths))
            features.append(np.max(game_lengths))
            features.append(np.median(game_lengths))
        else:
            features.extend([0] * 5)

        # Feature 6-9: Move diversity
        if move_diversities:
            features.append(np.mean(move_diversities))
            features.append(np.std(move_diversities))
            features.append(np.min(move_diversities))
            features.append(np.max(move_diversities))
        else:
            features.extend([0] * 4)

        # Feature 10-12: Early aggression
        if early_aggression:
            features.append(np.mean(early_aggression))
            features.append(np.std(early_aggression))
            features.append(np.median(early_aggression))
        else:
            features.extend([0] * 3)

        # Feature 13-15: Color statistics
        black_games = sum(1 for g in games if g['metadata']['player_black'] == player_name)
        white_games = sum(1 for g in games if g['metadata']['player_white'] == player_name)
        total_games = len(games)

        features.append(black_games / max(total_games, 1))
        features.append(white_games / max(total_games, 1))
        features.append(abs(black_games - white_games) / max(total_games, 1))  # Color balance

        # Feature 16-20: Star point usage across all games
        star_point_moves = []
        for game in games:
            moves = self._get_player_moves(game, player_name)
            positions = [pos for _, pos in moves]
            sp_count = sum(1 for p in positions if self.parser.is_star_point(p))
            star_point_moves.append(sp_count / len(positions) if positions else 0)

        if star_point_moves:
            features.append(np.mean(star_point_moves))
            features.append(np.std(star_point_moves))
            features.append(np.min(star_point_moves))
            features.append(np.max(star_point_moves))
            features.append(np.median(star_point_moves))
        else:
            features.extend([0] * 5)

        return features

    def _extract_tactical_features(self, games: List[Dict], player_name: str) -> List[float]:
        """Extract tactical pattern features (30+ features)."""
        features = []

        # Collect move sequences
        all_bigrams = []
        all_trigrams = []
        all_moves = []

        for game in games:
            moves = self._get_player_moves(game, player_name)
            positions = [pos for _, pos in moves]

            all_moves.extend(positions)

            # N-grams (consecutive moves by the player)
            for i in range(len(positions) - 1):
                all_bigrams.append((positions[i], positions[i+1]))

            for i in range(len(positions) - 2):
                all_trigrams.append((positions[i], positions[i+1], positions[i+2]))

        # Feature 1-5: Bigram statistics
        if all_bigrams:
            bigram_counter = Counter(all_bigrams)
            features.append(len(bigram_counter))  # Unique bigrams
            features.append(len(bigram_counter) / len(all_bigrams))  # Bigram diversity

            bigram_counts = list(bigram_counter.values())
            features.append(np.mean(bigram_counts))
            features.append(np.std(bigram_counts))
            features.append(np.max(bigram_counts) / len(all_bigrams))  # Most common bigram frequency
        else:
            features.extend([0] * 5)

        # Feature 6-10: Trigram statistics
        if all_trigrams:
            trigram_counter = Counter(all_trigrams)
            features.append(len(trigram_counter))
            features.append(len(trigram_counter) / len(all_trigrams))

            trigram_counts = list(trigram_counter.values())
            features.append(np.mean(trigram_counts))
            features.append(np.std(trigram_counts))
            features.append(np.max(trigram_counts) / len(all_trigrams))
        else:
            features.extend([0] * 5)

        # Feature 11-15: Move predictability
        if all_moves:
            move_counter = Counter(all_moves)
            top_moves = move_counter.most_common(10)

            # Concentration on top moves
            total = len(all_moves)
            features.append(sum(count for _, count in top_moves[:3]) / total)  # Top 3
            features.append(sum(count for _, count in top_moves[:5]) / total)  # Top 5
            features.append(sum(count for _, count in top_moves[:10]) / total)  # Top 10

            # Repetition rate
            repeated_moves = sum(1 for count in move_counter.values() if count > 1)
            features.append(repeated_moves / len(move_counter))

            # Gini coefficient (move distribution inequality)
            counts = sorted(move_counter.values())
            n = len(counts)
            gini = (2 * sum((i + 1) * count for i, count in enumerate(counts))) / (n * sum(counts)) - (n + 1) / n
            features.append(gini)
        else:
            features.extend([0] * 5)

        # Feature 16-20: Spatial move patterns
        consecutive_distances = []
        for game in games:
            moves = self._get_player_moves(game, player_name)
            positions = [pos for _, pos in moves]

            for i in range(len(positions) - 1):
                r1, c1 = self.parser.position_to_coords(positions[i])
                r2, c2 = self.parser.position_to_coords(positions[i+1])
                dist = np.sqrt((r2 - r1)**2 + (c2 - c1)**2)
                consecutive_distances.append(dist)

        if consecutive_distances:
            features.append(np.mean(consecutive_distances))
            features.append(np.std(consecutive_distances))
            features.append(np.min(consecutive_distances))
            features.append(np.max(consecutive_distances))
            features.append(np.median(consecutive_distances))
        else:
            features.extend([0] * 5)

        # Feature 21-25: Local vs global play
        local_moves = sum(1 for d in consecutive_distances if d <= 3)
        global_moves = sum(1 for d in consecutive_distances if d > 6)

        if consecutive_distances:
            features.append(local_moves / len(consecutive_distances))
            features.append(global_moves / len(consecutive_distances))
            features.append((local_moves - global_moves) / len(consecutive_distances))  # Local vs global balance

            # Clustering tendency
            close_moves = sum(1 for d in consecutive_distances if d <= 2)
            features.append(close_moves / len(consecutive_distances))

            # Jump tendency
            jump_moves = sum(1 for d in consecutive_distances if 3 <= d <= 5)
            features.append(jump_moves / len(consecutive_distances))
        else:
            features.extend([0] * 5)

        # Feature 26-30: Pattern complexity
        # Region transition patterns
        region_transitions = []
        for game in games:
            moves = self._get_player_moves(game, player_name)
            positions = [pos for _, pos in moves]

            for i in range(len(positions) - 1):
                r1 = self.parser.get_board_region(positions[i])
                r2 = self.parser.get_board_region(positions[i+1])
                region_transitions.append((r1, r2))

        if region_transitions:
            transition_counter = Counter(region_transitions)
            features.append(len(transition_counter))  # Unique transitions
            features.append(len(transition_counter) / len(region_transitions))  # Transition diversity

            # Same-region move tendency
            same_region = sum(1 for r1, r2 in region_transitions if r1 == r2)
            features.append(same_region / len(region_transitions))

            # Corner-to-corner transitions
            corner_to_corner = sum(1 for r1, r2 in region_transitions if 'corner' in r1 and 'corner' in r2)
            features.append(corner_to_corner / len(region_transitions))

            # Transition entropy
            transition_probs = np.array(list(transition_counter.values())) / len(region_transitions)
            transition_entropy = -np.sum(transition_probs * np.log(transition_probs + 1e-10))
            features.append(transition_entropy)
        else:
            features.extend([0] * 5)

        return features

    def _extract_statistics_features(self, games: List[Dict], player_name: str) -> List[float]:
        """Extract game statistics features (15+ features)."""
        features = []

        # Win/loss statistics
        wins_as_black = 0
        wins_as_white = 0
        losses_as_black = 0
        losses_as_white = 0
        total_black = 0
        total_white = 0
        resign_wins = 0
        resign_losses = 0
        score_wins = 0
        score_losses = 0

        komi_values = []

        for game in games:
            pb = game['metadata']['player_black']
            pw = game['metadata']['player_white']
            result = game['metadata']['result']
            komi = game['metadata']['komi']

            if komi:
                try:
                    komi_values.append(float(komi))
                except:
                    pass

            if not result:
                continue

            is_black = (pb == player_name)
            is_white = (pw == player_name)

            if is_black:
                total_black += 1
            elif is_white:
                total_white += 1

            # Parse result
            if 'B+' in result:  # Black wins
                if is_black:
                    wins_as_black += 1
                    if 'R' in result:
                        resign_wins += 1
                    else:
                        score_wins += 1
                elif is_white:
                    losses_as_white += 1
                    if 'R' in result:
                        resign_losses += 1
                    else:
                        score_losses += 1
            elif 'W+' in result:  # White wins
                if is_white:
                    wins_as_white += 1
                    if 'R' in result:
                        resign_wins += 1
                    else:
                        score_wins += 1
                elif is_black:
                    losses_as_black += 1
                    if 'R' in result:
                        resign_losses += 1
                    else:
                        score_losses += 1

        total_games = len(games)

        # Feature 1-4: Overall win rates
        total_wins = wins_as_black + wins_as_white
        total_losses = losses_as_black + losses_as_white
        features.append(total_wins / max(total_games, 1))
        features.append(total_losses / max(total_games, 1))
        features.append(wins_as_black / max(total_black, 1))
        features.append(wins_as_white / max(total_white, 1))

        # Feature 5-6: Resign patterns
        features.append(resign_wins / max(total_wins, 1))
        features.append(resign_losses / max(total_losses, 1))

        # Feature 7-8: Score win patterns
        features.append(score_wins / max(total_wins, 1))
        features.append(score_losses / max(total_losses, 1))

        # Feature 9-11: Color preference indicators
        features.append(total_black / max(total_games, 1))
        features.append(total_white / max(total_games, 1))
        features.append(abs(wins_as_black / max(total_black, 1) - wins_as_white / max(total_white, 1)))  # Win rate difference

        # Feature 12-15: Komi statistics
        if komi_values:
            features.append(np.mean(komi_values))
            features.append(np.std(komi_values))
            features.append(np.min(komi_values))
            features.append(np.max(komi_values))
        else:
            features.extend([0] * 4)

        return features

    def _extract_temporal_features(self, games: List[Dict], player_name: str) -> List[float]:
        """Extract temporal pattern features (10+ features)."""
        features = []

        early_game_styles = []  # First 30 moves
        mid_game_styles = []    # Moves 31-60
        late_game_styles = []   # Moves 61+

        for game in games:
            moves = self._get_player_moves(game, player_name)
            positions = [pos for _, pos in moves]

            if len(positions) >= 30:
                # Early game: center vs corner preference
                early_positions = positions[:30]
                corner_count = sum(1 for p in early_positions if 'corner' in self.parser.get_board_region(p))
                early_game_styles.append(corner_count / 30)

            if len(positions) >= 60:
                # Mid game: spatial spread
                mid_positions = positions[30:60]
                coords = [self.parser.position_to_coords(p) for p in mid_positions]
                rows, cols = zip(*coords)
                spread = np.std(rows) + np.std(cols)
                mid_game_styles.append(spread)

            if len(positions) > 60:
                # Late game: move density
                late_positions = positions[60:]
                unique_late = len(set(late_positions))
                late_game_styles.append(unique_late / len(late_positions))

        # Feature 1-3: Early game statistics
        if early_game_styles:
            features.append(np.mean(early_game_styles))
            features.append(np.std(early_game_styles))
            features.append(np.median(early_game_styles))
        else:
            features.extend([0] * 3)

        # Feature 4-6: Mid game statistics
        if mid_game_styles:
            features.append(np.mean(mid_game_styles))
            features.append(np.std(mid_game_styles))
            features.append(np.median(mid_game_styles))
        else:
            features.extend([0] * 3)

        # Feature 7-9: Late game statistics
        if late_game_styles:
            features.append(np.mean(late_game_styles))
            features.append(np.std(late_game_styles))
            features.append(np.median(late_game_styles))
        else:
            features.extend([0] * 3)

        # Feature 10: Game length consistency
        game_lengths = [len(self._get_player_moves(game, player_name)) for game in games]
        if game_lengths:
            features.append(np.std(game_lengths) / (np.mean(game_lengths) + 1e-10))  # Coefficient of variation
        else:
            features.append(0)

        return features

    def _get_feature_count(self) -> int:
        """Return total number of features."""
        # Opening: 25
        # Distribution: 25
        # Style: 20
        # Tactical: 30
        # Statistics: 15
        # Temporal: 10
        return 125

    def get_feature_names(self) -> List[str]:
        """Return list of feature names for interpretability."""
        names = []

        # Opening features (25)
        for i in range(25):
            names.append(f'opening_{i}')

        # Distribution features (25)
        for i in range(25):
            names.append(f'distribution_{i}')

        # Style features (20)
        for i in range(20):
            names.append(f'style_{i}')

        # Tactical features (30)
        for i in range(30):
            names.append(f'tactical_{i}')

        # Statistics features (15)
        for i in range(15):
            names.append(f'statistics_{i}')

        # Temporal features (10)
        for i in range(10):
            names.append(f'temporal_{i}')

        return names
