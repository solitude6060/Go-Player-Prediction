"""
SGF Parser for Go Game Records
Parses Smart Game Format (SGF) files to extract game information and moves.
"""

import re
from typing import List, Dict, Tuple, Optional


class SGFParser:
    """Parser for SGF (Smart Game Format) files containing Go game records."""

    def __init__(self):
        self.board_size = 19  # Standard Go board size

    def parse_file(self, filepath: str) -> Tuple[str, List[Dict]]:
        """
        Parse an SGF file containing multiple game records.

        Args:
            filepath: Path to the SGF file

        Returns:
            Tuple of (player_name, list of game records)
        """
        with open(filepath, 'r', encoding='utf-8') as f:
            lines = f.readlines()

        player_name = lines[0].strip() if lines else ""
        games = []

        for line in lines[1:]:
            line = line.strip()
            if line.startswith('('):
                game = self.parse_game(line)
                if game:
                    games.append(game)

        return player_name, games

    def parse_game(self, sgf_string: str) -> Optional[Dict]:
        """
        Parse a single SGF game record.

        Args:
            sgf_string: SGF format string for one game

        Returns:
            Dictionary containing game information and moves
        """
        try:
            game_info = {
                'metadata': {},
                'moves': [],
                'black_moves': [],
                'white_moves': []
            }

            # Extract metadata
            game_info['metadata']['player_black'] = self._extract_property(sgf_string, 'PB')
            game_info['metadata']['player_white'] = self._extract_property(sgf_string, 'PW')
            game_info['metadata']['result'] = self._extract_property(sgf_string, 'RE')
            game_info['metadata']['date'] = self._extract_property(sgf_string, 'DT')
            game_info['metadata']['komi'] = self._extract_property(sgf_string, 'KM')
            game_info['metadata']['rules'] = self._extract_property(sgf_string, 'RU')

            # Extract moves
            moves = self._extract_moves(sgf_string)
            game_info['moves'] = moves

            # Separate black and white moves
            for move_num, (color, position) in enumerate(moves):
                if color == 'B':
                    game_info['black_moves'].append((move_num, position))
                elif color == 'W':
                    game_info['white_moves'].append((move_num, position))

            return game_info

        except Exception as e:
            # Skip malformed games
            return None

    def _extract_property(self, sgf_string: str, property_name: str) -> Optional[str]:
        """Extract a property value from SGF string."""
        pattern = rf'{property_name}\[([^\]]*)\]'
        match = re.search(pattern, sgf_string)
        return match.group(1) if match else None

    def _extract_moves(self, sgf_string: str) -> List[Tuple[str, str]]:
        """
        Extract all moves from SGF string.

        Returns:
            List of (color, position) tuples where color is 'B' or 'W'
        """
        moves = []

        # Find all moves in format ;B[xy] or ;W[xy]
        black_moves = re.findall(r';B\[([a-z]{2}|)\]', sgf_string)
        white_moves = re.findall(r';W\[([a-z]{2}|)\]', sgf_string)

        # Reconstruct move sequence (alternating, starting with black usually)
        # We need to parse in order from the SGF string
        move_pattern = r';([BW])\[([a-z]{2}|)\]'
        for match in re.finditer(move_pattern, sgf_string):
            color = match.group(1)
            position = match.group(2)
            if position:  # Skip empty positions (passes)
                moves.append((color, position))

        return moves

    def position_to_coords(self, position: str) -> Tuple[int, int]:
        """
        Convert SGF position (e.g., 'pd') to board coordinates.

        Args:
            position: Two-letter position string

        Returns:
            (row, col) tuple where both are 0-indexed
        """
        if len(position) != 2:
            return (-1, -1)

        col = ord(position[0]) - ord('a')
        row = ord(position[1]) - ord('a')

        return (row, col)

    def coords_to_position(self, row: int, col: int) -> str:
        """Convert board coordinates to SGF position."""
        return chr(col + ord('a')) + chr(row + ord('a'))

    def get_board_region(self, position: str) -> str:
        """
        Determine which region of the board a position belongs to.
        Divides board into 9 regions: 4 corners, 4 edges, 1 center.

        Args:
            position: SGF position string

        Returns:
            Region name: 'corner_tl', 'corner_tr', 'corner_bl', 'corner_br',
                        'edge_top', 'edge_bottom', 'edge_left', 'edge_right', 'center'
        """
        row, col = self.position_to_coords(position)

        if row < 0 or col < 0:
            return 'unknown'

        # Define boundaries (divide into thirds)
        third = self.board_size // 3

        if row < third:  # Top third
            if col < third:
                return 'corner_tl'
            elif col >= 2 * third:
                return 'corner_tr'
            else:
                return 'edge_top'
        elif row >= 2 * third:  # Bottom third
            if col < third:
                return 'corner_bl'
            elif col >= 2 * third:
                return 'corner_br'
            else:
                return 'edge_bottom'
        else:  # Middle third
            if col < third:
                return 'edge_left'
            elif col >= 2 * third:
                return 'edge_right'
            else:
                return 'center'

    def is_star_point(self, position: str) -> bool:
        """Check if position is a star point (strategic point on Go board)."""
        star_points_19 = [
            (3, 3), (3, 9), (3, 15),
            (9, 3), (9, 9), (9, 15),
            (15, 3), (15, 9), (15, 15)
        ]
        coords = self.position_to_coords(position)
        return coords in star_points_19

    def get_corner_type(self, position: str) -> Optional[str]:
        """
        Determine corner position type (3-3, 3-4, 4-4, etc.).

        Returns:
            String like '3-3', '3-4', '4-4', or None if not a corner area
        """
        row, col = self.position_to_coords(position)

        # Check if in corner area (within first 6 lines from edges)
        corners = []
        if row < 6 and col < 6:  # Top-left
            corners.append(('tl', row, col))
        if row < 6 and col >= 13:  # Top-right
            corners.append(('tr', row, 18 - col))
        if row >= 13 and col < 6:  # Bottom-left
            corners.append(('bl', 18 - row, col))
        if row >= 13 and col >= 13:  # Bottom-right
            corners.append(('br', 18 - row, 18 - col))

        if not corners:
            return None

        # Return the type for the first matching corner
        corner_name, r, c = corners[0]
        return f"{r}-{c}"
