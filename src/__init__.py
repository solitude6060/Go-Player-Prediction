"""
Go Player Identification Package
"""

from .sgf_parser import SGFParser
from .data_loader import GoDataLoader
from .feature_engineering import GoFeatureExtractor

# Import models only if dependencies are available
try:
    from .model_lgbm import LightGBMPlayerMatcher, LightGBMDirectMatcher
    _has_lgbm = True
except ImportError as e:
    print(f"LightGBM models could not be imported: {e}")
    _has_lgbm = False
    LightGBMPlayerMatcher = None
    LightGBMDirectMatcher = None

try:
    from .model_catboost import CatBoostPlayerMatcher, CatBoostDirectMatcher
    _has_catboost = True
except ImportError as e:
    print(f"CatBoost models could not be imported: {e}")
    _has_catboost = False
    CatBoostPlayerMatcher = None
    CatBoostDirectMatcher = None

__all__ = [
    'SGFParser',
    'GoDataLoader',
    'GoFeatureExtractor',
    'LightGBMPlayerMatcher',
    'LightGBMDirectMatcher',
    'CatBoostPlayerMatcher',
    'CatBoostDirectMatcher'
]
