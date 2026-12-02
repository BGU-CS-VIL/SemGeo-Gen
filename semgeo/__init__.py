"""SemGeo-Gen: Unsupervised Generation of Approximate Cross-Instance Semantic-Geometric
Correspondences (NeurIPS 2026)."""
from .config import (FeatureConfig, KeypointNetEvalConfig, PairFilterConfig,
                     RegistrationConfig, SPairGenConfig)
from .matching import match, pair_coverage, pair_passes_filter

__all__ = ['FeatureConfig', 'RegistrationConfig', 'PairFilterConfig', 'KeypointNetEvalConfig',
           'SPairGenConfig', 'match', 'pair_coverage', 'pair_passes_filter']
