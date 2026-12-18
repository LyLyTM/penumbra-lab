"""Toy simulation: Penumbra shadow-key mass certificates for sparse attention."""
from .core import (
    batch_union,
    brute_force_min_k,
    cauchy_slack,
    certify,
    certify_rows,
    gen_keys_queries,
    optimal_k,
    output_error,
    point_est,
    quantize_keys,
    scores,
    shadow_ub,
    stale_shadow,
    tree_ub,
)

__all__ = [
    "batch_union",
    "brute_force_min_k",
    "cauchy_slack",
    "certify",
    "certify_rows",
    "gen_keys_queries",
    "output_error",
    "point_est",
    "quantize_keys",
    "scores",
    "shadow_ub",
    "stale_shadow",
    "tree_ub",
]
