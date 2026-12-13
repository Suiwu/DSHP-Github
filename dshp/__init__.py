"""
dshp — Distributed Sparse Heterogeneity Pursuit (Unified 2-Round Modular Core).

Public API:
    - DSHP, DSHPResult, OldDSHP_SVD_EntryGap
    - fit_abess_gic, fit_known_support_oracle, residualize_against_nuisance
    - verify_fwl_schur_identity, hash_donor_id
"""
from .dshp_core import (
    DSHP,
    DSHPResult,
    OldDSHP_SVD_EntryGap,
    fit_abess_gic,
    fit_known_support_oracle,
    hash_donor_id,
    residualize_against_nuisance,
    splicing_l0_path_numpy,
    verify_fwl_schur_identity,
)

__all__ = [
    "DSHP",
    "DSHPResult",
    "OldDSHP_SVD_EntryGap",
    "fit_abess_gic",
    "fit_known_support_oracle",
    "hash_donor_id",
    "residualize_against_nuisance",
    "splicing_l0_path_numpy",
    "verify_fwl_schur_identity",
]
__version__ = "2.0.0"
