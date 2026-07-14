"""Causal validation tools for highlight explanations.

SPDX-License-Identifier: MIT
Copyright (c) 2026 Felix Borck

This extension is deliberately isolated from the upstream explanation pipeline.  It
consumes frozen highlight cases and tests them with decoder-block activation
patching.
"""

from .schema import (
    CATEGORIES,
    SCHEMA_VERSION,
    SITE_NAMES,
    CausalHighlightCase,
    IndexedPatchSite,
    case_review_surface_sha256,
    case_sha256,
    case_to_dict,
    load_cases,
    parse_case,
    token_ids_sha256,
    validate_case,
)

__all__ = [
    "CATEGORIES",
    "SCHEMA_VERSION",
    "SITE_NAMES",
    "CausalHighlightCase",
    "IndexedPatchSite",
    "case_review_surface_sha256",
    "case_sha256",
    "case_to_dict",
    "load_cases",
    "parse_case",
    "token_ids_sha256",
    "validate_case",
]
