"""Shared statistical methods; legacy-compatible outputs during migration."""
from .regression import design, fit, ols_r2
from .multiplicity import correct, adjust, stepdown, family
from .cross_validation import cv_boot
from .wild_bootstrap import hc3_score, wild_t
