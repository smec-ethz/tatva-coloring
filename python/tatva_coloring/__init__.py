"""Python package wrapper for the `_tatva_coloring` native extension.

Provides lightweight typing hints and user-facing docs when importing
`tatva_coloring` from Python. The compiled extension lives in `_tatva_coloring`.
"""

from ._base import distance2_color_and_seeds as distance2_color_and_seeds
from ._base import distance2_colors as distance2_colors
from .symmetric import CandidateStatistics as CandidateStatistics
from .symmetric import SymmetricColoringPlan as SymmetricColoringPlan
from .symmetric import prepare_symmetric_coloring as prepare_symmetric_coloring
