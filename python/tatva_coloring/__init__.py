"""Python package wrapper for the `_tatva_coloring` native extension.

Provides lightweight typing hints and user-facing docs when importing
`tatva_coloring` from Python. The compiled extension lives in `_tatva_coloring`.
"""

from ._base import TracerDebugState as TracerDebugState
from ._base import debug_trace as debug_trace
from ._base import distance2_color_and_seeds as distance2_color_and_seeds
from ._base import distance2_colors as distance2_colors
from ._base import trace_jaxpr_to_csr as trace_jaxpr_to_csr
