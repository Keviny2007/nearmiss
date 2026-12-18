"""Near-miss discrimination in robotic reward models.

Do not name the artifact (§3). This is an analysis project; the contribution is
the finding, not a benchmark. The package name is a directory, not a brand.
"""

__version__ = "0.1.0"

from . import divergence, ladder, metrics, perturb, schema

__all__ = ["divergence", "ladder", "metrics", "perturb", "schema"]
