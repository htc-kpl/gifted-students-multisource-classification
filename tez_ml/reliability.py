"""Raw Cronbach alpha on scored, complete item matrices; no file I/O."""
import numpy as np


def cronbach_alpha(items):
    """Rows=participants, columns=items. Constant items are retained.

    Apply any instrument-specific reverse scoring before calling. This function
    neither infers item keys nor imputes missing responses. Omega is not estimated.
    """
    matrix = np.asarray(items, dtype=float)
    if matrix.ndim != 2 or min(matrix.shape) < 2:
        raise ValueError('At least two participants and two items are required.')
    if not np.isfinite(matrix).all():
        raise ValueError('A complete finite item matrix is required.')
    k = matrix.shape[1]
    total_variance = matrix.sum(axis=1).var(ddof=1)
    if total_variance <= 0:
        raise ValueError('Total score variance must be positive.')
    return float(k/(k-1) * (1-matrix.var(axis=0, ddof=1).sum()/total_variance))
