"""Numerical consistency check shared by the vote studies."""

import numpy as np


def agree(a, b):
    if not np.allclose(a, b, atol=1e-8, rtol=0):
        raise ValueError("Audit results disagree")
