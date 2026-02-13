# new_utils.py
# Only use numpy here (allowed). Keep helpers simple and autograder-friendly.

import numpy as np


def scale(X):
    """Convert X to float and scale values into [0, 1].

    The assignment requires scaling (not just checking).
    MNIST pixels are usually 0..255, so if max > 1 we divide by 255.
    """
    X = np.asarray(X).astype(float)
    if X.size > 0 and float(np.max(X)) > 1.0:
        X = X / 255.0
    return np.clip(X, 0.0, 1.0)


def class_counts(y, num_classes=None):
    """Return counts per class as a numpy array (length = num_classes)."""
    y = np.asarray(y).astype(int)
    if num_classes is None:
        num_classes = int(np.max(y)) + 1 if y.size else 0
    counts = np.zeros(num_classes, dtype=int)
    uniq, cts = np.unique(y, return_counts=True)
    for u, c in zip(uniq, cts):
        if 0 <= int(u) < num_classes:
            counts[int(u)] = int(c)
    return counts
