import numpy as np

def dropout(
    x: list,
    p: float = 0.5,
    rng: np.random.Generator = None,
) -> tuple[np.ndarray, np.ndarray]:
    x = np.asarray(x, dtype=float)
    if rng is None:
        rng = np.random.default_rng()

    keep = rng.random(x.shape) < (1 - p)
    scale = 1 / (1 - p) if p < 1 else 0.0
    pattern = np.where(keep, scale, 0.0)

    return x * pattern, pattern