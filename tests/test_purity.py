import numpy as np

from neowise import purity as PU


def test_mixture_recovers_known_share():
    rng = np.random.default_rng(3)
    T = np.array([[0.2, 0.78, 0.02], [0.5, 0.49, 0.01], [0.9, 0.09, 0.01]])  # real ones' answers per cell
    f = np.array([0.0, 0.25, 0.75])  # false ones'
    pi = np.array([0.3, 0.6, 0.9])
    K = np.array([rng.multinomial(4000, t) for t in T], float)
    S = np.array([rng.multinomial(3000, p * t + (1 - p) * f) for p, t in zip(pi, T)], float)
    U = S.copy()
    m = PU.mixture(K, S, U, {"all": (np.zeros(3, int), 1), "cell": (np.arange(3), 3)}, n_boot=20)
    assert np.allclose(m["cell"]["pi"][1], pi, atol=0.06)
    likely_true = (pi[:, None] * T / (pi[:, None] * T + (1 - pi[:, None]) * f))[:, 1]
    assert np.allclose(np.array(m["cell"]["pur"][1])[:, 1], likely_true, atol=0.1)
    assert m["total"][1][0] > 0.95  # false ones never confirmed here
