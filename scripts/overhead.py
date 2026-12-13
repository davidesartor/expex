"""Per-call cost of expex's checks: an eager call with a trivial body, checked and plain.

    python scripts/overhead.py
"""

import timeit

import jax.numpy as jnp

import expex
from expex import f32


def plain(x, w):
    return x


@expex.fn
def checked[B, D, E](x: f32[B, D], w: f32[D, E]) -> f32[B, D]:
    return x


def main() -> None:
    x, w = jnp.ones((4, 8)), jnp.ones((8, 16))
    n = 20_000
    best = {}
    for _ in range(7):  # interleaved rounds, best of each
        for name, f in (("plain", plain), ("checked", checked)):
            t = timeit.timeit(lambda: f(x, w), number=n) / n * 1e6
            best[name] = min(best.get(name, t), t)
    print(f"plain    {best['plain']:6.2f} us")
    print(f"checked  {best['checked']:6.2f} us")
    print(f"overhead {best['checked'] - best['plain']:6.2f} us per call (3 arrays checked)")


if __name__ == "__main__":
    main()
