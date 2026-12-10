"""Several random draws in one function: a key per draw by fold_in, by a stream counter, or one shared key.

    uv run python benchmarks/rng_stream.py --out benchmarks/results/rng-stream-cpu.json

Each call opens a scope (one fold_in, as a function call does), then draws. Variants:

- separate: a `fold_in(scope, i)` key per draw, as expex did before stream keys;
- stream: `expex.core.stream` keys `(scope, i)`, whose bits hash counters `(i, j)`: no hash per key;
- shared: one key, one uniform vector, each element through its inverse CDF.

Each case is timed mapped over `--envs` keys inside a `lax.scan` of `--steps`
steps (an environment loop), and eagerly on one key. Variants are timed in
interleaved rounds, so load changes hit all of them.
"""

import argparse
import json
import pathlib
import statistics
import time

import jax
import jax.numpy as jnp
import jax.random as jr
import numpy as np

from expex.core import stream
from jax.scipy.special import ndtri

LO, HI, P = -0.05, 0.05, 0.3
NORMAL_LO = np.nextafter(np.float32(-1), np.float32(0))


def keys_of(key, n: int):
    scope = jr.fold_in(key, 0x7478)
    return [jr.fold_in(scope, i) for i in range(n)]


def stream_keys_of(key, n: int):
    scope = stream.base(jr.fold_in(key, 0x7478))
    return [stream.draw(scope, i + 1) for i in range(n)]


def rescale(u01, lo, hi):
    """`jr.uniform(k, minval=lo, maxval=hi)` from `jr.uniform(k)`, bit for bit."""
    lo, hi = jnp.float32(lo), jnp.float32(hi)
    return jnp.maximum(lo, u01 * (hi - lo) + lo)


#: Each draw as written, and the same draw from its key's uniform on [0, 1).
DRAWS = {
    "uniform": (lambda k: jr.uniform(k, minval=LO, maxval=HI), lambda u: rescale(u, LO, HI)),
    "normal": (jr.normal, lambda u: jnp.float32(np.sqrt(2)) * jax.lax.erf_inv(rescale(u, NORMAL_LO, 1.0))),
    "exponential": (jr.exponential, lambda u: -jnp.log1p(-u)),
    "bernoulli": (lambda k: jr.bernoulli(k, P).astype(jnp.float32), lambda u: (u < P).astype(jnp.float32)),
}
#: The shared-key variant: each element of one uniform vector through the inverse CDF.
PPFS = {
    "uniform": lambda u: LO + (HI - LO) * u,
    "normal": ndtri,
    "exponential": lambda u: -jnp.log1p(-u),
    "bernoulli": lambda u: (u < P).astype(jnp.float32),
}
CASES = {"uniform": ["uniform"], "mixed": list(DRAWS)}


def separate(key, kinds: list[str]):
    return jnp.stack([DRAWS[kind][0](k) for kind, k in zip(kinds, keys_of(key, len(kinds)))])


def stream_draws(key, kinds: list[str]):
    return jnp.stack([DRAWS[kind][0](k) for kind, k in zip(kinds, stream_keys_of(key, len(kinds)))])


def shared(key, kinds: list[str]):
    u = jr.uniform(jr.fold_in(key, 0x7478), (len(kinds),), minval=jnp.finfo(jnp.float32).tiny)
    return jnp.stack([PPFS[kind](u[i]) for i, kind in enumerate(kinds)])


VARIANTS = {"separate": separate, "stream": stream_draws, "shared": shared}


def env_loop(draw, kinds: list[str], envs: int, steps: int):
    """A jitted scan over steps, each drawing `kinds` for every env."""

    def step(acc, k):
        values = jax.vmap(lambda kk: draw(kk, kinds))(jr.split(k, envs))
        return acc + values.sum(), None

    @jax.jit
    def run(key):
        total, _ = jax.lax.scan(step, jnp.float32(0), jr.split(key, steps))
        return total

    return run


def time_call(call, arg, inner: int) -> float:
    jax.block_until_ready(call(arg))
    t = time.perf_counter()
    for _ in range(inner):
        out = call(arg)
    jax.block_until_ready(out)
    return (time.perf_counter() - t) / inner


def compare(calls: dict, arg, rounds: int, inner: int) -> dict:
    """Interleaved rounds: best and median seconds per call, and each variant's speedup over separate."""
    times: dict[str, list[float]] = {name: [] for name in calls}
    for r in range(rounds):
        order = list(calls)[r % len(calls) :] + list(calls)[: r % len(calls)]
        for name in order:
            times[name].append(time_call(calls[name], arg, inner))
    out = {}
    for name, t in times.items():
        ratios = [s / v for s, v in zip(times["separate"], t)]
        out[name] = {"best_s": min(t), "median_s": statistics.median(t), "speedup_median": statistics.median(ratios)}
    return out


def sanity() -> dict:
    """Moments of stream draws, distinct draws, and the jax.random API on stream keys."""
    scope = stream.base(jr.key(1))
    u = jax.vmap(lambda i: jr.uniform(stream.draw(scope, i)))(jnp.arange(1, 200_001, dtype=jnp.uint32))
    z = jr.normal(stream.draw(scope, 1), (200_000,))
    k = stream.draw(scope, 3)
    api = [jr.bernoulli(k, 0.3), jr.categorical(k, jnp.zeros(5)), jr.split(k).shape, jr.fold_in(k, 7), jr.gamma(k, 2.0), jr.randint(k, (), 0, 10), jr.bits(k, dtype=jnp.uint64)]
    return {
        "uniform_mean_var": [float(u.mean()), float(u.var())],
        "normal_mean_var": [float(z.mean()), float(z.var())],
        "distinct": int(jnp.unique(u).size),
        "api_ok": len(api),
        "draw1_ne_draw2": bool(jr.uniform(stream.draw(scope, 1)) != jr.uniform(stream.draw(scope, 2))),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--draws", default="4,32", help="draws per call")
    parser.add_argument("--envs", default="1,2048,16384")
    parser.add_argument("--steps", type=int, default=500)
    parser.add_argument("--rounds", type=int, default=7)
    parser.add_argument("--out", type=pathlib.Path)
    args = parser.parse_args()
    print(jax.__version__, jax.devices())

    key = jr.key(0)
    results = [sanity()]
    print(json.dumps(results[0]))
    for case, pattern in CASES.items():
        for n in map(int, args.draws.split(",")):
            kinds = [pattern[i % len(pattern)] for i in range(n)]
            base = {"case": case, "draws": n}
            for envs in map(int, args.envs.split(",")):
                calls = {name: env_loop(v, kinds, envs, args.steps) for name, v in VARIANTS.items()}
                row = base | {"envs": envs, "steps": args.steps, "mode": "jit"} | compare(calls, key, args.rounds, inner=3)
                results.append(row)
                print(json.dumps(row))
            eager = {name: lambda k, v=v: v(k, kinds) for name, v in VARIANTS.items()}
            row = base | {"envs": 1, "steps": 1, "mode": "eager"} | compare(eager, key, args.rounds, inner=20)
            results.append(row)
            print(json.dumps(row))

    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        meta = {"jax": jax.__version__, "devices": str(jax.devices())}
        args.out.write_text(json.dumps(meta | {"results": results}, indent=1))


if __name__ == "__main__":
    main()
