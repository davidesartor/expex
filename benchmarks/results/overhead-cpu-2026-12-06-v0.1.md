# CPU per-call overhead, 2026-12-06 (v0.1)

The overhead benchmark alone, with 40 rounds (each round times 100 calls), right after [cpu-2026-12-06-v0.1.md](cpu-2026-12-06-v0.1.md) on the same 4-core VM (load average 1.7 at the start). The design page's overhead table quotes this file. It was taken at commit afa9e83, which differs from the c1e7fab of the port run only in `CHANGELOG.md`. The run wrote its JSON to a scratch path (the command below) and it was copied here unchanged.

**CPU**: Intel(R) Xeon(R) Processor @ 2.10GHz (4 of 4 cores usable). JAX 0.12.1 (jaxlib 0.12.1), Python 3.14.6, expex afa9e8347; 2026-12-06 00:54:58 UTC; load average at start 1.7.

`python benchmarks/run.py --only overhead --rounds 40 --out /tmp/claude-0/-home-user-vigilant-barnacle/14d1b9c2-9aac-5b63-8a13-d26ab83479fc/scratchpad/overhead-final.json` (0.2 min)

Per-call overhead of expex against the same thing written in plain JAX (default):

| Case | Plain JAX | expex | expex − JAX | Ratio |
|---|---|---|---|---|
| typed eager call <sub>f(x: f32[B, D], w: f32[D, D]) returning x</sub> | 0.0 us (IQR 6%) | 5.7 us (IQR 4%) | +5.7 us | 179.41x |
| jitted call <sub>x @ w, 4 x 8</sub> | 5.9 us (IQR 3%) | 5.9 us (IQR 4%) | +0.0 us | 1.00x |
| jitted method <sub>x * self.w on a struct</sub> | 6.3 us (IQR 3%) | 6.4 us (IQR 3%) | +0.0 us | 1.00x |
| donate step <sub>donate="auto" vs donate_argnums=0, per step</sub> | 4.1 us (IQR 27%) | 5.2 us (IQR 27%) | +1.1 us | 1.26x |
| eager vectorize <sub>2x + 1 over 16 rows, not jitted</sub> | 325.0 us (IQR 19%) | 22.7 us (IQR 72%) | -302.3 us | 0.07x |

Best of N interleaved runs, each after a warm-up, ending in `block_until_ready`. Speedup = original time / port time (above 1: the port is faster); the range pairs the original's quartiles with the port's opposite ones. Compile = trace + lower + XLA compile from cold caches, best of the repeats; * = estimated as first call minus the median call (for callables that are not one `jax.jit`).
