# CPU per-call overhead, 2026-12-06 (v0.4)

The overhead benchmark alone, with 40 rounds (each round times 100 calls), on the same 4-core VM as [overhead-cpu-2026-12-06-v0.1.md](overhead-cpu-2026-12-06-v0.1.md), after the 0.4.0 work was ported onto the 0.3.0 line. There, an `@expex.fn` is compiled by expex on its first call (`expex.config.jit`) and stays an `Fn`, whose dispatch checks for traced arguments and the settings in effect; in the v0.1 run, `jit=True` returned `jax.jit` itself. The "typed eager call" row is a default `@expex.fn` call, which that dispatch also handles. The run wrote its JSON to a scratch path (the command below) and it was copied here unchanged.

**CPU**: Intel(R) Xeon(R) Processor @ 2.10GHz (4 of 4 cores usable). JAX 0.12.1 (jaxlib 0.12.1), Python 3.14.6, expex 7c96db257; 2026-12-06 09:32:10 UTC; load average at start 2.2.

`python benchmarks/run.py --only overhead --rounds 40 --out /tmp/claude-0/-home-user-vigilant-barnacle/14d1b9c2-9aac-5b63-8a13-d26ab83479fc/scratchpad/bench/overhead-final.json` (0.1 min)

Per-call overhead of expex against the same thing written in plain JAX (default):

| Case | Plain JAX | expex | expex − JAX | Ratio |
|---|---|---|---|---|
| typed eager call <sub>f(x: f32[B, D], w: f32[D, D]) returning x</sub> | 0.0 us (IQR 7%) | 11.4 us (IQR 5%) | +11.4 us | 362.54x |
| jitted call <sub>x @ w, 4 x 8</sub> | 4.5 us (IQR 4%) | 6.2 us (IQR 3%) | +1.6 us | 1.36x |
| jitted method <sub>x * self.w on a struct</sub> | 6.4 us (IQR 1%) | 10.6 us (IQR 2%) | +4.3 us | 1.67x |
| donate step <sub>donate=("state",) vs donate_argnums=0, per step</sub> | 5.0 us (IQR 20%) | 7.2 us (IQR 23%) | +2.2 us | 1.44x |
| eager vectorize <sub>2x + 1 over 16 rows, not jitted</sub> | 323.3 us (IQR 12%) | 22.8 us (IQR 88%) | -300.5 us | 0.07x |

Best of N interleaved runs, each after a warm-up, ending in `block_until_ready`. Speedup = original time / port time (above 1: the port is faster); the range pairs the original's quartiles with the port's opposite ones. Compile = trace + lower + XLA compile from cold caches, best of the repeats; * = estimated as first call minus the median call (for callables that are not one `jax.jit`).
