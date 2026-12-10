"""`expex.tools.tune` on the ports: which lowering-pass settings are fastest on this device, against the defaults.

    python benchmarks/tune.py                                   # NeRF render, ViT gradient, Llama forward, Mamba generation
    python benchmarks/tune.py --only nerf/render,vit/gradient --rounds 20
    python benchmarks/tune.py --out results/tune-cpu.md

Each port's measure (as `run.py` times it, on the device's default config) is
wrapped in an `@expex.fn` and given to `expex.tools.tune` in its own process; the
tables are printed and written to `--out` (markdown).
"""

import argparse
import pathlib
import subprocess
import sys
import time

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

DEFAULT = ["nerf/render", "vit/gradient", "llama/forward", "mamba/generate"]


def worker(spec: str, rounds: int) -> None:
    import importlib
    from typing import Any

    import jax

    import expex

    port, measure = spec.split("/")
    module = importlib.import_module(f"ports.{port}")
    kind = "gpu" if jax.default_backend() == "gpu" else "cpu"
    config = module.DEFAULTS[kind][0]
    (m,) = [m for m in module.setup(dict(module.CONFIGS[config])) if m.name == measure]
    inner = getattr(m.port.call, "__wrapped__", m.port.call)

    def run(args: Any) -> Any:
        return inner(*args)

    run.__qualname__ = run.__name__ = f"{port}_{measure}"
    f = expex.fn(convert=False, prove=False)(run)
    t = time.perf_counter()
    result = expex.tools.tune(f, tuple(m.port.args), rounds=rounds)
    print(f"### {spec} ({config} config; tuned in {time.perf_counter() - t:.0f} s)\n")
    print("```")
    print(result)
    print("```")
    print(f"\nchosen: {result.chosen}; default: {result.default}\n", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--only", help="comma-separated port/measure (default: " + ",".join(DEFAULT) + ")")
    parser.add_argument("--rounds", type=int, default=10)
    parser.add_argument("--out", help="write the tables to this markdown file")
    parser.add_argument("--worker", help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.worker:
        worker(args.worker, args.rounds)
        return
    specs = args.only.split(",") if args.only else DEFAULT
    out = []
    for spec in specs:
        r = subprocess.run([sys.executable, __file__, "--worker", spec, "--rounds", str(args.rounds)],
                           capture_output=True, text=True)  # fmt: skip
        text = r.stdout if r.returncode == 0 else f"### {spec}\n\nfailed:\n```\n{r.stderr[-3000:]}\n```\n"
        print(text, flush=True)
        out.append(text)
    if args.out:
        path = pathlib.Path(args.out)
        if not path.is_absolute() and not path.parent.exists() and (HERE / path).parent.exists():
            path = HERE / path
        path.write_text("# `expex.tools.tune` on the ports\n\n" + "\n".join(out))


if __name__ == "__main__":
    main()
