"""Checking a package with no decorators: the import hook and pytest --expex."""

import sys
import textwrap

import pytest

import expex
from expex._hook import _Finder

PKG = {
    "__init__.py": "",
    "core.py": """
        from dataclasses import dataclass
        import jax.numpy as jnp
        import expex
        from expex import f32

        def total[N](x: f32[N]) -> f32:
            return x.sum()

        def untyped(x):
            return x

        @expex.unchecked
        def skipped[N](x: f32[N]) -> f32[N]:
            return x[:1]

        @dataclass
        class Layer:
            w: f32

            def __call__[D](self, x: f32[D]) -> f32[D]:
                return self.w * x[:1]

            @staticmethod
            def zeros[N](n: N) -> f32[N]:
                return jnp.zeros(n + 1)
    """,
}


@pytest.fixture
def pkg(tmp_path, monkeypatch):
    root = tmp_path / "hookpkg"
    root.mkdir()
    for name, src in PKG.items():
        (root / name).write_text(textwrap.dedent(src))
    monkeypatch.syspath_prepend(str(tmp_path))
    monkeypatch.setenv("PYTHONPATH", str(tmp_path))
    yield "hookpkg"
    for m in [m for m in sys.modules if m.startswith("hookpkg")]:
        del sys.modules[m]
    sys.meta_path[:] = [f for f in sys.meta_path if not isinstance(f, _Finder)]


def test_import_hook(pkg):
    import jax.numpy as jnp

    expex.install_import_hook(pkg)
    from hookpkg import core

    assert core.total(jnp.ones(3)) == 3
    with pytest.raises(expex.ShapeError):
        core.total(jnp.ones((3, 2)))
    assert core.untyped(1) == 1 and not getattr(core.untyped, "__expex__", False)
    assert core.skipped(jnp.ones(3)).shape == (1,)
    layer = core.Layer(jnp.ones(()))
    with pytest.raises(expex.ShapeError, match="the result"):
        layer(jnp.ones(3))
    with pytest.raises(expex.ShapeError, match="the result"):
        core.Layer.zeros(2)


def test_pytest_option(pytester, pkg):
    pytester.makepyfile(
        """
        import jax.numpy as jnp
        import pytest, expex

        def test_checked():
            from hookpkg import core
            with pytest.raises(expex.ShapeError):
                core.total(jnp.ones((3, 2)))
        """
    )
    result = pytester.runpytest_subprocess("--expex", pkg, "-p", "no:cacheprovider")
    result.assert_outcomes(passed=1)
