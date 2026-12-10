"""PNG export: the figure's SVG screenshotted with Playwright or a headless Chromium, or the
display list drawn again with matplotlib when no browser is installed."""

import math
import os
import shutil
import subprocess
import tempfile
from pathlib import Path
from typing import Any

from ...core.annotations.errors import coded
from .layout import _Figure
from .svg import COLORS, FONTS, _head, _svg


def _chrome() -> str | None:
    """A Chromium or Chrome binary to take screenshots with, if one is installed."""
    for name in ("chromium", "chromium-browser", "google-chrome", "google-chrome-stable", "chrome", "headless_shell"):
        if path := shutil.which(name):
            return path
    roots = [os.environ.get("PLAYWRIGHT_BROWSERS_PATH", ""), str(Path.home() / ".cache" / "ms-playwright")]
    for root in filter(None, roots):
        for pattern in ("chromium_headless_shell-*/*/chrome-headless-shell", "chromium-*/*/chrome"):
            found = sorted(Path(root).glob(pattern))
            if found:
                return str(found[-1])
    return None


def _png(fig: "_Figure", path: Path, theme: str = "light", scale: float = 2.0) -> None:
    """Rasterise the figure in ``theme``: with Playwright, else a headless Chromium, else matplotlib."""
    svg, w, h = _svg(fig.cv, fig.w, fig.h), fig.w, fig.h
    bg = COLORS["bg"][theme == "dark"]
    page = f'<!doctype html><html data-theme="{theme}"><body style="margin:0;background:{bg}">{svg}</body></html>'
    size = (math.ceil(w), math.ceil(h))
    sync_playwright: Any = None
    try:
        import playwright.sync_api as _pw  # type: ignore[import-not-found, unused-ignore]

        sync_playwright = _pw.sync_playwright
    except ImportError:
        pass
    if sync_playwright is not None:
        try:
            with sync_playwright() as p:
                browser = p.chromium.launch()
                tab = browser.new_page(viewport={"width": size[0], "height": size[1]}, device_scale_factor=scale,
                                       color_scheme=theme)  # fmt: skip
                tab.set_content(page)
                tab.screenshot(path=str(path), full_page=True)
                browser.close()
            return
        except Exception:
            pass
    if (chrome := _chrome()) is not None:
        with tempfile.TemporaryDirectory(prefix="expex-diagram-") as tmp:
            src = Path(tmp) / "diagram.html"
            src.write_text(page, encoding="utf-8")
            out = Path(tmp) / "shot.png"
            cmd = [chrome, "--headless", "--no-sandbox", "--disable-gpu", "--hide-scrollbars", "--mute-audio",
                   f"--force-device-scale-factor={scale}", f"--window-size={size[0]},{size[1]}",
                   f"--screenshot={out}", src.as_uri()]  # fmt: skip
            try:
                subprocess.run(cmd, capture_output=True, timeout=120, check=False)
            except (OSError, subprocess.TimeoutExpired):
                pass
            if out.exists() and out.stat().st_size:
                shutil.copyfile(out, path)
                return
    try:
        import matplotlib  # noqa: F401  # pyright: ignore[reportMissingImports]  # optional
    except ImportError:
        raise coded("EX708", RuntimeError(
            "saving a PNG needs a browser to draw the SVG (Playwright, or Chromium / Chrome on the PATH) "
            "or matplotlib; none was found. Save an .svg or .html instead."
        )) from None
    _png_matplotlib(fig, path, theme, scale)


def _png_matplotlib(fig: "_Figure", path: Path, theme: str, scale: float) -> None:
    """Draw the display list again with matplotlib: same layout, its own fonts (the fallback without a browser)."""
    import matplotlib  # pyright: ignore[reportMissingImports]  # optional: the PNG fallback

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt  # pyright: ignore[reportMissingImports]
    from matplotlib.patches import FancyBboxPatch, Polygon  # pyright: ignore[reportMissingImports]

    col = lambda k: COLORS[k][theme == "dark"]
    dpi = 96 * scale
    f = plt.figure(figsize=(fig.w / 96, fig.h / 96), dpi=dpi)
    ax = f.add_axes((0, 0, 1, 1))
    ax.set_xlim(0, fig.w)
    ax.set_ylim(fig.h, 0)
    ax.axis("off")
    f.patch.set_facecolor(col("bg"))
    z = 1
    for op in fig.cv.ops:
        z += 1
        if op[0] == "rect":
            _, x, y, w, h, fill, stroke, sw, r, dash = op
            r = min(r, w / 2, h / 2)
            ax.add_patch(FancyBboxPatch((x + r, y + r), max(w - 2 * r, 0.01), max(h - 2 * r, 0.01),
                                        boxstyle=f"round,pad={r}", facecolor=col(fill),
                                        edgecolor=col(stroke) if stroke else "none", linewidth=sw * 0.75,
                                        linestyle=(0, (4, 2.5)) if dash else "-", zorder=z))  # fmt: skip
        elif op[0] == "text":
            _, x, y, runs, anchor, _ = op
            text = "".join(t for t, _ in runs)
            size, weight, italic, mono, color = FONTS[runs[0][1]]
            ax.text(x, y, text, ha={"middle": "center", "start": "left", "end": "right"}[anchor], va="baseline",
                    fontsize=size * 0.75, fontweight="bold" if weight >= 600 else "normal",
                    style="italic" if italic else "normal", family="monospace" if mono else "sans-serif",
                    color=col(color), zorder=z)  # fmt: skip
        elif op[0] == "line":
            _, pts, stroke, sw, dash, _ = op
            ax.plot([p[0] for p in pts], [p[1] for p in pts], color=col(stroke), linewidth=sw * 0.75,
                    linestyle=(0, (4, 2.5)) if dash else "-", zorder=z, solid_capstyle="butt")  # fmt: skip
        elif op[0] == "head":
            ax.add_patch(Polygon(_head(op), closed=True, facecolor=col(op[5]), edgecolor="none", zorder=z))
    f.savefig(path, dpi=dpi, facecolor=col("bg"))
    plt.close(f)
