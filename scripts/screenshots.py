"""
Regenerate the README screenshots.

Starts the app on its own port against the local cache and walks through every
tab the way a reader would: the data, a regime detector, The Bookshelf (a
balanced multi-asset portfolio) with its regime bands, holdings, risk and a
simulation, and its saved results compared with the S&P 500.

    uv run python scripts/screenshots.py

The Bookshelf, its saved results and the detector "US equities · macro" are
used if they are saved already (``scripts/seed_bookshelf.py``); otherwise they
are seeded first and removed again afterwards.

Needs the dev dependencies (playwright) and a browser:

    uv run python -m playwright install chromium

The local cache must hold the Global Multi-Asset + Synthetic Rates set from
2015, and the S&P 500 from 1990 for the detector.
"""

from __future__ import annotations

import re
import shutil
import subprocess
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import List, Set

ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / "docs" / "screenshots"
SAVED = ROOT / "saved_strategies"
PORT = 8599
BASE_URL = f"http://localhost:{PORT}"

VIEWPORT = {"width": 1680, "height": 1500}
SCALE = 2  # retina-ish, so text stays readable in the README

BOOK_NAME = "The Bookshelf"
DETECTOR_NAME = "US equities · macro"
#: The history the portfolio is meant to be loaded with (see seed_bookshelf).
HISTORY = "2015"
#: Shown on Data Inspection: small enough for the overview to read.
INSPECTION_SET = "Multi-asset (ETFs)"

# Streamlit's own chrome is not part of the app.
HIDE_CHROME = """
[data-testid="stToolbar"],
[data-testid="stDecoration"],
[data-testid="stStatusWidget"],
header[data-testid="stHeader"] {
    display: none !important;
    visibility: hidden !important;
}
"""


def wait_for_app(timeout: float = 120.0) -> None:
    deadline = time.time() + timeout
    while time.time() < deadline:
        try:
            with urllib.request.urlopen(f"{BASE_URL}/healthz", timeout=5) as response:
                if response.status == 200:
                    return
        except (urllib.error.URLError, OSError):
            time.sleep(1.0)
    raise RuntimeError("The app did not start in time.")


def _saved_files() -> Set[Path]:
    return {p for p in SAVED.rglob("*") if p.is_file()} if SAVED.exists() else set()


def ensure_demo_work() -> List[Path]:
    """
    Make sure The Bookshelf, its saved results and the detector exist. Returns
    whatever had to be created, so it can be removed again afterwards.
    """
    sys.path.insert(0, str(ROOT))
    from index_lib import library, runs
    from index_lib.regimes import spec as regime_spec

    have_book = library.template_path(BOOK_NAME).exists()
    have_run = any(r.name.startswith(BOOK_NAME) for r in runs.list_runs())
    have_detector = regime_spec.exists(DETECTOR_NAME)
    if have_book and have_run and have_detector:
        return []

    print("  seeding The Bookshelf (scripts/seed_bookshelf.py)")
    before = _saved_files()
    sys.path.insert(0, str(ROOT / "scripts"))
    import seed_bookshelf

    seed_bookshelf.main()
    created = sorted(_saved_files() - before)
    # A saved result is a folder of files; remove it whole.
    runs_dir = SAVED / "runs"
    folders = {p.parent for p in created if p.parent.parent == runs_dir}
    return [p for p in created if p.parent not in folders] + sorted(folders)


# ---------------------------------------------------------------------------
# Driving the app
# ---------------------------------------------------------------------------


def _settle(page, extra: int = 2_000) -> None:
    """Wait until the app has stopped running, then a moment for charts."""
    for _ in range(480):
        if not page.locator('[data-testid="stStatusWidgetRunningIcon"]').count():
            break
        page.wait_for_timeout(500)
    page.wait_for_timeout(extra)


def _visible(locator):
    found = [x for x in locator.all() if x.is_visible()]
    return found[0] if found else None


def _panel(page, label: str, *, open: bool) -> None:
    """Open or close an expander (a click only toggles, so look first)."""
    summary = _visible(page.locator("summary", has_text=label))
    if summary is None:
        return
    is_open = summary.evaluate("el => el.parentElement.open")
    if bool(is_open) != open:
        summary.click()
        page.wait_for_timeout(700)


def _choose(page, label: str, option: str, *, wait: int = 4_000) -> None:
    """Pick an option from a visible Streamlit selectbox (option: a prefix)."""
    try:
        box = _visible(page.locator('[data-testid="stSelectbox"]', has_text=label))
        if box is None:
            raise LookupError("no visible selectbox")
        box.click()
        page.wait_for_timeout(500)
        # Long lists are virtual: only the options in view exist, so filter.
        page.keyboard.type(option)
        page.wait_for_timeout(600)
        page.get_by_role("option", name=re.compile("^" + re.escape(option))).first.click()
        _settle(page, wait)
    except Exception as exc:
        page.keyboard.press("Escape")
        print(f"    (could not set {label!r} to {option!r}: {exc})")


def _click(page, selector: str, what: str, *, wait: int = 2_000) -> bool:
    try:
        # A view drawn in a fragment can appear a moment after the app idles.
        for _ in range(30):
            target = _visible(page.locator(selector))
            if target is not None:
                break
            page.wait_for_timeout(500)
        if target is None:
            raise LookupError("not on screen")
        target.click()
        _settle(page, wait)
        return True
    except Exception as exc:
        print(f"    (could not press {what}: {exc})")
        return False


def _popover(page, label: str) -> bool:
    """Open a popover by the start of its button's label."""
    return _click(
        page,
        f'[data-testid="stPopoverButton"]:has-text("{label}")',
        f"{label!r}",
        wait=1_200,
    )


def _shot(
    page, filename: str, *, section: str = "", top: bool = False, anchor=None
) -> None:
    """
    Capture the viewport, scrolled to one of the app's section headings, or
    to the top of the page.

    Anchors on the `section-header` elements the app emits. Page text is not a
    reliable anchor: tab labels collide with section names, and the contents of
    an st.dataframe are drawn on a canvas rather than put in the DOM.
    """
    _settle(page)
    # Park the pointer in the empty right margin: no hover highlights.
    page.mouse.move(VIEWPORT["width"] - 5, VIEWPORT["height"] - 5)
    if anchor is not None:
        # An element to put at the top, for views without a section heading.
        anchor.evaluate("el => el.scrollIntoView({block: 'start', behavior: 'instant'})")
        page.wait_for_timeout(2_500)
    elif section:
        heading = _visible(page.locator(".section-header", has_text=section))
        if heading is None:
            print(f"    (no section called {section!r})")
        else:
            # Streamlit scrolls an inner container, not the window.
            heading.evaluate(
                "el => el.scrollIntoView({block: 'start', behavior: 'instant'})"
            )
            page.wait_for_timeout(2_500)
    elif top:
        page.locator('[data-testid="stTab"]').first.evaluate(
            "el => el.scrollIntoView({block: 'start', behavior: 'instant'})"
        )
        page.wait_for_timeout(1_000)
    page.screenshot(path=str(OUTPUT / filename))
    print(f"  captured {filename}")


def capture() -> None:
    from playwright.sync_api import sync_playwright

    OUTPUT.mkdir(parents=True, exist_ok=True)

    with sync_playwright() as playwright:
        browser = playwright.chromium.launch()
        page = browser.new_page(viewport=VIEWPORT, device_scale_factor=SCALE)
        page.goto(BASE_URL, wait_until="networkidle")

        # Inactive tabs are rendered but hidden, so wait on the sidebar, which
        # is always visible, and then on a chart having drawn.
        page.wait_for_selector('[data-testid="stSidebar"]', timeout=180_000)
        page.wait_for_selector(".js-plotly-plot", state="attached", timeout=180_000)
        _settle(page, 4_000)
        page.add_style_tag(content=HIDE_CHROME)

        def tab(label: str) -> None:
            page.get_by_role("tab", name=label).click()
            _settle(page)
            page.locator('[data-testid="stTab"]').first.evaluate(
                "el => el.scrollIntoView({block: 'start', behavior: 'instant'})"
            )

        def pill(label: str) -> None:
            """Views are segmented controls, exposed as radios, not tabs."""
            # A popover left open would catch the click.
            page.keyboard.press("Escape")
            page.wait_for_timeout(300)
            button = _visible(page.get_by_role("radio", name=label, exact=True))
            if button is None:
                print(f"    (could not open {label!r})")
                return
            button.click()
            _settle(page)

        # The sidebar first: the history the portfolio needs, a small set for
        # the data views, and the regime bands every later chart carries.
        _panel(page, "Settings", open=True)
        _choose(page, "History from", HISTORY)
        _choose(page, "Asset set", INSPECTION_SET)
        _choose(page, "Detector", DETECTOR_NAME)

        # ---- Data Inspection --------------------------------------------
        tab("Data Inspection")
        pill("Summary & Data")
        pill("Overview")
        # The reruns above can draw the panel closed again, so open it once more.
        _panel(page, "Settings", open=True)
        _shot(page, "settings.png")
        _panel(page, "Settings", open=False)  # the sidebar stays quiet
        _shot(page, "universe.png")
        pill("Correlation")
        _shot(page, "universe_correlation.png")

        pill("Rates")
        for view, filename in (
            ("Snapshot", "rates.png"),
            ("Over time", "rates_surface.png"),
            ("Factors", "rates_factors.png"),
            ("Moves", "rates_moves.png"),
        ):
            pill(view)
            _shot(page, filename)
        _choose(page, "Curve", "EUR AAA government")
        pill("Snapshot")
        _shot(page, "rates_eur.png")

        pill("FX")
        _shot(page, "fx.png")
        pill("Macro")
        _shot(page, "macro.png")

        # ---- Regimes ---------------------------------------------------------
        tab("Regimes")
        if _popover(page, "Load detector"):
            _choose(page, "Saved detectors", DETECTOR_NAME, wait=1_000)
            _click(page, ".st-key-rg_load button", "Load", wait=4_000)
            page.keyboard.press("Escape")
        pill("Overview")
        _shot(page, "regimes.png", top=True)
        if _popover(page, "8 inputs"):
            _shot(page, "regimes_build.png", top=True)
            page.keyboard.press("Escape")
            _settle(page, 800)
        pill("Regimes")
        _shot(page, "regimes_profile.png", section="What each regime looks like")
        pill("Inputs")
        _shot(page, "regimes_inputs.png", section="Inputs over time")
        pill("Robustness")
        _shot(page, "regimes_robustness.png", top=True)

        # ---- Strategy Forge ----------------------------------------------
        tab("Strategy Forge")
        if _popover(page, "Load strategy"):
            _choose(page, "Saved strategies", BOOK_NAME, wait=1_000)
            # Loading switches the asset set, so the whole page reloads.
            _click(page, ".st-key-lib_load button", "Load", wait=8_000)
            page.keyboard.press("Escape")
        tab("Strategy Forge")
        _click(page, ".st-key-forge_run button", "Run backtest", wait=6_000)
        pill("Performance")
        _shot(page, "strategy_forge.png", top=True)
        _shot(page, "forge_by_regime.png", section="By regime")

        pill("Holdings")
        _shot(page, "holdings.png", top=True)
        pill("International equity")
        _shot(page, "holdings_sleeve.png", top=True)
        pill("Currency")
        _shot(page, "holdings_currency.png", top=True)

        pill("Risk")
        _shot(page, "strategy_diagnostics.png", top=True)
        pill("Overlay")
        # The overlay's charts sit below the fold; start at the view's pills.
        _shot(
            page,
            "forge_overlay.png",
            anchor=_visible(page.get_by_role("radio", name="Overlay", exact=True)),
        )

        pill("Simulation")
        _click(page, ".st-key-mc_run button", "Run (simulation)", wait=4_000)
        _shot(page, "monte_carlo.png", top=True)

        # ---- Compare -------------------------------------------------------
        # The Bookshelf's saved results are preselected as the newest.
        tab("Compare")
        try:
            page.locator(".st-key-cmp_benchmarks").first.click()
            page.keyboard.type("SPY")
            page.wait_for_timeout(800)
            page.get_by_role("option", name=re.compile(r"^SPY ·")).first.click()
            page.keyboard.press("Escape")
            _settle(page, 4_000)
        except Exception as exc:
            page.keyboard.press("Escape")
            print(f"    (could not add SPY: {exc})")
        pill("Overview")
        _shot(page, "compare.png", top=True)
        pill("Drawdowns")
        _shot(page, "compare_drawdowns.png", top=True)
        pill("By regime")
        _shot(page, "compare_by_regime.png", top=True)

        browser.close()


def main() -> int:
    print("Checking the demo work...")
    created = ensure_demo_work()

    print(f"Starting the app on port {PORT}...")
    server = subprocess.Popen(
        [
            sys.executable,
            "-m",
            "streamlit",
            "run",
            "app.py",
            "--server.port",
            str(PORT),
            "--server.headless",
            "true",
        ],
        cwd=str(ROOT),
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )

    try:
        wait_for_app()
        print("Capturing...")
        capture()
    finally:
        server.terminate()
        try:
            server.wait(timeout=20)
        except subprocess.TimeoutExpired:
            server.kill()

        if created:
            print("Removing the demo work it seeded...")
        for path in created:
            if path.is_dir():
                shutil.rmtree(path, ignore_errors=True)
            elif path.exists():
                path.unlink()

    print(f"Done. Screenshots are in {OUTPUT.relative_to(ROOT)}.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
