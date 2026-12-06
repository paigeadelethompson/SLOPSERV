"""Opt-in tests that launch a real browser."""

import shutil

import pytest

from sopel_ai.browser.worker import BrowserConfig, BrowserPool

pytestmark = [pytest.mark.browser, pytest.mark.online]


def _firefox_ready() -> bool:
    return bool(shutil.which("firefox") and shutil.which("geckodriver"))


@pytest.mark.skipif(not _firefox_ready(), reason="Firefox/geckodriver not installed")
def test_real_firefox_opens_page() -> None:
    pool = BrowserPool(
        BrowserConfig(
            engine="firefox",
            headless=True,
            timeout=20,
            block_private=False,
        )
    )
    try:
        page = pool.get("real-browser").submit("open", "https://example.com").result(30)
    finally:
        pool.close()

    assert "Example Domain" in page
