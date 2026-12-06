"""Real-browser integration tests."""

import shutil

import pytest

from sopel_ai.browser.worker import BrowserConfig, BrowserPool

pytestmark = [pytest.mark.browser, pytest.mark.online]


def test_real_firefox_opens_page() -> None:
    firefox = shutil.which("firefox")
    geckodriver = shutil.which("geckodriver")
    assert firefox, "Firefox is required for the browser test"
    assert geckodriver, "geckodriver is required for the browser test"

    pool = BrowserPool(
        BrowserConfig(
            engine="firefox",
            headless=True,
            timeout=20,
            block_private=False,
            binary_path=firefox,
            driver_path=geckodriver,
        )
    )
    try:
        page = pool.get("real-browser").submit("open", "https://example.com").result(30)
    finally:
        pool.close()

    assert "Example Domain" in page
