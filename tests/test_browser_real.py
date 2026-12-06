"""Real-browser integration tests."""

import shutil

import pytest

from sopel_ai.browser.worker import (
    BrowserConfig,
    BrowserPool,
    _create_driver,
)

pytestmark = [pytest.mark.browser, pytest.mark.online]


def test_real_firefox_driver_opens_page() -> None:
    firefox = shutil.which("firefox")
    geckodriver = shutil.which("geckodriver")
    assert firefox, "Firefox is required for the browser test"
    assert geckodriver, "geckodriver is required for the browser test"

    driver = _create_driver(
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
        driver.get("https://example.com")
        assert "Example Domain" in driver.title
    finally:
        driver.quit()


def test_real_firefox_worker_opens_page() -> None:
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
        page = (
            pool.get("real-firefox")
            .submit("open", "https://example.com")
            .result(pool.command_timeout)
        )
    finally:
        pool.close()

    assert "Example Domain" in page


def test_real_chromium_pool_opens_page() -> None:
    chrome = shutil.which("chrome")
    chromedriver = shutil.which("chromedriver")
    assert chrome, "Chromium is required for the browser test"
    assert chromedriver, "chromedriver is required for the browser test"

    pool = BrowserPool(
        BrowserConfig(
            engine="chromium",
            headless=True,
            timeout=20,
            block_private=False,
            binary_path=chrome,
            driver_path=chromedriver,
        )
    )
    try:
        page = (
            pool.get("real-browser")
            .submit("open", "https://example.com")
            .result(pool.command_timeout)
        )
    finally:
        pool.close()

    assert "Example Domain" in page
