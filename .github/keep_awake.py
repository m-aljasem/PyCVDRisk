"""Open the Streamlit demo in a headless browser; wake it if it is asleep; fail if the app does not load."""
import os
import re
import sys

from playwright.sync_api import sync_playwright

URL = "https://pycvdrisk.streamlit.app/"
APP_TEXT = re.compile("PyCVDRisk", re.I)  # shown by the app itself (inside Streamlit Cloud's iframe)


def app_loaded(page):
    for frame in page.frames:
        try:
            if frame.get_by_text(APP_TEXT).count():
                return True
        except Exception:
            pass
    return False


with sync_playwright() as p:
    browser = p.chromium.launch(channel=os.environ.get("BROWSER_CHANNEL") or None)
    page = browser.new_page()
    page.goto(URL, wait_until="domcontentloaded", timeout=120_000)
    page.wait_for_timeout(15_000)
    wake = page.get_by_role("button", name=re.compile("get this app back up", re.I))
    if wake.count():
        print("asleep: waking it")
        wake.first.click()
    for _ in range(36):  # up to 6 minutes for a cold start
        if app_loaded(page):
            print("app is up")
            browser.close()
            sys.exit(0)
        page.wait_for_timeout(10_000)
    page.screenshot(path="keep_awake.png", full_page=True)
    browser.close()
    sys.exit("the app did not load within 6 minutes (see the keep_awake.png artifact)")
