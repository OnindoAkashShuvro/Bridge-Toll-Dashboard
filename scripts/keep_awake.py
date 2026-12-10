"""Open the dashboard in a headless browser so Streamlit Community Cloud counts a visit.

If the app has gone to sleep, click its wake-up button and wait until the app has loaded.
Run by .github/workflows/keep-awake.yml; locally:  python scripts/keep_awake.py
"""
import os
import sys

from playwright.sync_api import sync_playwright

URL = os.environ.get("APP_URL", "https://bridge-toll-dashboard-go2qmei69e7djj2b8uys7y.streamlit.app/")
WAKE_TEXT = "get this app back up"


def main():
    with sync_playwright() as p:
        browser = p.chromium.launch()
        page = browser.new_page()
        page.goto(URL, wait_until="domcontentloaded", timeout=120_000)
        page.wait_for_timeout(15_000)
        wake = page.get_by_role("button", name=WAKE_TEXT, exact=False)
        if wake.count():
            print("App was asleep: waking it.")
            wake.first.click()
            page.wait_for_timeout(120_000)          # the container restarts and installs packages
        else:
            print("App was awake.")
        # the app itself runs inside an iframe on *.streamlit.app; wait for its first heading
        ok = False
        for frame in page.frames:
            try:
                frame.wait_for_selector("h1", timeout=60_000)
                ok = True
                break
            except Exception:
                continue
        print("App loaded." if ok else "App did not finish loading in time.")
        browser.close()
        return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
