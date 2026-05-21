from playwright.sync_api import sync_playwright

url = "https://example.com"

with sync_playwright() as p:
    browser = p.chromium.launch(headless=True)
    page = browser.new_page()

    page.goto(url)

    # wait for JS to load content
    page.wait_for_load_state("networkidle")

    content = page.inner_text("body")

    print(content)

    browser.close()