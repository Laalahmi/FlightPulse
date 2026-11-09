from playwright.sync_api import sync_playwright

URL = (
    "https://www.transtats.bts.gov/DL_SelectFields.aspx"
    "?QO_fu146_anzr=b0-gvzr&gnoyr_VQ=FGJ"
)

with sync_playwright() as p:
    browser = p.chromium.launch(headless=False)
    page = browser.new_page(accept_downloads=True)

    page.goto(URL, wait_until="domcontentloaded", timeout=60000)

    print("\nPAGE TITLE:", page.title())

    print("\n=== DROPDOWNS ===")
    for element in page.locator("select").all():
        print({
            "id": element.get_attribute("id"),
            "name": element.get_attribute("name"),
            "options": element.locator("option").all_text_contents()[:10]
        })

    print("\n=== BUTTONS ===")
    for element in page.locator(
        "button, input[type='submit'], input[type='button']"
    ).all():
        print({
            "id": element.get_attribute("id"),
            "name": element.get_attribute("name"),
            "value": element.get_attribute("value"),
            "text": element.inner_text()
        })

    print("\n=== CHECKBOXES ===")
    for element in page.locator("input[type='checkbox']").all():
        print({
            "id": element.get_attribute("id"),
            "name": element.get_attribute("name"),
            "checked": element.is_checked()
        })

    input("\nPress Enter to close the browser...")
    browser.close()