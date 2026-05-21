"""
Irembo Service Scraper  —  Click-Through Edition
==================================================
Strategy:
  1. Login once.
  2. Open the all-services page, scroll until every service card is visible.
  3. Collect the clickable service card names.
  4. For each card:
       a. Return to the all-services page and click that card.
       b. Navigate every screen (LLM decides what to click next).
       c. Record fields, instructions, documents, eligibility, fee, time.
  5. Write supporting_document.txt + services_fields.json.

No URL extraction or URL guessing anywhere.

Requirements
------------
  pip install playwright anthropic python-dotenv
  playwright install chromium

Usage
-----
  python scrape_irembo.py
"""

import asyncio
import json
import os
import re
import time
from pathlib import Path

from anthropic import Anthropic
from playwright.async_api import async_playwright, TimeoutError as PWTimeout
from dotenv import load_dotenv

load_dotenv()

# ── Config ────────────────────────────────────────────────────────────────────
BASE_URL       = "https://irembo.gov.rw"
ALL_SERVICES   = f"{BASE_URL}/home/citizen/all_services"
OUTPUT_TXT     = "supporting_document.txt"
OUTPUT_JSON    = "services_fields.json"
SCREENSHOT_DIR = Path("screenshots")
MAX_SERVICES   = 200
MAX_STEPS      = 15
HEADLESS       = False
NAV_TIMEOUT    = 40_000
PAUSE          = 1_200

LOGIN_PHONE    = os.getenv("LOGIN_PHONE",    "0780465060")
LOGIN_PASSWORD = os.getenv("LOGIN_PASSWORD", "Nileo*01")
LLM_API_KEY    = os.getenv("LLM_API_KEY")
LLM_BASE_URL   = os.getenv("LLM_BASE_URL",  "https://ai-gateway.andrew.cmu.edu")
MODEL          = "claude-sonnet-4-20250514-v1:0"

SCREENSHOT_DIR.mkdir(exist_ok=True)
client = Anthropic(api_key=LLM_API_KEY, base_url=LLM_BASE_URL)


# ── LLM helper ────────────────────────────────────────────────────────────────
def llm_json(system: str, user: str, max_tokens: int = 2048):
    resp = client.messages.create(
        model=MODEL,
        max_tokens=max_tokens,
        system=system,
        messages=[{"role": "user", "content": user}],
    )
    raw = resp.content[0].text.strip()
    cleaned = re.sub(r"^```[a-z]*\n?", "", raw)
    cleaned = re.sub(r"\n?```$", "", cleaned.strip())
    try:
        return json.loads(cleaned)
    except json.JSONDecodeError:
        m = re.search(r"(\{.*\}|\[.*\])", cleaned, re.DOTALL)
        if m:
            return json.loads(m.group(1))
        raise ValueError(f"LLM returned non-JSON:\n{raw[:300]}")


# ══════════════════════════════════════════════════════════════════════════════
# PROMPT
# ══════════════════════════════════════════════════════════════════════════════

SCREEN_READER_SYSTEM = """
You are an expert at reading Irembo (Rwanda's e-government portal) screens.
Extract ALL information a citizen needs when filling in this service application.

Return ONLY a JSON object with these keys:

{
  "screen_type": "<landing|applicant|form|login|confirm|unknown>",
  "screen_title": "<short descriptive title of this screen>",

  "fields": [
    {
      "label": "<field label, no trailing * or :>",
      "type": "<text|number|date|dropdown|radio|checkbox|file|phone|email|textarea>",
      "required": true or false,
      "options": ["<option1>", "<option2>"],
      "hint": "<placeholder or helper text, empty string if none>"
    }
  ],

  "instructions": ["<any instruction, warning, or note shown on this page>"],
  "documents_required": ["<every document the user must upload or present>"],
  "eligibility": ["<every eligibility condition mentioned>"],
  "fee": "<fee amount as shown, or empty string>",
  "processing_time": "<processing time as shown, or empty string>",

  "action": "<click_button|select_option|fill_and_next|done|login|skip>",
  "target_text": "<exact visible text of the button/element to click next>",
  "reasoning": "<one sentence>"
}

Field rules:
- Include only data-entry fields (text inputs, selects, radios, checkboxes for data, file uploads).
- Exclude buttons, page titles, decorative elements, and terms-acceptance checkboxes.
- options[]: populate only for dropdown / radio / checkbox fields; use [] otherwise.
- hint: copy placeholder or helper text verbatim; "" if absent.

Action rules:
- landing page   → action="click_button",   target_text=<Apply/Start/Apply Now label>
- applicant page → action="select_option",  target_text="Myself"
- form page      → action="fill_and_next",  target_text=<Next/Continue button label>
- confirm page   → action="done"
- login page     → action="login"
- unrecognised   → action="skip",           target_text=<most likely forward button>
"""


# ── Page helpers ──────────────────────────────────────────────────────────────
def _clean(t: str) -> str:
    return re.sub(r"\s+", " ", (t or "")).strip()


async def page_text(page, chars: int = 10_000) -> str:
    try:
        return _clean(await page.locator("body").inner_text())[:chars]
    except Exception:
        return ""


async def interactive_elements(page, chars: int = 8_000) -> str:
    try:
        dump = await page.evaluate(r"""
        () => {
            const sel = 'label,input,select,textarea,button,a[href],legend,'
                      + 'h1,h2,h3,h4,[role="radio"],[role="tab"],[role="button"]';
            const out = [];
            for (const el of document.querySelectorAll(sel)) {
                const tag  = el.tagName.toLowerCase();
                const type = el.getAttribute('type') || '';
                if (tag === 'input' && type === 'hidden') continue;
                const txt  = (el.innerText || el.value || el.placeholder || '').trim().replace(/\s+/g, ' ');
                const name = el.getAttribute('name') || el.getAttribute('id') || '';
                const ph   = el.getAttribute('placeholder') || '';
                const aria = el.getAttribute('aria-label') || '';
                if (!txt && !ph && !aria) continue;
                out.push(`<${tag} type="${type}" name="${name}" ph="${ph}" aria="${aria}">${txt}</${tag}>`);
            }
            return out.join('\n');
        }
        """)
        return (dump or "")[:chars]
    except Exception:
        return ""


async def snap(page, label: str):
    try:
        p = SCREENSHOT_DIR / f"{label}_{int(time.time())}.png"
        await page.screenshot(path=str(p), full_page=False)
    except Exception:
        pass


async def wait_stable(page, old_url: str = ""):
    if old_url:
        try:
            await page.wait_for_function(
                f"() => location.href !== {json.dumps(old_url)}",
                timeout=6_000,
            )
        except Exception:
            pass
    try:
        await page.wait_for_load_state("networkidle", timeout=NAV_TIMEOUT)
    except Exception:
        pass
    await page.wait_for_timeout(PAUSE)


async def set_english(page):
    try:
        url = page.url
        if "lang=en" not in url:
            sep = "&" if "?" in url else "?"
            await page.goto(url + sep + "lang=en",
                            timeout=NAV_TIMEOUT, wait_until="domcontentloaded")
            await page.wait_for_timeout(600)
    except Exception:
        pass
    for sel in ["a:has-text('English')", "button:has-text('English')",
                "[class*='lang'] a:has-text('EN')"]:
        try:
            el = page.locator(sel).first
            if await el.count() > 0 and await el.is_visible():
                await el.click()
                await page.wait_for_timeout(600)
                break
        except Exception:
            pass


# ── Auth ──────────────────────────────────────────────────────────────────────
async def do_login(page) -> bool:
    try:
        phone_sel = (
            "input[type='tel'], input[name='phone'], input[name='username'], "
            "input[placeholder*='phone' i], input[placeholder*='number' i]"
        )
        phone = page.locator(phone_sel).first
        if await phone.count() == 0 or not await phone.is_visible():
            return False
        await phone.fill(LOGIN_PHONE)
        pw = page.locator("input[type='password']").first
        if await pw.count() > 0:
            await pw.fill(LOGIN_PASSWORD)
        await page.locator("button[type='submit']").first.click()
        await page.wait_for_load_state("networkidle", timeout=NAV_TIMEOUT)
        await page.wait_for_timeout(PAUSE)
        print("   [Auth] Logged in")
        return True
    except Exception as e:
        print(f"   [Auth] Login failed: {e}")
        return False


async def login_once(context) -> bool:
    page = await context.new_page()
    print("[Auth] Logging in...")
    for url in [f"{BASE_URL}/login", f"{BASE_URL}/home/auth/login"]:
        try:
            await page.goto(url, timeout=NAV_TIMEOUT, wait_until="domcontentloaded")
            await page.wait_for_timeout(600)
            if await do_login(page):
                await snap(page, "login_ok")
                await page.close()
                return True
        except Exception:
            pass
    await snap(page, "login_failed")
    await page.close()
    return False


# ── Click by visible text ─────────────────────────────────────────────────────
async def click_by_text(page, text: str) -> bool:
    if not text:
        return False
    old_url = page.url
    escaped = re.escape(text.strip())

    for role in ("button", "link", "tab", "radio", "menuitem", "option"):
        try:
            el = page.get_by_role(role, name=re.compile(escaped, re.I)).first
            if await el.count() > 0 and await el.is_visible() and await el.is_enabled():
                await el.click()
                await wait_stable(page, old_url)
                return True
        except Exception:
            pass

    for tag in ("button", "a", "label", "li", "span", "div"):
        try:
            el = page.locator(f"{tag}:has-text('{text}')").first
            if await el.count() > 0 and await el.is_visible():
                await el.click()
                await wait_stable(page, old_url)
                return True
        except Exception:
            pass

    try:
        el = page.get_by_text(text, exact=False).first
        if await el.count() > 0 and await el.is_visible():
            await el.click()
            await wait_stable(page, old_url)
            return True
    except Exception:
        pass

    return False


# ══════════════════════════════════════════════════════════════════════════════
# COLLECT SERVICE CARD NAMES FROM THE ALL-SERVICES PAGE
# ══════════════════════════════════════════════════════════════════════════════
async def collect_service_names(page) -> list[str]:
    print(f"\n[Cards] Loading {ALL_SERVICES} ...")
    await page.goto(ALL_SERVICES, timeout=NAV_TIMEOUT, wait_until="domcontentloaded")
    try:
        await page.wait_for_load_state("networkidle", timeout=NAV_TIMEOUT)
    except Exception:
        pass
    await set_english(page)

    if "login" in page.url.lower():
        await do_login(page)
        await page.goto(ALL_SERVICES, timeout=NAV_TIMEOUT, wait_until="domcontentloaded")
        try:
            await page.wait_for_load_state("networkidle", timeout=NAV_TIMEOUT)
        except Exception:
            pass
        await set_english(page)

    # Scroll to reveal all lazy-loaded cards
    print("[Cards] Scrolling to reveal all cards...")
    prev_h = 0
    for _ in range(40):
        await page.evaluate("window.scrollTo(0, document.body.scrollHeight)")
        await page.wait_for_timeout(400)
        h = await page.evaluate("document.body.scrollHeight")
        if h == prev_h:
            break
        prev_h = h

    await snap(page, "all_services_full")

    # Extract names from card-like elements
    names: list[str] = await page.evaluate("""
    () => {
        const seen  = new Set();
        const names = [];

        const cardSels = [
            '[class*="card"] h2', '[class*="card"] h3', '[class*="card"] h4',
            '[class*="service"] h2', '[class*="service"] h3', '[class*="service"] h4',
            '[class*="item"] h3',   '[class*="item"] h4',
            'li h3', 'li h4',
            'a h3',  'a h4',
        ];
        for (const sel of cardSels) {
            for (const el of document.querySelectorAll(sel)) {
                const t = (el.innerText || '').trim().replace(/\\s+/g, ' ');
                if (t.length > 4 && t.length < 120 && !seen.has(t)) {
                    seen.add(t);
                    names.push(t);
                }
            }
        }

        // Fallback: anchor text that looks like a service name
        if (names.length < 5) {
            for (const a of document.querySelectorAll('a')) {
                const t = (a.innerText || '').trim().replace(/\\s+/g, ' ');
                const h = a.href || '';
                if (
                    t.length > 6 && t.length < 120 && !seen.has(t) &&
                    (h.includes('/service') || h.includes('/citizen') || h.includes('/apply'))
                ) {
                    seen.add(t);
                    names.push(t);
                }
            }
        }

        return names;
    }
    """) or []

    skip = {"home", "login", "register", "logout", "english", "français",
             "kinyarwanda", "faq", "help", "about", "contact", "privacy",
             "terms", "all services", "back", "next", "previous", "search"}
    cleaned = [n for n in names if n.lower() not in skip and len(n) > 5]

    print(f"[Cards] Found {len(cleaned)} service cards")
    for i, n in enumerate(cleaned[:MAX_SERVICES], 1):
        print(f"  {i:3}. {n}")

    return cleaned[:MAX_SERVICES]


# ══════════════════════════════════════════════════════════════════════════════
# CLICK A SERVICE CARD BY NAME
# ══════════════════════════════════════════════════════════════════════════════
async def click_service_card(page, name: str) -> bool:
    """Go to all-services page, scroll, and click the card matching name."""
    if ALL_SERVICES not in page.url:
        await page.goto(ALL_SERVICES, timeout=NAV_TIMEOUT, wait_until="domcontentloaded")
        try:
            await page.wait_for_load_state("networkidle", timeout=NAV_TIMEOUT)
        except Exception:
            pass
        await set_english(page)

    # Scroll to load everything
    for _ in range(20):
        await page.evaluate("window.scrollTo(0, document.body.scrollHeight)")
        await page.wait_for_timeout(300)

    old_url = page.url

    for sel in [
        f"h2:has-text('{name}')",
        f"h3:has-text('{name}')",
        f"h4:has-text('{name}')",
        f"a:has-text('{name}')",
        f"[class*='card']:has-text('{name}')",
        f"[class*='item']:has-text('{name}')",
        f"li:has-text('{name}')",
    ]:
        try:
            el = page.locator(sel).first
            if await el.count() > 0 and await el.is_visible():
                await el.scroll_into_view_if_needed()
                await el.click()
                await wait_stable(page, old_url)
                if page.url != old_url:
                    return True
        except Exception:
            pass

    # Last resort
    try:
        el = page.get_by_text(name, exact=True).first
        if await el.count() > 0 and await el.is_visible():
            await el.scroll_into_view_if_needed()
            await el.click()
            await wait_stable(page, old_url)
            return page.url != old_url
    except Exception:
        pass

    return False


# ══════════════════════════════════════════════════════════════════════════════
# NAVIGATE ONE SERVICE FLOW
# ══════════════════════════════════════════════════════════════════════════════
async def navigate_service(page, service_name: str) -> list[dict]:
    screens: list[dict] = []
    visited: set[str]   = set()

    for step_idx in range(1, MAX_STEPS + 1):
        url = page.url

        if url in visited:
            print(f"      [Nav] URL repeated — stopping")
            break
        visited.add(url)

        txt   = await page_text(page, chars=8_000)
        elems = await interactive_elements(page, chars=6_000)

        prompt = (
            f"SERVICE: {service_name}\n"
            f"STEP: {step_idx}\n"
            f"CURRENT URL: {url}\n\n"
            f"=== VISIBLE PAGE TEXT ===\n{txt}\n\n"
            f"=== INTERACTIVE ELEMENTS ===\n{elems}\n"
        )

        print(f"      [Step {step_idx}] Reading screen @ {url[:80]}")

        try:
            analysis = llm_json(SCREEN_READER_SYSTEM, prompt, max_tokens=2000)
        except Exception as e:
            print(f"      [LLM] Parse error: {e}")
            await snap(page, f"llm_error_{step_idx}")
            break

        screen_type  = analysis.get("screen_type", "unknown")
        title        = analysis.get("screen_title", "")
        raw_fields   = analysis.get("fields", [])
        instructions = analysis.get("instructions", [])
        docs         = analysis.get("documents_required", [])
        eligibility  = analysis.get("eligibility", [])
        fee          = analysis.get("fee", "")
        proc_time    = analysis.get("processing_time", "")
        action       = analysis.get("action", "skip")
        target       = analysis.get("target_text", "")
        reason       = analysis.get("reasoning", "")

        # Clean field labels
        fields = []
        for f in raw_fields:
            if isinstance(f, dict) and f.get("label"):
                f["label"] = re.sub(r"[\*:\s]+$", "", f["label"]).strip()
                if f["label"]:
                    fields.append(f)

        print(f"      screen={screen_type} | action={action} | target='{target}'")
        print(f"      fields: {[f['label'] for f in fields]}")
        if docs:
            print(f"      docs: {docs}")
        print(f"      reason: {reason}")

        screens.append({
            "step":               step_idx,
            "url":                url,
            "screen_type":        screen_type,
            "title":              title,
            "fields":             fields,
            "instructions":       [i for i in instructions if isinstance(i, str) and i.strip()],
            "documents_required": [d for d in docs if isinstance(d, str) and d.strip()],
            "eligibility":        [e for e in eligibility if isinstance(e, str) and e.strip()],
            "fee":                fee,
            "processing_time":    proc_time,
        })

        # ── Act ────────────────────────────────────────────────────────────
        if action == "done" or screen_type == "confirm":
            print(f"      [Nav] Confirmation — done.")
            break

        if action == "login" or screen_type == "login":
            print(f"      [Nav] Login screen — re-authenticating...")
            await do_login(page)
            await set_english(page)
            continue

        if action in ("click_button", "select_option", "fill_and_next", "skip"):
            if not target:
                print(f"      [Nav] No target — stopping.")
                break

            old_url = page.url
            clicked = await click_by_text(page, target)

            if not clicked:
                for word in [w for w in target.split() if len(w) > 3]:
                    clicked = await click_by_text(page, word)
                    if clicked:
                        break

            if not clicked:
                await snap(page, f"click_failed_{step_idx}")
                print(f"      [Nav] Could not click '{target}' — stopping.")
                break

            if action == "select_option":
                await page.wait_for_timeout(600)
                for label in ["Continue", "Next", "Proceed", "Confirm", "OK", "Komeza"]:
                    try:
                        btn = page.get_by_role(
                            "button", name=re.compile(rf"^{re.escape(label)}$", re.I)
                        ).first
                        if (await btn.count() > 0
                                and await btn.is_visible()
                                and await btn.is_enabled()):
                            await btn.click()
                            await wait_stable(page, old_url)
                            print(f"      [Nav] Clicked '{label}' after option select")
                            break
                    except Exception:
                        pass
        else:
            print(f"      [Nav] Unknown action '{action}' — stopping.")
            break

        if "login" in page.url.lower() or "auth/login" in page.url.lower():
            print(f"      [Nav] Bounced to login — re-authenticating...")
            await do_login(page)
            await set_english(page)

    return screens


# ── Aggregate screen data ─────────────────────────────────────────────────────
def aggregate(screens: list[dict]) -> dict:
    all_fields, all_docs, all_instr, all_elig = [], [], [], []
    seen_f, seen_d, seen_i, seen_e = set(), set(), set(), set()
    fee = processing_time = ""

    for sc in screens:
        for f in sc.get("fields", []):
            k = f.get("label", "").lower()
            if k and k not in seen_f:
                seen_f.add(k)
                all_fields.append(f)
        for d in sc.get("documents_required", []):
            if d.lower() not in seen_d:
                seen_d.add(d.lower())
                all_docs.append(d)
        for i in sc.get("instructions", []):
            if i.lower() not in seen_i:
                seen_i.add(i.lower())
                all_instr.append(i)
        for e in sc.get("eligibility", []):
            if e.lower() not in seen_e:
                seen_e.add(e.lower())
                all_elig.append(e)
        if sc.get("fee") and not fee:
            fee = sc["fee"]
        if sc.get("processing_time") and not processing_time:
            processing_time = sc["processing_time"]

    return {
        "all_fields":       all_fields,
        "all_documents":    all_docs,
        "all_instructions": all_instr,
        "all_eligibility":  all_elig,
        "fee":              fee,
        "processing_time":  processing_time,
    }


# ── Write RAG text file ───────────────────────────────────────────────────────
def write_txt(results: list[dict]):
    lines = [
        "IREMBO GOVERNMENT SERVICES — Complete Form Field Reference",
        "=" * 70,
        "All information a citizen needs to fill in each service application.",
        "",
    ]

    for svc in results:
        lines += [f"SERVICE: {svc['name']}"]
        if svc.get("fee"):
            lines.append(f"FEE: {svc['fee']}")
        if svc.get("processing_time"):
            lines.append(f"PROCESSING TIME: {svc['processing_time']}")
        lines.append("")

        if svc.get("all_eligibility"):
            lines.append("ELIGIBILITY:")
            for e in svc["all_eligibility"]:
                lines.append(f"  - {e}")
            lines.append("")

        if svc.get("all_documents"):
            lines.append("DOCUMENTS REQUIRED:")
            for d in svc["all_documents"]:
                lines.append(f"  - {d}")
            lines.append("")

        if svc.get("all_instructions"):
            lines.append("INSTRUCTIONS / NOTES:")
            for i in svc["all_instructions"]:
                lines.append(f"  • {i}")
            lines.append("")

        if svc.get("all_fields"):
            lines.append("FORM FIELDS:")
            for f in svc["all_fields"]:
                req  = " [required]" if f.get("required") else ""
                hint = f"  — hint: {f['hint']}" if f.get("hint") else ""
                opts = f"  — options: {', '.join(f['options'])}" if f.get("options") else ""
                lines.append(f"  [{f.get('type','text').upper()}]{req}  {f['label']}{hint}{opts}")
        elif svc.get("error"):
            lines.append(f"NOTE: Incomplete — {svc['error']}")
        else:
            lines.append("FORM FIELDS: none detected")

        if svc.get("screens"):
            lines += ["", "SCREEN-BY-SCREEN BREAKDOWN:"]
            for sc in svc["screens"]:
                lines.append(f"  Screen {sc['step']}: [{sc['screen_type']}] {sc['title']}")
                for f in sc.get("fields", []):
                    req  = " [required]" if f.get("required") else ""
                    hint = f"  hint: {f['hint']}" if f.get("hint") else ""
                    opts = f"  options: {', '.join(f['options'])}" if f.get("options") else ""
                    lines.append(f"    [{f.get('type','text').upper()}]{req} {f['label']}{hint}{opts}")
                for d in sc.get("documents_required", []):
                    lines.append(f"    DOCUMENT: {d}")
                for i in sc.get("instructions", []):
                    lines.append(f"    NOTE: {i}")

        lines += ["", "-" * 70, ""]

    text = "\n".join(lines)
    Path(OUTPUT_TXT).write_text(text, encoding="utf-8")
    print(f"\nRAG document → {OUTPUT_TXT}  ({len(text):,} chars)")


# ══════════════════════════════════════════════════════════════════════════════
# MAIN
# ══════════════════════════════════════════════════════════════════════════════
async def main():
    async with async_playwright() as pw:
        browser = await pw.chromium.launch(
            headless=HEADLESS,
            slow_mo=80,
            args=["--lang=en-US", "--accept-lang=en-US,en"],
        )
        context = await browser.new_context(
            viewport={"width": 1280, "height": 900},
            locale="en-US",
            user_agent=(
                "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
                "AppleWebKit/537.36 (KHTML, like Gecko) "
                "Chrome/124.0.0.0 Safari/537.36"
            ),
        )

        # Login once — session is shared by all pages
        await login_once(context)

        # One persistent browser page for all navigation
        page = await context.new_page()

        # Collect service names by reading the all-services page
        service_names = await collect_service_names(page)
        if not service_names:
            print("No service cards found. Check screenshots/all_services_full_*.png")
            await browser.close()
            return

        # Resume from a previous partial run
        results: list[dict] = []
        done:    set[str]   = set()
        partial = Path(OUTPUT_JSON)
        if partial.exists():
            try:
                results = json.loads(partial.read_text(encoding="utf-8"))
                done    = {r["name"] for r in results}
                print(f"\n[Resume] {len(done)} services already done.")
            except Exception:
                results = []

        total = len(service_names)
        for idx, name in enumerate(service_names, 1):
            if name in done:
                print(f"[{idx}/{total}] SKIP (cached): {name}")
                continue

            print(f"\n{'='*60}")
            print(f"[{idx}/{total}] {name}")

            result = {
                "name":             name,
                "screens":          [],
                "all_fields":       [],
                "all_documents":    [],
                "all_instructions": [],
                "all_eligibility":  [],
                "fee":              "",
                "processing_time":  "",
                "error":            None,
            }

            try:
                clicked = await click_service_card(page, name)
                if not clicked:
                    result["error"] = "Card not clickable"
                    print(f"  SKIP — could not click card for '{name}'")
                    results.append(result)
                    partial.write_text(
                        json.dumps(results, indent=2, ensure_ascii=False), encoding="utf-8"
                    )
                    continue

                await snap(page, f"svc_{idx:03d}_start")

                # Handle login redirect
                if "login" in page.url.lower():
                    await do_login(page)
                    await set_english(page)
                    await click_service_card(page, name)

                await set_english(page)

                screens = await navigate_service(page, name)
                result["screens"] = screens
                result.update(aggregate(screens))

                print(f"  → {len(screens)} screens | "
                      f"{len(result['all_fields'])} fields | "
                      f"{len(result['all_documents'])} docs required")

            except PWTimeout:
                result["error"] = "Timeout"
                print(f"  TIMEOUT for '{name}'")
                await snap(page, f"svc_{idx:03d}_timeout")
            except Exception as e:
                result["error"] = str(e)[:200]
                print(f"  ERROR for '{name}': {e}")
                await snap(page, f"svc_{idx:03d}_error")

            results.append(result)
            partial.write_text(
                json.dumps(results, indent=2, ensure_ascii=False), encoding="utf-8"
            )
            await asyncio.sleep(0.3)

        await browser.close()

        write_txt(results)
        print(f"Full JSON → {OUTPUT_JSON}")
        print(f"Screenshots → {SCREENSHOT_DIR}/")

        ok  = sum(1 for r in results if r["all_fields"])
        err = sum(1 for r in results if r.get("error"))
        print(f"\nSummary: {ok}/{len(results)} with fields | {err} errors")


if __name__ == "__main__":
    asyncio.run(main())