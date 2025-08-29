import httpx
import trafilatura
from bs4 import BeautifulSoup
from ftfy import fix_text
from playwright.async_api import async_playwright

UA = (
    "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
    "AppleWebKit/537.36 (KHTML, like Gecko) "
    "Chrome/124.0.0.0 Safari/537.36"
)

# Be less strict so “thin” pages pass
TEXT_MIN_LEN = 80

COMMON_CONTENT_SELECTORS = [
    "article",
    "main",
    ".content",
    ".content-area",
    ".node__content",
    ".field--name-body",
    ".field-name-body",
    ".technology-detail",
    ".tech-detail",
    ".technology-content",
    "#content",
    "#main-content",
    ".c-article-body",
    ".o-article__content",
    ".post-content",
    ".entry-content",
    "div[class*='rich-text']",
    "div[class*='wysiwyg']",
]

COOKIE_BUTTON_SELECTORS = [
    "button:has-text('Accept')",
    "button:has-text('Accept All')",
    "button:has-text('I Accept')",
    "button:has-text('I agree')",
    "button:has-text('Agree')",
    "button:has-text('Allow all')",
    "button:has-text('Allow')",
    "button:has-text('Got it')",
    "button:has-text('OK')",
    "[aria-label='accept cookies']",
    "[aria-label='Accept all']",
]

def _clean_text(s: str) -> str:
    return " ".join(fix_text(s).split())

def _meta(soup: BeautifulSoup, name: str) -> str:
    tag = soup.find("meta", attrs={"name": name}) or soup.find("meta", attrs={"property": name})
    return (tag.get("content") or "").strip() if tag else ""

async def _try_accept_cookies(page) -> None:
    # Try common cookie/consent buttons; ignore all errors
    try:
        for sel in COOKIE_BUTTON_SELECTORS:
            try:
                loc = page.locator(sel)
                if await loc.count() > 0:
                    await loc.first.click(timeout=1000)
                    await page.wait_for_timeout(400)
                    break
            except Exception:
                pass
        # Extra: try role-based lookup
        try:
            btn = page.get_by_role("button", name="Accept")
            await btn.click(timeout=1000)
            await page.wait_for_timeout(300)
        except Exception:
            pass
    except Exception:
        pass

async def _pick_best_text_from_dom(page) -> str:
    # Try targeted containers first, then body
    try:
        for sel in COMMON_CONTENT_SELECTORS:
            try:
                txt = await page.inner_text(sel, timeout=1200)
                if txt and len(txt.strip()) >= TEXT_MIN_LEN:
                    return _clean_text(txt)
            except Exception:
                continue
        body = await page.inner_text("body", timeout=1500)
        if body and len(body.strip()) >= TEXT_MIN_LEN:
            return _clean_text(body)
    except Exception:
        pass
    return ""

async def _render_with_playwright(url: str) -> dict:
    title, text, html = url, "", ""
    try:
        async with async_playwright() as p:
            browser = await p.chromium.launch(headless=True)
            context = await browser.new_context(user_agent=UA)
            page = await context.new_page()
            await page.goto(url, wait_until="domcontentloaded", timeout=35000)

            # Try to accept cookie banners if present
            await _try_accept_cookies(page)

            # Wait a bit for dynamic content
            await page.wait_for_load_state("networkidle", timeout=20000)

            try:
                title = await page.title()
            except Exception:
                pass

            try:
                html = await page.content()
            except Exception:
                html = ""

            # 1) Try trafilatura on rendered HTML
            if html:
                try:
                    t = trafilatura.extract(html, include_comments=False, favor_recall=True, include_tables=False)
                    if t and len(t.strip()) >= TEXT_MIN_LEN:
                        text = _clean_text(t)
                except Exception:
                    text = ""

            # 2) If still weak, pull targeted DOM text
            if len(text) < TEXT_MIN_LEN:
                dom_txt = await _pick_best_text_from_dom(page)
                if len(dom_txt) > len(text):
                    text = dom_txt

            await context.close()
            await browser.close()
    except Exception:
        pass

    snippet = (text[:300] + "…") if text else ""
    return {"title": title or url, "text": text, "snippet": snippet}

async def fetch_page(url: str) -> dict:
    """
    Fetch and extract readable text with multiple fallbacks:
      A) httpx + trafilatura/BeautifulSoup
      B) If weak/empty, Playwright render + cookie accept + targeted selectors
    Always returns dict with title, text, snippet.
    """
    title, text, snippet, html = url, "", "", ""

    # ------------ A) HTTP fetch (non-JS) ------------
    try:
        async with httpx.AsyncClient(timeout=30, headers={"User-Agent": UA}) as client:
            r = await client.get(url, follow_redirects=True)
            r.raise_for_status()
            html = r.text
    except Exception:
        # Fallback straight to JS
        return await _render_with_playwright(url)

    soup = BeautifulSoup(html, "html.parser")

    og_title = _meta(soup, "og:title")
    if og_title:
        title = og_title
    elif soup.title and soup.title.string:
        title = soup.title.string.strip()

    # Try trafilatura first
    try:
        t = trafilatura.extract(html, include_comments=False, favor_recall=True, include_tables=False)
        if t and len(t.strip()) >= TEXT_MIN_LEN:
            text = _clean_text(t)
    except Exception:
        pass

    # If still empty, aggregate DOM containers
    if len(text) < TEXT_MIN_LEN:
        try:
            parts = []
            for sel in COMMON_CONTENT_SELECTORS:
                for container in soup.select(sel):
                    parts.append(container.get_text(separator=" ", strip=True))
            if not parts:
                for p in soup.find_all("p"):
                    parts.append(p.get_text(separator=" ", strip=True))
            joined = _clean_text(" ".join(parts))
            if len(joined) >= TEXT_MIN_LEN:
                text = joined
        except Exception:
            pass

    # Meta description fallback
    if len(text) < TEXT_MIN_LEN:
        desc = _meta(soup, "description") or _meta(soup, "og:description")
        if desc and len(desc) >= TEXT_MIN_LEN:
            text = _clean_text(desc)

    # ------------ B) JS render if still weak ------------
    if len(text) < TEXT_MIN_LEN:
        js_res = await _render_with_playwright(url)
        if len(js_res.get("text", "")) > len(text):
            title = js_res.get("title") or title
            text = js_res.get("text", "")

    snippet = (text[:300] + "…") if text else ""
    return {"title": title or url, "text": text, "snippet": snippet}
