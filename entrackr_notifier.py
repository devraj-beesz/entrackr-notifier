"""
Startup News AI Notifier v4 (Multi-Source)
Watches multiple startup / funding news sites, summarizes with Gemini AI, sends to Telegram.

Sources: Entrackr (News + Report), Inc42, YourStory, Trak.in, Techcircle, VCCircle,
         StartupTalky, Indian Startup News, Entrepreneur India
"""
import os, json, re, html, time
import urllib.request, urllib.parse, urllib.error
import xml.etree.ElementTree as ET
from datetime import datetime, timezone, timedelta
from email.utils import parsedate_to_datetime

# ================= CONFIG =================
# type: "rss"     -> normal RSS feed
#       "sitemap" -> Google News sitemap (title + date + link)
#       "scrape"  -> category page, article links are collected from HTML
# Set "enabled": False to turn a source off.
SOURCES = [
    {"name": "Entrackr", "type": "rss", "url": "https://entrackr.com/rss/categories/news", "category": "News"},
    {"name": "Entrackr", "type": "rss", "url": "https://entrackr.com/rss/categories/report", "category": "Report"},
    {"name": "Inc42", "type": "rss", "url": "https://inc42.com/feed/", "category": "News"},
    {"name": "YourStory", "type": "rss", "url": "https://yourstory.com/feed", "category": "News", "filter": "business"},
    {"name": "YourStory", "type": "rss", "url": "https://yourstory.com/category/funding/feed", "category": "Funding"},
    {"name": "Trak.in", "type": "rss", "url": "https://trak.in/stories/feed/", "category": "News"},
    {"name": "Techcircle", "type": "scrape", "url": "https://www.techcircle.in/category/money", "category": "Funding"},
    {"name": "Techcircle", "type": "scrape", "url": "https://www.techcircle.in/category/startups", "category": "Startup"},
    {"name": "VCCircle", "type": "sitemap", "url": "https://www.vccircle.com/sitemap/news-sitemap.xml", "category": "News"},
    {"name": "StartupTalky", "type": "rss", "url": "https://startuptalky.com/feed", "category": "News",
     "categories_only": ["News", "Startup", "Artificial Intelligence", "\U0001F91D Acquisition"]},
    {"name": "IndianStartupNews", "type": "rss", "url": "https://indianstartupnews.com/rss", "category": "News"},
    {"name": "Entrepreneur India", "type": "rss", "url": "https://india.entrepreneur.com/feed", "category": "News"},
]
MAX_PER_SOURCE_PER_RUN = 3       # max Telegram messages per feed in one run
MAX_SEEN = 4000                  # keep seen.json small
MIN_TEXT_FOR_AI = 400            # if feed text is shorter, fetch full article page
GEMINI_MODELS = ["gemini-2.0-flash", "gemini-2.5-flash"]
UA = "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 StartupNewsNotifier/4.0"
IST = timezone(timedelta(hours=5, minutes=30))
BUSINESS_KEYWORDS = re.compile(
    r"fund|rais|invest|ipo|acquir|merger|startup|unicorn|venture|\bvc\b|revenue|profit|loss|valuation|"
    r"launch|\bai\b|tech|deal|round|seed|series|crore|million|billion|appoint|ceo|founder|market|growth|"
    r"bank|fintech|edtech|healthtech|ecommerce|policy|rbi|sebi|tax|economy|budget|share|stake|exit|"
    r"incubat|accelerat|grant|loan|credit|payment|saas|consumer|brand|sales", re.I)

SEEN_FILE = os.path.join(os.path.dirname(__file__), "seen.json")
TELEGRAM_BOT_TOKEN = os.getenv("TELEGRAM_BOT_TOKEN", "")
TELEGRAM_CHAT_ID = os.getenv("TELEGRAM_CHAT_ID", "")
GEMINI_API_KEY = os.getenv("GEMINI_API_KEY", "") or os.getenv("GOOGLE_API_KEY", "")

# ================= HELPERS =================
def load_seen():
    if os.path.exists(SEEN_FILE):
        try:
            with open(SEEN_FILE) as f: return set(json.load(f))
        except Exception: return set()
    return set()

def save_seen(seen):
    data = list(seen)
    if len(data) > MAX_SEEN: data = data[-MAX_SEEN:]
    with open(SEEN_FILE, "w") as f: json.dump(data, f)

def fetch_bytes(url):
    req = urllib.request.Request(url, headers={"User-Agent": UA})
    with urllib.request.urlopen(req, timeout=25) as r:
        return r.read()

def fetch_text(url):
    return fetch_bytes(url).decode("utf-8", errors="ignore")

def strip_html(text):
    text = re.sub(r'<(script|style)[^>]*>.*?</\1>', ' ', text or '', flags=re.DOTALL | re.I)
    text = re.sub(r'<[^>]+>', ' ', text)
    text = html.unescape(text)
    text = re.sub(r'The post .*? appeared first on .*?\.?$', '', text)
    return re.sub(r'\s+', ' ', text).strip()

def escape_html(s):
    return html.escape(s or "", quote=False)

def to_ts(raw):
    if not raw: return 0
    try:
        dt = parsedate_to_datetime(raw)
    except Exception:
        try: dt = datetime.fromisoformat(raw.replace("Z", "+00:00"))
        except Exception: return 0
    if dt.tzinfo is None: dt = dt.replace(tzinfo=timezone.utc)
    return dt.timestamp()

def fmt_date(ts, raw):
    if ts:
        return datetime.fromtimestamp(ts, IST).strftime("%d %b %Y, %H:%M IST")
    return raw or ""

def merge_text(*parts):
    out = ""
    for p in parts:
        p = (p or "").strip()
        if p and p not in out:
            out = (out + " " + p).strip()
    return out

def get_meta(h, key):
    for tag in re.findall(r'<meta\s[^>]*>', h, re.I):
        attrs = dict(re.findall(r'([\w:-]+)="([^"]*)"', tag))
        if attrs.get("property", "").lower() == key or attrs.get("name", "").lower() == key:
            return html.unescape(attrs.get("content", "")).strip()
    return ""

def jsonld_article_body(h):
    for script in re.findall(r'<script[^>]+application/ld\+json[^>]*>(.*?)</script>', h, re.DOTALL | re.I):
        try: data = json.loads(script)
        except Exception: continue
        stack = data if isinstance(data, list) else [data]
        while stack:
            node = stack.pop(0)
            if isinstance(node, dict):
                body = node.get("articleBody")
                if isinstance(body, str) and len(body) > 200:
                    return strip_html(body)
                for v in node.values():
                    if isinstance(v, (list, dict)): stack.append(v)
    return ""

def paragraph_text(h):
    out = []
    for p in re.findall(r'<p[^>]*>(.*?)</p>', h, re.DOTALL | re.I):
        t = strip_html(p)
        if len(t) >= 80 and not re.search(r'Sign in|My Account|Submit Article|cookie|newsletter', t, re.I):
            if t not in out: out.append(t)
    return " ".join(out[:12])

def fetch_article_text(url):
    try:
        h = fetch_text(url)
    except Exception as e:
        print(f"  article fetch failed: {e}")
        return ""
    body = jsonld_article_body(h)
    if body: return body[:6000]
    return merge_text(get_meta(h, "og:description"), paragraph_text(h))[:6000]

# ================= FETCH SOURCES =================
def parse_rss(data, src):
    root = ET.fromstring(data)
    items = []
    for it in root.findall(".//item"):
        title = (it.findtext("title") or "").strip()
        link = (it.findtext("link") or "").strip()
        if not link: continue
        pub = (it.findtext("pubDate") or it.findtext("{http://purl.org/dc/elements/1.1/}date") or "").strip()
        desc = strip_html(it.findtext("description") or "")
        content = strip_html(it.findtext("{http://purl.org/rss/1.0/modules/content/}encoded") or "")
        cats = [strip_html(c.text or "") for c in it.findall("category")]
        text = content if len(content) > len(desc) else desc
        items.append({"source": src["name"], "category": src["category"], "title": title, "link": link,
                      "pubDate": pub, "ts": to_ts(pub), "text": text, "tags": cats})
    return items

def parse_news_sitemap(data, src):
    root = ET.fromstring(data)
    items = []
    for u in root.iter():
        if not u.tag.endswith("}url") and u.tag != "url": continue
        link = ""
        title = ""
        date = ""
        for el in u.iter():
            tag = el.tag.split("}")[-1]
            if tag == "loc" and not link: link = (el.text or "").strip()
            elif tag == "title": title = (el.text or "").strip()
            elif tag == "publication_date": date = (el.text or "").strip()
        if link and title:
            items.append({"source": src["name"], "category": src["category"], "title": title, "link": link,
                          "pubDate": date, "ts": to_ts(date), "text": "", "tags": []})
    return items

def parse_scrape(h, src):
    links = re.findall(r'href="(https://www\.techcircle\.in/20\d\d/\d\d/\d\d/[^"]+)"', h)
    out = []
    for link in dict.fromkeys(links):
        m = re.search(r'/(\d{4})/(\d{2})/(\d{2})/', link)
        ts = datetime(int(m.group(1)), int(m.group(2)), int(m.group(3)), tzinfo=timezone.utc).timestamp() if m else 0
        out.append({"source": src["name"], "category": src["category"], "title": "", "link": link,
                    "pubDate": "", "ts": ts, "text": "", "tags": []})
    return out

def fetch_source(src, seen):
    """Returns (items_to_consider, all_links, known_before)"""
    t = src["type"]
    if t == "rss":
        items = parse_rss(fetch_bytes(src["url"]), src)
    elif t == "sitemap":
        items = parse_news_sitemap(fetch_bytes(src["url"]), src)
    elif t == "scrape":
        items = parse_scrape(fetch_text(src["url"]), src)
    else:
        return [], [], False
    if src.get("categories_only"):
        allow = set(src["categories_only"])
        items = [i for i in items if allow & set(i["tags"])]
    if src.get("filter") == "business":
        items = [i for i in items if BUSINESS_KEYWORDS.search(i["title"] + " " + i["text"][:300])]
    items.sort(key=lambda x: x["ts"], reverse=True)
    all_links = [i["link"] for i in items]
    known = any(l in seen for l in all_links)
    if t == "scrape":
        # need article page to get title/text -> fetch only what we will notify
        new = [i for i in items if i["link"] not in seen]
        pick = new[:1] if not known else new[:MAX_PER_SOURCE_PER_RUN]
        picked = []
        for it in pick:
            try:
                h = fetch_text(it["link"])
                it["title"] = get_meta(h, "og:title") or it["title"]
                pub = get_meta(h, "article:published_time")
                if pub:
                    it["pubDate"] = pub
                    it["ts"] = to_ts(pub) or it["ts"]
                it["text"] = merge_text(get_meta(h, "og:description"),
                                        jsonld_article_body(h) or paragraph_text(h))[:6000]
                if it["title"]: picked.append(it)
            except Exception as e:
                print(f"  scrape article failed: {e}")
        items = picked
    return items, all_links, known

# ================= AI SUMMARY =================
AMOUNT_RE = re.compile(r'(?:[$₹]|Rs\.?|USD|INR)\s?\d+(?:[.,]\d+)?\s?(?:Mn|Million|Bn|Billion|Cr|Crore|Lakh|K)\b', re.I)

def is_report(item):
    t = (item.get("title") or "").lower()
    if item.get("category") == "Report": return True
    if re.search(r'weekly funding|funding roundup|funding report|funding and acquisitions|monthly funding|weekly roundup', t):
        return True
    return "this week" in t and bool(re.search(r'fund|rais|deal|startup', t))

def summarize_with_gemini(item):
    if not GEMINI_API_KEY: return None
    text = (item.get("text") or "")[:5000]
    if is_report(item):
        prompt = f"""You are a startup funding report summarizer.
Return ONLY valid JSON (no markdown) with:
- "catchy_headline": catchy headline max 12 words, e.g. "17 Startups Raise $208 Mn This Week"
- "amount": total amount raised (e.g. "$208.81 Mn", "$857 Mn")
- "investors": top 2-3 deals / biggest funding rounds (company + amount), short
- "summary": 3-4 short sentences, max 60 words. Must include: total raised, number of deals, growth vs last period if mentioned, top deals. Simple English.
- "sector": "Funding Report"

Source: {item['source']}
Headline: {item['title']}
Article: {text}
Return JSON: {{"catchy_headline":"...","amount":"...","investors":"...","summary":"...","sector":"Funding Report"}}
"""
    else:
        prompt = f"""You are a startup & business news summarizer for the Indian ecosystem.
Return ONLY valid JSON (no markdown) with:
- "catchy_headline": catchy, short headline max 12 words
- "amount": funding/IPO/deal amount like "$3.5 Mn" or "Rs 7.5 Cr"; "Not disclosed" if not mentioned; "Not applicable" if no money involved
- "investors": investor names / who is involved (short); "Not disclosed" if not mentioned
- "summary": 2-3 short sentences, max 45 words. Include what happened, how much money, who is involved, what the company does.
- "sector": Fintech, AI, Healthtech, Edtech, Ecommerce, SaaS, Mobility, Consumer, etc or "General"

Source: {item['source']}
Headline: {item['title']}
Article: {text}
Return JSON: {{"catchy_headline":"...","amount":"...","investors":"...","summary":"...","sector":"..."}}
"""
    payload = {"contents": [{"parts": [{"text": prompt}]}],
               "generationConfig": {"temperature": 0.3, "maxOutputTokens": 500}}
    data = json.dumps(payload).encode()
    for model in GEMINI_MODELS:
        url = f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent?key={GEMINI_API_KEY}"
        for attempt in range(2):
            try:
                req = urllib.request.Request(url, data=data, headers={"Content-Type": "application/json"})
                with urllib.request.urlopen(req, timeout=30) as r:
                    resp = json.loads(r.read().decode())
                txt = resp["candidates"][0]["content"]["parts"][0]["text"].strip()
                txt = re.sub(r'^```json\s*|```\s*$', '', txt, flags=re.MULTILINE).strip()
                m = re.search(r'\{.*\}', txt, flags=re.DOTALL)
                if m: return json.loads(m.group(0))
                break
            except urllib.error.HTTPError as e:
                if e.code == 404: break            # try next model
                if e.code == 429 and attempt == 0:
                    print("  Gemini rate limit, waiting 25s...")
                    time.sleep(25)
                    continue
                print(f"  Gemini HTTP {e.code}")
                return None
            except Exception as e:
                print(f"  Gemini failed: {e}")
                return None
    return None

def fallback_summary(item):
    title = item["title"]
    text = item.get("text") or ""
    amount = "Not disclosed"
    m = AMOUNT_RE.search(text)
    if m: amount = m.group(0).strip()
    sentences = [s for s in re.split(r'(?<=[.!?])\s+', text.strip()) if len(s) > 25]
    # drop near-duplicate sentences (og:description + article body overlap)
    keys, uniq = [], []
    for s in sentences:
        k = re.sub(r'\W+', ' ', s.lower()).strip()
        if any(k in x or x in k for x in keys): continue
        keys.append(k); uniq.append(s)
    sentences = uniq
    scored = []
    for idx, s in enumerate(sentences[:12]):
        score = 2 if AMOUNT_RE.search(s) else 0
        if re.search(r'fund|invest|rais|acquir|ipo|launch|appoint|partner|deal', s, re.I): score += 1
        scored.append((score, idx, s))
    best = sorted(sorted(scored, key=lambda x: -x[0])[:2], key=lambda x: x[1])
    summary = " ".join(s for _, _, s in best)[:300]
    if len(summary) > 280: summary = summary[:280].rsplit(' ', 1)[0] + "..."
    sector = "Funding Report" if is_report(item) else "General"
    return {"catchy_headline": title, "amount": amount, "investors": "See article for details",
            "summary": summary or title, "sector": sector}

def get_summary(item):
    if len(item.get("text") or "") < MIN_TEXT_FOR_AI:
        item["text"] = merge_text(item.get("text"), fetch_article_text(item["link"]))[:6000]
    ai = summarize_with_gemini(item)
    if ai and ai.get("summary"):
        print(f"  AI summary: {item['title'][:60]}")
        return ai
    print("  Using fallback summary")
    return fallback_summary(item)

# ================= TELEGRAM =================
def format_message(item, s):
    headline = escape_html(s.get("catchy_headline") or item["title"])
    amount = escape_html(s.get("amount") or "Not disclosed")
    investors = escape_html(s.get("investors") or "Not disclosed")
    summary = escape_html(s.get("summary") or "")
    sector = escape_html(s.get("sector") or "")
    cat = item.get("category", "News")
    report = is_report(item)
    icon = "\U0001F4CA" if (cat == "Report" or report) else "\U0001F4F0"
    info = f"\U0001F310 <b>{escape_html(item['source'])}</b> | \U0001F4C2 {cat}"
    if sector and sector.lower() not in ("general", cat.lower()):
        info += f" | \U0001F3F7️ {sector}"
    lines = [f"{icon} <b>{headline}</b>", info, f"\U0001F4B0 Amount: {amount}"]
    label = "Top Deals:" if report else "Investors / Involved:"
    lines.append(f"\U0001F465 {label} {investors}")
    lines.append(f"\U0001F4DD <b>Summary:</b> {summary}")
    lines.append(f"\U0001F517 Read full news: {escape_html(item['link'])}")
    lines.append(f"\U0001F552 {escape_html(fmt_date(item.get('ts'), item.get('pubDate')))}")
    return "\n\n".join(lines)

def send_telegram(text):
    if not TELEGRAM_BOT_TOKEN or not TELEGRAM_CHAT_ID:
        print(f"[DRY RUN] Would send:\n{text}\n---")
        return False
    url = f"https://api.telegram.org/bot{TELEGRAM_BOT_TOKEN}/sendMessage"
    data = urllib.parse.urlencode({"chat_id": TELEGRAM_CHAT_ID, "text": text[:4000],
                                   "parse_mode": "HTML", "disable_web_page_preview": False}).encode()
    req = urllib.request.Request(url, data=data)
    try:
        with urllib.request.urlopen(req, timeout=20) as r:
            print(f"  Telegram sent: {r.status}")
            return True
    except Exception as e:
        print(f"  Telegram failed: {e}")
        return False

# ================= MAIN =================
def main():
    print(f"[{datetime.now().isoformat()}] Checking {len(SOURCES)} feeds (v4 multi-source)...")
    seen = load_seen()
    seen_before = set(seen)                 # frozen copy for first-run detection
    first_run_global = len(seen_before) == 0
    to_notify = []
    for src in SOURCES:
        if not src.get("enabled", True): continue
        label = f"{src['name']} ({src['category']})"
        try:
            items, all_links, known = fetch_source(src, seen_before)
        except Exception as e:
            print(f"FAILED {label}: {e}")
            continue
        new = [i for i in items if i["link"] not in seen_before]
        print(f"{label}: {len(all_links)} items, {len(new)} new")
        if not new: continue
        if not known:
            # first time we see this feed: notify only the latest, mark everything seen
            print(f"  First run for {label}: notifying only latest")
            for l in all_links: seen.add(l)
            new = new[:1]
        else:
            # normal run: notify newest first, cap per run; the rest stay queued for next run
            new = new[:MAX_PER_SOURCE_PER_RUN]
            for i in new: seen.add(i["link"])
        to_notify.extend(new)
    # remove duplicates (same link coming from 2 feeds)
    uniq, done = [], set()
    for i in to_notify:
        if i["link"] not in done:
            done.add(i["link"]); uniq.append(i)
    to_notify = sorted(uniq, key=lambda x: x["ts"])
    if not to_notify:
        print("No new news.")
        save_seen(seen)
        return
    if first_run_global:
        names = []
        for s in SOURCES:
            if s.get("enabled", True) and s["name"] not in names: names.append(s["name"])
        send_telegram("✅ <b>Multi-Source AI Notifier Connected!</b>\n\nWatching <b>"
                      + str(len(names)) + " sources</b>:\n" + ", ".join(escape_html(n) for n in names))
        time.sleep(2)
    for idx, item in enumerate(to_notify):
        print(f"[{idx+1}/{len(to_notify)}] {item['source']}: {item['title'][:70]}")
        s = get_summary(item)
        send_telegram(format_message(item, s))
        time.sleep(4)      # stay under Gemini / Telegram rate limits
    save_seen(seen)
    print(f"Sent {len(to_notify)} new notification(s)")

if __name__ == "__main__":
    main()
