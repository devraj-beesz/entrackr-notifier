"""
Entrackr News Notifier v3 - News + Report (Weekly Funding Report) with AI Summary
Feeds:
 - News: https://entrackr.com/rss/categories/news
 - Report: https://entrackr.com/rss/categories/report  (Weekly/Monthly Funding Reports)
"""
import os, json, re, html, time
import urllib.request, urllib.parse
import xml.etree.ElementTree as ET
from datetime import datetime

RSS_FEEDS = [
    ("News", "https://entrackr.com/rss/categories/news"),
    ("Report", "https://entrackr.com/rss/categories/report"),
]
SEEN_FILE = os.path.join(os.path.dirname(__file__), "seen.json")
TELEGRAM_BOT_TOKEN = os.getenv("TELEGRAM_BOT_TOKEN", "")
TELEGRAM_CHAT_ID = os.getenv("TELEGRAM_CHAT_ID", "")
GEMINI_API_KEY = os.getenv("GEMINI_API_KEY", "") or os.getenv("GOOGLE_API_KEY", "")

def load_seen():
    if os.path.exists(SEEN_FILE):
        try:
            with open(SEEN_FILE) as f: return set(json.load(f))
        except: return set()
    return set()

def save_seen(seen):
    with open(SEEN_FILE, "w") as f: json.dump(list(seen), f)

def fetch_rss(url):
    req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0 EntrackrNotifier/3.0"})
    with urllib.request.urlopen(req, timeout=20) as r:
        return r.read()

def strip_html(text):
    text = re.sub(r'<[^>]+>', ' ', text or '')
    return html.unescape(text).strip()

def parse_items(xml_bytes, category):
    root = ET.fromstring(xml_bytes)
    items = []
    for item in root.findall(".//item"):
        title = (item.findtext("title") or "").strip()
        link = (item.findtext("link") or "").strip()
        pub = (item.findtext("pubDate") or "").strip()
        desc_raw = item.findtext("description") or ""
        desc_text = strip_html(desc_raw)
        if link:
            items.append({"title": title, "link": link, "pubDate": pub, "description": desc_text, "category": category})
    return items

def fetch_all():
    all_items = []
    for cat, url in RSS_FEEDS:
        try:
            items = parse_items(fetch_rss(url), cat)
            print(f"{cat}: found {len(items)} items")
            all_items.extend(items)
        except Exception as e:
            print(f"Failed to fetch {cat} feed: {e}")
    return all_items

def escape_html(s):
    return html.escape(s or "", quote=False)

def is_weekly_report(item):
    t = (item.get("title") or "").lower()
    return item.get("category") == "Report" and ("weekly" in t or "funding and acquisitions" in t or "funding report" in t or "this week" in t)

def summarize_with_gemini(item):
    if not GEMINI_API_KEY:
        return None
    title = item["title"]
    text = (item.get("description") or "")[:5000]
    if is_weekly_report(item):
        prompt = f"""You are a startup funding report summarizer for Entrackr Weekly Funding Report.
Return ONLY valid JSON (no markdown) with:
- "catchy_headline": catchy headline max 12 words, e.g. "17 Startups Raise $208 Mn This Week"
- "amount": total amount raised this week/month (e.g. "$208.81 Mn", "$857 Mn")
- "investors": top 2-3 deals / biggest funding rounds this week (company + amount), short
- "summary": 3-4 short sentences, max 60 words. Must include: total raised, number of deals, growth vs last week if mentioned, top deals, acquisitions/appointments if any. Simple English.
- "sector": "Funding Report"

Headline: {title}
Article: {text}
Return JSON: {{"catchy_headline":"...","amount":"...","investors":"...","summary":"...","sector":"Funding Report"}}
"""
    else:
        prompt = f"""You are a startup news summarizer for Indian startup ecosystem.
Return ONLY valid JSON (no markdown) with:
- "catchy_headline": catchy, short headline max 12 words
- "amount": funding/IPO amount or "Not disclosed"
- "investors": investor names / who is involved or "Not disclosed"
- "summary": 2-3 short sentences, max 45 words. Include what happened, how much, who invested, what company does.
- "sector": Fintech, Healthtech, Agritech, Edtech, Ecommerce, etc or "General"

Headline: {title}
Article: {text}
Return JSON: {{"catchy_headline":"...","amount":"...","investors":"...","summary":"...","sector":"..."}}
"""
    url = f"https://generativelanguage.googleapis.com/v1beta/models/gemini-2.0-flash:generateContent?key={GEMINI_API_KEY}"
    payload = {"contents": [{"parts": [{"text": prompt}]}], "generationConfig": {"temperature": 0.3, "maxOutputTokens": 500}}
    data = json.dumps(payload).encode()
    req = urllib.request.Request(url, data=data, headers={"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=30) as r:
            resp = json.loads(r.read().decode())
        txt = resp["candidates"][0]["content"]["parts"][0]["text"].strip()
        txt = re.sub(r'^```json\s*|```\s*$', '', txt, flags=re.MULTILINE).strip()
        m = re.search(r'\{.*\}', txt, flags=re.DOTALL)
        if m:
            return json.loads(m.group(0))
        return None
    except Exception as e:
        print(f"Gemini failed: {e}")
        return None

def fallback_summary(item):
    title = item["title"]
    text = item.get("description") or ""
    amount = "Not disclosed"
    m = re.search(r'(\$\s?\d+(\.\d+)?\s?(Mn|Million|Billion|Cr))|(Rs\.?\s?\d+[\d,]*\s?(Cr|crore|Mn|Million))', text, re.I)
    if m: amount = m.group(0).strip()
    sentences = re.split(r'(?<=[.!?])\s+', text.strip())
    summary = " ".join(sentences[:2])[:300]
    if len(summary) > 280: summary = summary[:280].rsplit(' ',1)[0] + "..."
    sector = "Funding Report" if is_weekly_report(item) else "General"
    return {"catchy_headline": title, "amount": amount, "investors": "See article for details", "summary": summary, "sector": sector}

def get_summary(item):
    ai = summarize_with_gemini(item)
    if ai and ai.get("summary"):
        print(f"AI summary generated for: {item['title'][:60]}")
        return ai
    print("Using fallback summary")
    return fallback_summary(item)

def format_message(item, s):
    headline = escape_html(s.get("catchy_headline") or item["title"])
    amount = escape_html(s.get("amount") or "Not disclosed")
    investors = escape_html(s.get("investors") or "Not disclosed")
    summary = escape_html(s.get("summary") or "")
    sector = escape_html(s.get("sector") or "")
    cat = item.get("category", "News")
    icon = "📊" if cat == "Report" else "📰"
    lines = []
    lines.append(f"{icon} <b>{headline}</b>")
    lines.append(f"📂 Category: {cat}" + (f" | 🏷️ {sector}" if sector and sector.lower() not in ("general", cat.lower()) else ""))
    lines.append(f"💰 Amount: {amount}")
    label = "Top Deals:" if is_weekly_report(item) else "Investors / Involved:"
    lines.append(f"👥 {label} {investors}")
    lines.append(f"📝 <b>Summary:</b> {summary}")
    lines.append(f"🔗 Read full news: {item['link']}")
    lines.append(f"🕒 {escape_html(item['pubDate'])}")
    return "\n\n".join(lines)

def send_telegram(text):
    if not TELEGRAM_BOT_TOKEN or not TELEGRAM_CHAT_ID:
        print(f"[DRY RUN] Would send:\n{text}\n---")
        return False
    url = f"https://api.telegram.org/bot{TELEGRAM_BOT_TOKEN}/sendMessage"
    data = urllib.parse.urlencode({"chat_id": TELEGRAM_CHAT_ID, "text": text, "parse_mode": "HTML", "disable_web_page_preview": False}).encode()
    req = urllib.request.Request(url, data=data)
    with urllib.request.urlopen(req, timeout=20) as r:
        print(f"Telegram sent: {r.status}")
        return True

def main():
    print(f"[{datetime.now().isoformat()}] Checking Entrackr RSS v3 (News+Report)...")
    items = fetch_all()
    print(f"Total items from all feeds: {len(items)}")
    seen = load_seen()
    by_cat = {}
    for i in items: by_cat.setdefault(i["category"], []).append(i)
    to_notify = []
    for cat, cat_items in by_cat.items():
        cat_seen = [i for i in cat_items if i["link"] in seen]
        cat_new = [i for i in cat_items if i["link"] not in seen]
        if len(cat_seen) == 0 and len(cat_new) > 0:
            print(f"First run for {cat} feed: notifying only latest")
            to_notify.append(cat_new[0])
            for i in cat_items: seen.add(i["link"])
        else:
            to_notify.extend(cat_new)
            for i in cat_new: seen.add(i["link"])
    if not to_notify:
        print("No new news.")
        save_seen(seen)
        return
    for item in to_notify:
        s = get_summary(item)
        msg = format_message(item, s)
        if len(seen) <= 40 and len(to_notify) <= 2:
            msg = "✅ <b>Entrackr AI Notifier Connected!</b>\n\n" + msg
        send_telegram(msg)
        time.sleep(1)
    save_seen(seen)
    print(f"Sent {len(to_notify)} new notification(s)")

if __name__ == "__main__":
    main()
