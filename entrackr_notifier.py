"""
Entrackr News Notifier v2 - with AI Summary (Google Gemini Free)
Checks https://entrackr.com/rss/categories/news every run
Sends AI summary + link to Telegram
"""
import os, json, re, html, time
import urllib.request, urllib.parse
import xml.etree.ElementTree as ET
from datetime import datetime

RSS_URL = "https://entrackr.com/rss/categories/news"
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

def fetch_rss():
    req = urllib.request.Request(RSS_URL, headers={"User-Agent": "Mozilla/5.0 EntrackrNotifier/2.0"})
    with urllib.request.urlopen(req, timeout=20) as r:
        return r.read()

def strip_html(text):
    text = re.sub(r'<[^>]+>', ' ', text or '')
    return html.unescape(text).strip()

def parse_items(xml_bytes):
    root = ET.fromstring(xml_bytes)
    items = []
    for item in root.findall(".//item"):
        title = (item.findtext("title") or "").strip()
        link = (item.findtext("link") or "").strip()
        pub = (item.findtext("pubDate") or "").strip()
        desc_raw = item.findtext("description") or ""
        desc_text = strip_html(desc_raw)
        if link:
            items.append({"title": title, "link": link, "pubDate": pub, "description": desc_text})
    return items

def escape_html(s):
    return html.escape(s or "", quote=False)

def summarize_with_gemini(title, text):
    if not GEMINI_API_KEY:
        return None
    text = (text or "")[:4000]
    prompt = f"""You are a startup news summarizer for Indian startup ecosystem.
Given the headline and article, return ONLY valid JSON (no markdown, no extra text) with these fields:
- "catchy_headline": catchy, short headline max 12 words, same meaning as original but punchier
- "amount": funding/IPO amount mentioned (e.g. "$35 Mn", "Rs 200 Cr", "Rs 1,494 Cr IPO") or "Not disclosed" if none
- "investors": investor names / lead investor / who is involved, or "Not disclosed" if none. Keep short.
- "summary": 2-3 short sentences, max 45 words total. Must include: what happened, how much money, who invested, what company does / why it matters. Simple English.
- "sector": sector like Fintech, Healthtech, Agritech, Edtech, Ecommerce, etc or "General"

Headline: {title}
Article: {text}

Return JSON like: {{"catchy_headline":"...","amount":"...","investors":"...","summary":"...","sector":"..."}}
"""
    url = f"https://generativelanguage.googleapis.com/v1beta/models/gemini-2.0-flash:generateContent?key={GEMINI_API_KEY}"
    payload = {"contents": [{"parts": [{"text": prompt}]}], "generationConfig": {"temperature": 0.3, "maxOutputTokens": 400}}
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

def fallback_summary(title, text):
    amount = "Not disclosed"
    m = re.search(r'(\$\s?\d+(\.\d+)?\s?(Mn|Million|Billion|Cr))|(Rs\.?\s?\d+[\d,]*\s?(Cr|crore|Mn|Million))', text or "", re.I)
    if m: amount = m.group(0).strip()
    sentences = re.split(r'(?<=[.!?])\s+', (text or "").strip())
    summary = " ".join(sentences[:2])[:300]
    if len(summary) > 280: summary = summary[:280].rsplit(' ',1)[0] + "..."
    return {"catchy_headline": title, "amount": amount, "investors": "See article for details", "summary": summary, "sector": "General"}

def get_summary(item):
    ai = summarize_with_gemini(item["title"], item["description"])
    if ai and ai.get("summary"):
        print("AI summary generated")
        return ai
    print("Using fallback summary (no AI key or AI failed)")
    return fallback_summary(item["title"], item["description"])

def format_message(item, s):
    headline = escape_html(s.get("catchy_headline") or item["title"])
    amount = escape_html(s.get("amount") or "Not disclosed")
    investors = escape_html(s.get("investors") or "Not disclosed")
    summary = escape_html(s.get("summary") or "")
    sector = escape_html(s.get("sector") or "")
    lines = []
    lines.append(f"📰 <b>{headline}</b>")
    if sector and sector.lower() != "general":
        lines.append(f"🏷️ Sector: {sector}")
    lines.append(f"💰 Amount: {amount}")
    lines.append(f"👥 Investors / Involved: {investors}")
    lines.append(f"📝 <b>Summary:</b> {summary}")
    lines.append(f"🔗 Read full news: {item['link']}")
    lines.append(f"🕒 {escape_html(item['pubDate'])}")
    return "\n\n".join(lines)

def send_telegram(text):
    if not TELEGRAM_BOT_TOKEN or not TELEGRAM_CHAT_ID:
        print(f"[DRY RUN - No Telegram credentials] Would send:\n{text}\n---")
        return False
    url = f"https://api.telegram.org/bot{TELEGRAM_BOT_TOKEN}/sendMessage"
    data = urllib.parse.urlencode({"chat_id": TELEGRAM_CHAT_ID, "text": text, "parse_mode": "HTML", "disable_web_page_preview": False}).encode()
    req = urllib.request.Request(url, data=data)
    with urllib.request.urlopen(req, timeout=20) as r:
        print(f"Telegram sent: {r.status}")
        return True

def main():
    print(f"[{datetime.now().isoformat()}] Checking Entrackr RSS (v2 AI)...")
    items = parse_items(fetch_rss())
    print(f"Found {len(items)} items in feed")
    seen = load_seen()
    is_first_run = len(seen) == 0
    new_items = [i for i in items if i["link"] not in seen]
    if is_first_run:
        print("First run: marking existing as seen")
        for i in items: seen.add(i["link"])
        save_seen(seen)
        if items:
            latest = items[0]
            s = get_summary(latest)
            msg = "✅ <b>Entrackr AI Notifier Connected!</b>\n\n" + format_message(latest, s)
            send_telegram(msg)
        return
    if not new_items:
        print("No new news.")
        return
    for item in reversed(new_items):
        s = get_summary(item)
        msg = format_message(item, s)
        send_telegram(msg)
        seen.add(item["link"])
        time.sleep(1)
    save_seen(seen)
    print(f"Sent {len(new_items)} new notification(s)")

if __name__ == "__main__":
    main()
