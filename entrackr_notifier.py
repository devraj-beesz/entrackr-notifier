"""
Entrackr News Notifier
Checks https://entrackr.com/rss/categories/news every run
Sends new items to Telegram
"""
import os, json, sys, time
import urllib.request, urllib.parse
import xml.etree.ElementTree as ET
from datetime import datetime

RSS_URL = "https://entrackr.com/rss/categories/news"
SEEN_FILE = os.path.join(os.path.dirname(__file__), "seen.json")
TELEGRAM_BOT_TOKEN = os.getenv("TELEGRAM_BOT_TOKEN", "")
TELEGRAM_CHAT_ID = os.getenv("TELEGRAM_CHAT_ID", "")

def load_seen():
    if os.path.exists(SEEN_FILE):
        try:
            with open(SEEN_FILE) as f: return set(json.load(f))
        except: return set()
    return set()

def save_seen(seen):
    with open(SEEN_FILE, "w") as f: json.dump(list(seen), f)

def fetch_rss():
    req = urllib.request.Request(RSS_URL, headers={"User-Agent": "Mozilla/5.0 EntrackrNotifier/1.0"})
    with urllib.request.urlopen(req, timeout=20) as r:
        return r.read()

def parse_items(xml_bytes):
    root = ET.fromstring(xml_bytes)
    items = []
    for item in root.findall(".//item"):
        title = (item.findtext("title") or "").strip()
        link = (item.findtext("link") or "").strip()
        pub = (item.findtext("pubDate") or "").strip()
        author = (item.findtext("{http://purl.org/dc/elements/1.1/}creator") or "").strip()
        if link:
            items.append({"title": title, "link": link, "pubDate": pub, "author": author})
    return items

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
    print(f"[{datetime.now().isoformat()}] Checking Entrackr RSS...")
    items = parse_items(fetch_rss())
    print(f"Found {len(items)} items in feed")
    seen = load_seen()
    is_first_run = len(seen) == 0
    new_items = [i for i in items if i["link"] not in seen]
    if is_first_run:
        print("First run: marking existing as seen, will notify only for future news")
        for i in items: seen.add(i["link"])
        save_seen(seen)
        if items:
            latest = items[0]
            send_telegram(f"✅ <b>Entrackr Notifier Connected!</b>\n\nLatest news:\n<b>{latest['title']}</b>\n{latest['link']}\n\nYou will now get instant alerts for every new story.")
        return
    if not new_items:
        print("No new news.")
        return
    for item in reversed(new_items):
        msg = f"📰 <b>New on Entrackr</b>\n\n<b>{item['title']}</b>\n{item['link']}\n\n{item['pubDate']}"
        send_telegram(msg)
        seen.add(item["link"])
        time.sleep(1)
    save_seen(seen)
    print(f"Sent {len(new_items)} new notification(s)")

if __name__ == "__main__":
    main()
