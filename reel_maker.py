"""
Reel Maker v1 - turns startup news into ready-to-post 9:16 Instagram Reels.

Pipeline: pick top stories -> Gemini (with Google Search grounding) writes a full script, up to 120 s
          -> AI voice (edge-tts, fallback Gemini TTS)
          -> animated background + word-by-word captions -> ffmpeg builds MP4 -> Telegram sendVideo

Defaults: 10 reels per run, each at most 120 seconds (REEL_MAX_SECONDS).

Run:  python reel_maker.py            (needs ffmpeg; pip install edge-tts pillow numpy imageio-ffmpeg)
"""
import os, sys, json, re, time, shutil, subprocess, asyncio, base64, wave
import urllib.request, urllib.parse, urllib.error
from datetime import datetime
import numpy as np
from PIL import Image, ImageDraw, ImageFont, ImageChops

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import entrackr_notifier as N

# ================= CONFIG =================
BRAND = os.getenv("REEL_BRAND", "STARTUP NEWS")          # shown at top of every reel
REELS_PER_RUN = int(os.getenv("REELS_PER_RUN", "10"))     # reels created per run
MAX_SECONDS = float(os.getenv("REEL_MAX_SECONDS", "120"))  # hard cap on one reel's length
MAX_RUN_SECONDS = float(os.getenv("REEL_MAX_RUN_SECONDS", "16200"))  # stop starting new reels after this
LOOKBACK_HOURS = float(os.getenv("REEL_LOOKBACK_HOURS", "24"))
VOICE = os.getenv("REEL_VOICE", "en-IN-PrabhatNeural")   # edge-tts voice
VOICE_RATE = os.getenv("REEL_VOICE_RATE", "+10%")
W, H, FPS = 1080, 1920, 30
GAP = 0.35                                                # pause between hook and body (sec)
OUT_DIR = os.getenv("REEL_OUT_DIR", os.path.join(HERE, "reels"))
FONT_BOLD = os.getenv("REEL_FONT_BOLD", os.path.join(HERE, "fonts", "Poppins-ExtraBold.ttf"))
FONT_SEMI = os.getenv("REEL_FONT_SEMI", os.path.join(HERE, "fonts", "Poppins-SemiBold.ttf"))
REELS_FILE = os.path.join(HERE, "reels.json")            # history of reels already made
SCRIPT_FILE = os.getenv("REEL_SCRIPT_FILE", "")           # optional: use this JSON script instead of AI
ONLY_LINK = os.getenv("REEL_ONLY_LINK", "")               # optional: make a reel only for this article link

YELLOW, WHITE, GREY, TEAL, DARK = (255, 214, 10), (255, 255, 255), (184, 192, 216), (25, 226, 140), (8, 12, 32)
DEFAULT_TAGS = ["#startups", "#startupnews", "#funding", "#venturecapital", "#india", "#entrepreneur",
                "#technews", "#business", "#ipo", "#founders"]
AMOUNT_RE = re.compile(
    r'(?:[$₹]|Rs\.?|USD|INR)\s?\d[\d,]*(?:\.\d+)?\s?(?:Lakh\s+Crore|Lakh\s+Cr|Crore|Million|Billion|Lakh|Mn|Bn|Cr|K)\b', re.I)

# ================= SMALL HELPERS =================
def ffmpeg_path():
    exe = shutil.which("ffmpeg")
    if exe: return exe
    import imageio_ffmpeg
    return imageio_ffmpeg.get_ffmpeg_exe()

def font_file(preferred):
    """Uses the bundled font; if missing, downloads it (Google Fonts, OFL); else falls back."""
    if os.path.exists(preferred): return preferred
    try:
        os.makedirs(os.path.dirname(preferred), exist_ok=True)
        url = "https://github.com/google/fonts/raw/main/ofl/poppins/" + os.path.basename(preferred)
        req = urllib.request.Request(url, headers={"User-Agent": N.UA})
        with urllib.request.urlopen(req, timeout=30) as r, open(preferred, "wb") as f:
            f.write(r.read())
        return preferred
    except Exception as e:
        print(f"  font download failed ({e}), using system font")
        for p in ["/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
                  "/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf"]:
            if os.path.exists(p): return p
        return None

def load_font(path, size):
    return ImageFont.truetype(path, size) if path else ImageFont.load_default(size=size)

def load_reels():
    if os.path.exists(REELS_FILE):
        try:
            with open(REELS_FILE) as f: return json.load(f)
        except Exception: return {}
    return {}

def save_reels(d):
    if len(d) > 1000:
        keys = sorted(d, key=lambda k: d[k])[-1000:]
        d = {k: d[k] for k in keys}
    with open(REELS_FILE, "w") as f: json.dump(d, f, indent=1)

def norm_amount(a):
    return (a or "").replace("₹", "Rs ").strip()

def amount_value(amt):
    """Rough USD value in millions, for ranking only."""
    m = re.search(r'\d[\d,]*(?:\.\d+)?', amt)
    if not m: return 0.0
    num = float(m.group(0).replace(",", ""))
    a = amt.lower()
    if "lakh crore" in a or "lakh cr" in a: return num * 100 * 0.12
    if "crore" in a or re.search(r'\bcr\b', a): return num * 0.12
    if "billion" in a or re.search(r'\bbn\b', a): return num * 1000
    if "lakh" in a: return num * 0.012
    if re.search(r'\dk\b', a): return num * 0.001
    return num

def audio_duration(path):
    out = subprocess.run([ffmpeg_path(), "-i", path], capture_output=True, text=True).stderr
    m = re.search(r"Duration: (\d+):(\d+):(\d+\.\d+)", out)
    return int(m.group(1)) * 3600 + int(m.group(2)) * 60 + float(m.group(3)) if m else 0.0

def gemini_json(prompt, temperature=0.6):
    key = N.GEMINI_API_KEY
    if not key: return None
    payload = {"contents": [{"parts": [{"text": prompt}]}],
               "generationConfig": {"temperature": temperature, "maxOutputTokens": 800}}
    data = json.dumps(payload).encode()
    for model in N.GEMINI_MODELS:
        url = f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent?key={key}"
        for attempt in range(2):
            try:
                req = urllib.request.Request(url, data=data, headers={"Content-Type": "application/json"})
                with urllib.request.urlopen(req, timeout=40) as r:
                    resp = json.loads(r.read().decode())
                txt = resp["candidates"][0]["content"]["parts"][0]["text"].strip()
                txt = re.sub(r'^```json\s*|```\s*$', '', txt, flags=re.MULTILINE).strip()
                m = re.search(r'\{.*\}', txt, flags=re.DOTALL)
                return json.loads(m.group(0)) if m else None
            except urllib.error.HTTPError as e:
                if e.code == 404: break
                if e.code == 429 and attempt == 0:
                    print("  Gemini rate limit, waiting 25s..."); time.sleep(25); continue
                print(f"  Gemini HTTP {e.code}"); return None
            except Exception as e:
                print(f"  Gemini error: {e}"); return None
    return None

# ================= 1. PICK STORIES =================
def collect_candidates(hours):
    cutoff = time.time() - hours * 3600
    made = load_reels()
    out = []
    for src in N.SOURCES:
        if not src.get("enabled", True): continue
        label = f"{src['name']} ({src['category']})"
        try:
            if src["type"] == "scrape":
                items = [i for i in N.parse_scrape(N.fetch_text(src["url"]), src) if i["ts"] >= cutoff][:6]
                for it in items:
                    h = N.fetch_text(it["link"])
                    it["title"] = N.get_meta(h, "og:title") or it["title"]
                    it["text"] = N.merge_text(N.get_meta(h, "og:description"),
                                              N.jsonld_article_body(h) or N.paragraph_text(h))[:6000]
                items = [i for i in items if i["title"]]
            else:
                items = N.fetch_source(src, set())[0]
        except Exception as e:
            print(f"  FAILED {label}: {e}"); continue
        fresh = [i for i in items if i.get("title") and i.get("ts", 0) >= cutoff and i["link"] not in made]
        print(f"{label}: {len(fresh)} fresh")
        out.extend(fresh)
    uniq, keys = [], set()
    for it in out:
        k = re.sub(r'\W+', '', it["title"].lower())[:40]
        if k in keys: continue
        keys.add(k); uniq.append(it)
    return uniq

def score(it):
    title, text = it["title"], (it.get("text") or "")[:600]
    s = 0.0
    m = AMOUNT_RE.search(title) or AMOUNT_RE.search(text[:300])
    if m:
        s += 3 + min(3.0, amount_value(m.group(0)) / 50.0)
    if re.search(r'rais|fund|ipo|acquir|invest', title, re.I): s += 2
    if re.search(r'unicorn|record|first|biggest|surge|jump|falls|shut|layoff|exit', title, re.I): s += 1
    if N.is_report(it): s += 1
    return s

def pick_stories(cands, n):
    ranked = sorted(cands, key=lambda i: (-score(i), -i["ts"]))
    top = ranked[:max(12, n * 3)]
    if ONLY_LINK:
        return [i for i in ranked if i["link"] == ONLY_LINK][:1]
    picks = []
    if N.GEMINI_API_KEY and len(top) > n:
        listing = "\n".join(f"{k}. [{i['source']}] {i['title']}" for k, i in enumerate(top))
        data = gemini_json(f"""Pick the {n} most Instagram-Reel-worthy startup news stories from this list.
Prefer: big funding amounts, IPOs, acquisitions, surprising numbers, well-known founders/investors.
Return ONLY JSON: {{"picks":[indices]}}
{listing}""", temperature=0.2)
        try:
            picks = [top[int(x)] for x in data.get("picks", []) if 0 <= int(x) < len(top)][:n]
            if picks: print(f"  AI picked {len(picks)} of {len(top)}")
        except Exception: pass
    for it in top:                                   # fill up to n with the next best by score
        if len(picks) >= n: break
        if it not in picks: picks.append(it)
    return picks

# ================= 2. SCRIPT =================
NUMBER_WORDS = "two|three|four|five|six|seven|eight|nine|ten|eleven|twelve|fifteen|twenty"

def is_list_story(title):
    """True if the headline promises a list (e.g. '7 IPOs', 'five deals', 'top 10 startups')."""
    t = (title or "").lower()
    for m in re.finditer(rf'\b(\d{{1,2}}|{NUMBER_WORDS})\b', t):
        before = t[max(0, m.start() - 5):m.start()]
        after = t[m.end():m.end() + 14]
        if re.search(r'(rs\.?|₹|\$|usd|inr)\s*$', before): continue          # money figure, not a count
        if re.match(r'\s*(?:%|(?:cr|crore|mn|million|bn|billion|lakh|k)\b)', after): continue
        return True
    return False

def ensure_full_text(item):
    """A short RSS summary is not enough for a deep script - pull the full article first."""
    if len(item.get("text") or "") < 1500:
        print("  Fetching full article for better depth...")
        item["text"] = N.merge_text(item.get("text"), N.fetch_article_text(item["link"]))[:8000]
    return item

def gemini_search(prompt):
    """Gemini with Google Search grounding (official API, no scraping). Returns text or None."""
    key = N.GEMINI_API_KEY
    if not key: return None
    payload = {"contents": [{"parts": [{"text": prompt}]}],
               "tools": [{"google_search": {}}],
               "generationConfig": {"temperature": 0.2, "maxOutputTokens": 2000}}
    data = json.dumps(payload).encode()
    for model in ["gemini-2.5-flash", "gemini-2.0-flash"]:
        url = f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent?key={key}"
        try:
            req = urllib.request.Request(url, data=data, headers={"Content-Type": "application/json"})
            with urllib.request.urlopen(req, timeout=60) as r: resp = json.loads(r.read().decode())
            txt = "".join(p.get("text", "") for p in resp["candidates"][0]["content"].get("parts", [])).strip()
            if txt: return txt
        except urllib.error.HTTPError as e:
            detail = e.read().decode(errors="ignore")[:160].replace("\n", " ")
            print(f"  Search grounding HTTP {e.code} ({model}): {detail}")
            if e.code == 404: continue
            return None
        except Exception as e:
            print(f"  Search grounding failed: {e}"); return None
    return None

def research_facts(item):
    """Finds the concrete facts the headline promises, using web search to fill gaps in the article."""
    prompt = f"""Headline: {item['title']}
Article: {(item.get('text') or '')[:6000]}

Find the concrete facts needed to explain this headline fully.
- If the headline promises a number of items (e.g. "7 IPOs", "5 deals"), list EVERY item with its name and its money value.
- If it is about one company: company name, what it does, the amount, the investors, and what the money is for.
Use Google Search to fill any gap the article does not cover. Prefer facts confirmed by more than one source. Never guess a number.
Return ONLY JSON (no markdown):
{{"items": [{{"name": "...", "value": "...", "detail": "one short fact or empty"}}], "context": "one sentence of background", "sources": ["website names used"]}}"""
    txt = gemini_search(prompt)
    if not txt: return None
    m = re.search(r'\{.*\}', txt, flags=re.DOTALL)
    if not m: return None
    try:
        data = json.loads(m.group(0))
        if isinstance(data.get("items"), list) and data["items"]:
            return data
    except Exception: pass
    return None

def clean_script(data, list_mode=False):
    """Validates and tidies the AI script. Returns (script, word_count) or (None, 0)."""
    if not data or not isinstance(data.get("body"), list) or not data.get("hook"):
        return None, 0
    hook = " ".join(str(data["hook"]).split()[:10])
    min_words = 2 if list_mode else 4
    body = [" ".join(str(b).split()) for b in data["body"] if len(str(b).split()) >= min_words][:40 if list_mode else 18]
    cta = " ".join(str(data.get("cta") or "Follow for daily startup news").split()[:9])
    if len(body) < 3:
        return None, 0
    words = len(hook.split()) + sum(len(b.split()) for b in body) + len(cta.split())
    lo, hi = (50, 270) if list_mode else (60, 230)
    if not lo <= words <= hi:
        return None, words
    return {"hook": hook, "body": body, "cta": cta,
            "amount": norm_amount(str(data.get("amount", ""))),
            "caption": str(data.get("caption", "")).strip(),
            "hashtags": [str(t) for t in (data.get("hashtags") or DEFAULT_TAGS)][:12]}, words

def make_script(item):
    if SCRIPT_FILE and os.path.exists(SCRIPT_FILE):
        with open(SCRIPT_FILE) as f:
            print("  Using script from file:", SCRIPT_FILE)
            return json.load(f)
    ensure_full_text(item)
    list_mode = is_list_story(item["title"])
    print(f"  Story type: {'LIST (must name every item + value)' if list_mode else 'single story'}")
    facts = research_facts(item) if N.GEMINI_API_KEY else None
    if facts:
        item["_sources"] = [str(s) for s in (facts.get("sources") or [])][:3]
        lines = []
        for f in facts["items"][:30]:
            nm, val, det = str(f.get("name", "")).strip(), str(f.get("value", "")).strip(), str(f.get("detail", "")).strip()
            if nm: lines.append(f"- {nm}: {val}" + (f" ({det})" if det else ""))
        facts_txt = "\nVerified facts (use these exact names and values, do not change them):\n" + "\n".join(lines)
        if facts.get("context"): facts_txt += f"\nBackground: {facts['context']}"
        print(f"  Research: {len(lines)} fact(s) from article + web search")
    else:
        facts_txt = "\n(No extra research available - rely on the article.)"
    if list_mode:
        prompt = f"""Write the voiceover script for an Instagram Reel on this news.
The headline promises a list, so the script MUST name EVERY item and its value, one short line each. After watching, a viewer must be able to answer "which ones, and how much?".
Rules:
- English, simple spoken language, no jargon.
- Start with one line that sets up the story.
- Then one short line per item in the format "Name, value." (example: "InCred Holdings, Rs 1,494 crore."). Do not skip any item and do not write "and N more".
- Keep values exactly as given in the facts. Never invent or round a value.
- End with one or two lines on why it matters or what happens next.
- Up to about 220 words in total (roughly 120 seconds).

Return ONLY valid JSON (no markdown):
{{
 "hook": "max 9 words, bold statement or question that stops scrolling",
 "body": ["one-line setup", "one line per item: Name, value.", "...", "closing line: why it matters or what happens next"],
 "cta": "max 8 words, e.g. Follow for daily startup news",
 "amount": "single headline money figure, else empty string",
 "caption": "Instagram caption listing every item with its value, plus source credit",
 "hashtags": ["8-10 relevant hashtags starting with #"]
}}
Headline: {item['title']}
Article: {(item.get('text') or '')[:6000]}
{facts_txt}"""
    else:
        prompt = f"""You are a top Indian startup news creator. Write the voiceover script for an Instagram Reel that explains this news completely.

Rules:
- English, simple spoken language, no jargon. A first-time viewer must understand the whole story.
- Cover the topic completely, in this order: what happened -> the company names and what they do -> all key numbers (amounts, valuations, dates) -> the investors or partners involved -> the background or reason -> what the money will be used for -> why it matters -> what happens next.
- Use the specific names from the article and facts. Never say "several companies" or "some investors" when names are available.
- Write numbers with digits (e.g. "Rs 1,494 crore", "$3.5 million").
- Use as many short sentences as you need, up to about 190 words in total (roughly 110 seconds). Do not stop early if there is more to explain.

Return ONLY valid JSON (no markdown):
{{
 "hook": "max 9 words, bold statement or question that stops scrolling",
 "body": ["short sentences, one idea each, in the order above"],
 "cta": "max 8 words, e.g. Follow for daily startup news",
 "amount": "single headline money figure like Rs 6,000 Cr or $3.5 Mn, else empty string",
 "caption": "5-8 line Instagram caption with the key names and numbers and source credit",
 "hashtags": ["8-10 relevant hashtags starting with #"]
}}
Headline: {item['title']}
Article: {(item.get('text') or '')[:6000]}
{facts_txt}"""
    for attempt in range(2):
        data = gemini_json(prompt, temperature=0.4 if attempt == 0 else 0.2)
        script, words = clean_script(data, list_mode)
        if script:
            print(f"  AI script: {words} words, {len(script['body'])} lines")
            return script
        print(f"  Script attempt {attempt+1} rejected ({words} words), retrying...")
    print("  Using fallback script")
    title, text = item["title"], item.get("text") or ""
    sents = [s.strip() for s in re.split(r'(?<=[.!?])\s+', text) if 25 < len(s.strip()) < 180]
    name_re = re.compile(r'\b[A-Z][A-Za-z0-9&]+(?:\s+[A-Z][A-Za-z0-9&]+)+')
    def rank(i):
        s = sents[i]
        sc = (2 if AMOUNT_RE.search(s) else 0) + (2 if name_re.search(s) else 0)
        if re.search(r'ipo|rais|launch|open|acquir|invest|fund|list', s, re.I): sc += 1
        return (-sc, i)
    body, keys = [], []
    for i in sorted(sorted(range(len(sents)), key=rank)[:(20 if list_mode else 12)]):
        k = re.sub(r'\W+', ' ', sents[i].lower()).strip()[:60]
        if any(k in x or x in k for x in keys): continue      # skip near-duplicates
        keys.append(k); body.append(sents[i])
    body = body[:20] or [title]
    if list_mode:
        # A list story must read as "Name, value." - rebuild lines around the issue size, not price bands.
        lines, seen = [], set()
        for s_ in sents:
            m2 = re.search(r'(?:Rs\s?[\d,.]+|\$[\d,.]+\s?(?:million|billion|mn|bn))[- ]?(?:crore|cr)?\s+(?:IPO|issue|round|fundraise)', s_, re.I)
            if not m2: continue
            line = re.sub(r'^(?:The|A|An)\s+', '', s_[:m2.end()].strip())
            line = re.sub(r'^[A-Z][a-z-]+(?:\s+[a-z-]+){1,3}\s+(?=[A-Z])', '', line)   # drop "Precision components maker "
            if len(line) > 125 or len(line.split()) < 4: continue
            key = re.sub(r'\W+', ' ', line.lower())[:40]
            if key in seen: continue
            seen.add(key); lines.append(line)
        if len(lines) < 5:                                # only top up when the clean lines are too few
            for s_ in sents:
                if len(lines) >= 7: break
                m3 = re.search(r'(?:Rs\s?[\d,.]+|\$[\d,.]+\s?(?:million|billion|mn|bn))[- ]?(?:crore|cr)\b', s_, re.I)
                if not m3 or re.search(r'per share|price band', s_, re.I): continue
                line = re.sub(r'^(?:The|A|An)\s+', '', s_[:m3.end()].strip())
                line = re.sub(r'^[A-Z][a-z-]+(?:\s+[a-z-]+){1,3}\s+(?=[A-Z])', '', line)
                if len(line) > 125 or len(line.split()) < 4 or any(line[:30] == x[:30] for x in lines): continue
                if not re.search(r'\b[A-Z][A-Za-z0-9&]+(?:\s+[A-Z][A-Za-z0-9&]+)+', line): continue   # must name a company
                lines.append(line)
        lines = [x if x[-1] in '.!?' else x + '.' for x in lines]
        body = lines[:20] or body
    m = AMOUNT_RE.search(title) or AMOUNT_RE.search(text[:400])
    return {"hook": " ".join(title.split()[:8]), "body": body, "cta": "Follow for daily startup news",
            "amount": norm_amount(m.group(0)) if m else "", "caption": f"{title}\n\nSource: {item['source']}",
            "hashtags": DEFAULT_TAGS}

# ================= 3. VOICE =================
def estimate_words(text, dur):
    ws = text.split()
    weights = [len(w) + 2 for w in ws]
    total = sum(weights) or 1
    out, t = [], 0.0
    for w, wt in zip(ws, weights):
        d = dur * wt / total
        out.append({"w": w, "s": t, "e": t + d}); t += d
    return out

async def _edge_tts(text, path, rate=VOICE_RATE):
    import edge_tts
    c = edge_tts.Communicate(text, VOICE, rate=rate, boundary="WordBoundary")
    words, audio = [], b""
    async for ch in c.stream():
        if ch["type"] == "audio": audio += ch["data"]
        elif ch["type"] == "WordBoundary":
            words.append({"w": ch["text"], "s": ch["offset"] / 1e7, "e": (ch["offset"] + ch["duration"]) / 1e7})
    with open(path, "wb") as f: f.write(audio)
    return words

def gemini_tts(text, path):
    key = N.GEMINI_API_KEY
    if not key: raise RuntimeError("No TTS available")
    for model in ["gemini-2.5-flash-preview-tts", "gemini-2.5-pro-preview-tts"]:
        url = f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent?key={key}"
        payload = {"contents": [{"parts": [{"text": text}]}],
                   "generationConfig": {"responseModalities": ["AUDIO"],
                                        "speechConfig": {"voiceConfig": {"prebuiltVoiceConfig": {"voiceName": "Kore"}}}}}
        try:
            req = urllib.request.Request(url, data=json.dumps(payload).encode(), headers={"Content-Type": "application/json"})
            with urllib.request.urlopen(req, timeout=60) as r: resp = json.loads(r.read().decode())
            data = base64.b64decode(resp["candidates"][0]["content"]["parts"][0]["inlineData"]["data"])
            with wave.open(path, "wb") as wf:
                wf.setnchannels(1); wf.setsampwidth(2); wf.setframerate(24000); wf.writeframes(data)
            return estimate_words(text, len(data) / 2 / 24000)
        except Exception as e:
            print(f"  Gemini TTS {model} failed: {e}")
    raise RuntimeError("TTS failed")

def align_words(text, bwords):
    """Maps edge-tts word timings back to the original tokens.
    The voice engine sometimes times a whole phrase as one unit (e.g. "Rs 1,494 crore")
    and sometimes gives no timing for numerals at all, so we match 1..7 tokens per unit
    and interpolate anything that was left without a time."""
    toks = text.split()
    norm = lambda s: re.sub(r'\W+', '', s.lower())
    ntoks = [norm(t) for t in toks]
    out, ti = [], 0
    for b in bwords:
        nb = norm(b["w"])
        if not nb: continue
        found = None                                   # (start index, length)
        for k in range(ti, min(ti + 6, len(toks))):
            cat = ""
            for n in range(1, 8):
                if k + n > len(toks): break
                cat += ntoks[k + n - 1]
                if cat == nb or cat.startswith(nb):
                    found = (k, n); break
                if len(cat) >= len(nb): break
            if found: break
        if found is None:
            out.append({"w": b["w"], "s": b["s"], "e": b["e"]}); continue
        k, n = found
        for q in range(ti, k):                         # tokens the voice did not time
            out.append({"w": toks[q], "s": None, "e": None})
        ws = [len(toks[q]) + 1 for q in range(k, k + n)]
        total, t, span = sum(ws), b["s"], b["e"] - b["s"]
        for q, wt in zip(range(k, k + n), ws):
            d = span * wt / total
            out.append({"w": toks[q], "s": t, "e": t + d}); t += d
        ti = k + n
    for q in range(ti, len(toks)):
        out.append({"w": toks[q], "s": None, "e": None})
    i, m = 0, len(out)
    while i < m:
        if out[i]["s"] is not None:
            i += 1; continue
        j = i
        while j < m and out[j]["s"] is None: j += 1
        start = out[i - 1]["e"] if i > 0 else 0.0
        end = out[j]["s"] if j < m else start + 0.45 * (j - i)
        if end <= start: end = start + 0.3 * (j - i)
        weights = [len(out[q]["w"]) + 2 for q in range(i, j)]
        total, t = sum(weights) or 1, start
        for q, wt in zip(range(i, j), weights):
            d = (end - start) * wt / total
            out[q]["s"], out[q]["e"] = t, t + d
            t += d
        i = j
    return out or bwords

def tts(text, base, rate=None):
    """Returns (audio_path, words). Tries edge-tts, falls back to Gemini TTS."""
    rate = rate or VOICE_RATE
    mp3 = base + ".mp3"
    for attempt in range(5):
        try:
            words = asyncio.run(_edge_tts(text, mp3, rate))
            if os.path.getsize(mp3) > 1000 and words:
                return mp3, align_words(text, words)
        except Exception as e:
            print(f"  edge-tts attempt {attempt+1} failed: {str(e)[:90]}")
            if attempt < 4: time.sleep([3, 6, 12, 20][attempt])
    wav = base + ".wav"
    print("  Falling back to Gemini TTS")
    return wav, gemini_tts(text, wav)

def concat_audio(paths, out_wav, gap=GAP, tail=0.8):
    """Joins audio parts with a real silent gap between them (keeps caption timing accurate)."""
    cmd = [ffmpeg_path(), "-y"]
    for p in paths: cmd += ["-i", p]
    filt = ""
    for i in range(len(paths)):
        filt += f"[{i}:a]aformat=sample_fmts=fltp:channel_layouts=mono"
        if i > 0: filt += f",adelay={int(gap * 1000)}:all=1"
        filt += f"[a{i}];"
    filt += "".join(f"[a{i}]" for i in range(len(paths)))
    filt += f"concat=n={len(paths)}:v=0:a=1,apad=pad_dur={tail}[out]"
    cmd += ["-filter_complex", filt, "-map", "[out]", "-ar", "24000", out_wav]
    subprocess.run(cmd, check=True, capture_output=True)

# ================= 4. VIDEO =================
def wrap_text(text, font, max_w):
    lines, cur = [], ""
    for w in text.split():
        test = (cur + " " + w).strip()
        if font.getlength(test) <= max_w: cur = test
        else:
            if cur: lines.append(cur)
            cur = w
    if cur: lines.append(cur)
    return lines

class Background:
    """Animated gradient with two moving glows (computed at 1/3 size, upscaled)."""
    def __init__(self):
        self.w, self.h = W // 3, H // 3
        yy, xx = np.mgrid[0:self.h, 0:self.w].astype(np.float32)
        self.xs, self.ys = xx[0] / self.w, yy[:, 0] / self.h            # 1-D axes: glows are separable
        g = (yy / self.h)[..., None]
        dots = np.zeros((self.h, self.w), np.float32)                   # faint dot grid
        dots[::14, ::14] = 1.0
        self.base = (np.array(DARK, np.float32) * (1 - g) + np.array([30, 10, 52], np.float32) * g
                     + dots[..., None] * np.array([40, 50, 80], np.float32))
        self.c1 = np.array([0, 150, 150], np.float32) * 0.75
        self.c2 = np.array([170, 40, 190], np.float32) * 0.55
        rng = np.random.default_rng(7)
        noise = rng.integers(-2, 3, size=(H, W, 1), dtype=np.int16)     # static grain, shifted by +2 so that
        self.noise = Image.fromarray(np.repeat((noise + 2).astype(np.uint8), 3, axis=2))   # one saturating add restores it

    def frame(self, t):
        """Returns the background for time t as a PIL image (RGB, full size)."""
        cx, cy = 0.30 + 0.22 * np.sin(t * 0.45), 0.26 + 0.10 * np.cos(t * 0.37)
        g1 = np.exp(-((self.xs - cx) ** 2) / 0.045)[None, :] * np.exp(-(((self.ys - cy) * 1.78) ** 2) / 0.045)[:, None]
        cx, cy = 0.72 + 0.20 * np.cos(t * 0.33), 0.70 + 0.12 * np.sin(t * 0.41)
        g2 = np.exp(-((self.xs - cx) ** 2) / 0.06)[None, :] * np.exp(-(((self.ys - cy) * 1.78) ** 2) / 0.06)[:, None]
        img = self.base + g1[..., None] * self.c1 + g2[..., None] * self.c2
        arr = np.clip(img, 0, 255).astype(np.uint8)
        big = Image.fromarray(arr).resize((W, H), Image.BICUBIC)
        return ImageChops.add(big, self.noise, scale=1, offset=-2)

def centered_lines(draw, lines, font, y, fill, line_h, stroke=0):
    for ln in lines:
        w = font.getlength(ln)
        draw.text(((W - w) / 2, y), ln, font=font, fill=fill, stroke_width=stroke, stroke_fill=(0, 0, 0))
        y += line_h
    return y

def make_top_layer(source, date_str, f_semi):
    layer = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    d = ImageDraw.Draw(layer)
    bw = f_semi.getlength(BRAND) + 70
    d.rounded_rectangle(((W - bw) / 2, 120, (W + bw) / 2, 204), radius=42, fill=YELLOW + (255,))
    d.text(((W - f_semi.getlength(BRAND)) / 2, 131), BRAND, font=f_semi, fill=(15, 15, 25))
    sub = f"{source.upper()}   •   {date_str.upper()}"
    d.text(((W - f_semi.getlength(sub)) / 2, 232), sub, font=f_semi, fill=GREY + (255,))
    return layer

def make_headline_layer(text, font):
    layer = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    d = ImageDraw.Draw(layer)
    lines = wrap_text(text.upper(), font, 930)
    size = font.size
    path = getattr(font, "path", None)
    while len(lines) > 4 and size > 56 and path:
        size -= 6
        font = ImageFont.truetype(path, size)
        lines = wrap_text(text.upper(), font, 930)
    line_h = int(size * 1.16)
    y = 440 + (4 - len(lines)) * line_h // 2
    centered_lines(d, lines, font, y, WHITE + (255,), line_h, stroke=5)
    return layer

def make_chip(text, font, bg, fg=(10, 14, 28)):
    tw = font.getlength(text)
    img = Image.new("RGBA", (int(tw) + 90, font.size + 54), (0, 0, 0, 0))
    d = ImageDraw.Draw(img)
    d.rounded_rectangle((0, 0, img.width - 1, img.height - 1), radius=(img.height // 2), fill=bg + (255,))
    d.text(((img.width - tw) / 2, 20), text, font=font, fill=fg + (255,))
    return img

def render_chunk(words, hi, font, max_w=950):
    space = font.getlength(" ")
    lines, cur, cur_w = [], [], 0.0
    for i, w in enumerate(words):
        ww = font.getlength(w)
        if cur and cur_w + space + ww > max_w:
            lines.append(cur); cur, cur_w = [], 0.0
        cur.append((i, w, ww)); cur_w += (space if cur_w else 0) + ww
    if cur: lines.append(cur)
    line_h, pad_x, pad_y = int(font.size * 1.22), 46, 34
    bw = int(max(sum(ww for _, _, ww in l) + space * (len(l) - 1) for l in lines)) + 2 * pad_x
    bh = line_h * len(lines) + 2 * pad_y
    img = Image.new("RGBA", (bw, bh), (0, 0, 0, 0))
    d = ImageDraw.Draw(img)
    d.rounded_rectangle((0, 0, bw - 1, bh - 1), radius=44, fill=(0, 0, 0, 175))
    y = pad_y
    for l in lines:
        lw = sum(ww for _, _, ww in l) + space * (len(l) - 1)
        x = (bw - lw) / 2
        for i, w, ww in l:
            d.text((x, y), w, font=font, fill=(YELLOW if i == hi else WHITE) + (255,),
                   stroke_width=6, stroke_fill=(0, 0, 0))
            x += ww + space
        y += line_h
    return img

def build_chunks(words, max_words=3):
    chunks, cur = [], []
    for i, w in enumerate(words):
        cur.append(i)
        end_sentence = bool(re.search(r'[.!?]$', w["w"]))
        if len(cur) >= max_words or end_sentence or (len(cur) >= 2 and re.search(r',$', w["w"])):
            if end_sentence and len(cur) == 1 and chunks and len(chunks[-1]) < 4:
                chunks[-1].extend(cur)          # avoid lonely one-word caption
            else:
                chunks.append(cur)
            cur = []
    if cur: chunks.append(cur)
    for k, c in enumerate(chunks):
        c_start = words[c[0]]["s"]
        c_end = words[chunks[k + 1][0]]["s"] if k + 1 < len(chunks) else words[c[-1]]["e"] + 0.5
        chunks[k] = {"idx": c, "s": c_start, "e": c_end}
    return chunks

def render_video(item, script, words, audio_wav, out_mp4, body_start):
    bold, semi = font_file(FONT_BOLD), font_file(FONT_SEMI)
    f_head = load_font(bold, 86)
    f_cap = load_font(bold, 92)
    f_semi = load_font(semi, 44)
    f_chip = load_font(bold, 64)
    f_small = load_font(semi, 32)
    top = make_top_layer(item["source"], datetime.now(N.IST).strftime("%d %b %Y"), f_semi)
    head = make_headline_layer(script["hook"], f_head)
    static = Image.alpha_composite(top, head)       # top bar + headline, pasted once per frame
    sbox = static.getbbox()                         # only the rows that actually have pixels
    static_crop = static.crop(sbox)
    credit = f"SOURCE: {item['source'].upper()}   •   LINK IN CAPTION"
    credit_img = Image.new("RGB", (int(f_small.getlength(credit)) + 4, 48), DARK)
    ImageDraw.Draw(credit_img).text((2, 2), credit, font=f_small, fill=GREY)
    chip = make_chip(script.get("amount", ""), f_chip, TEAL) if script.get("amount") else None
    chunks = build_chunks(words)
    variants = {k: [render_chunk([words[i]["w"].upper() for i in c["idx"]], hi, f_cap) for hi in range(len(c["idx"]))]
                for k, c in enumerate(chunks)}
    bg = Background()
    dur = audio_duration(audio_wav)
    total = int((dur + 0.5) * FPS)
    os.makedirs(os.path.dirname(out_mp4), exist_ok=True)
    if dur > 50:                                    # long reels: keep the file well under Telegram's 50 MB limit
        venc = ["-c:v", "libx264", "-preset", "veryfast", "-crf", "23", "-maxrate", "1400k", "-bufsize", "2800k"]
    else:
        venc = ["-c:v", "libx264", "-preset", "medium", "-crf", "20"]
    cmd = [ffmpeg_path(), "-y", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{W}x{H}", "-r", str(FPS), "-i", "-",
           "-i", audio_wav] + venc + ["-pix_fmt", "yuv420p",
           "-c:a", "aac", "-b:a", "128k", "-shortest", "-movflags", "+faststart", out_mp4]
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stderr=subprocess.DEVNULL)
    for f in range(total):
        t = f / FPS
        img = bg.frame(t)
        if t < 0.45:                                   # headline pop-in
            img.paste(top, (0, 0), top)
            k = 0.82 + 0.18 * (t / 0.45)
            small = head.resize((int(W * k), int(H * k)), Image.BILINEAR)
            img.paste(small, ((W - small.width) // 2, (H - small.height) // 2), small)
        else:
            img.paste(static_crop, (sbox[0], sbox[1]), static_crop)
        if chip and t >= body_start:                   # money chip (above headline)
            y = 300 + int(40 * max(0.0, 1 - (t - body_start) / 0.3))
            img.paste(chip, ((W - chip.width) // 2, y), chip)
        for k, c in enumerate(chunks):                 # captions
            if c["s"] <= t < c["e"]:
                hi = 0
                for j, wi in enumerate(c["idx"]):
                    if t >= words[wi]["s"]: hi = j
                im = variants[k][hi]
                img.paste(im, ((W - im.width) // 2, 1250 - im.height // 2), im)
                break
        d = ImageDraw.Draw(img)                         # progress bar + credit
        d.rectangle((0, 1812, W, 1822), fill=(40, 46, 70))
        d.rectangle((0, 1812, int(W * min(1.0, t / max(dur, 0.1))), 1822), fill=YELLOW)
        img.paste(credit_img, ((W - credit_img.width) // 2, 1844))
        proc.stdin.write(img.tobytes())
    proc.stdin.close()
    proc.wait()
    return out_mp4

# ================= 5. TELEGRAM =================
def send_video(path, caption):
    if not N.TELEGRAM_BOT_TOKEN or not N.TELEGRAM_CHAT_ID:
        print(f"[DRY RUN] Would send video {path}\n{caption}\n---")
        return False
    url = f"https://api.telegram.org/bot{N.TELEGRAM_BOT_TOKEN}/sendVideo"
    boundary = "----ReelBoundary"
    fields = {"chat_id": N.TELEGRAM_CHAT_ID, "caption": caption[:1024], "width": W, "height": H,
              "supports_streaming": "true"}
    body = b""
    for k, v in fields.items():
        body += f"--{boundary}\r\nContent-Disposition: form-data; name=\"{k}\"\r\n\r\n{v}\r\n".encode()
    with open(path, "rb") as fh:
        body += (f"--{boundary}\r\nContent-Disposition: form-data; name=\"video\"; filename=\"reel.mp4\"\r\n"
                 f"Content-Type: video/mp4\r\n\r\n").encode() + fh.read() + b"\r\n"
    body += f"--{boundary}--\r\n".encode()
    req = urllib.request.Request(url, data=body, headers={"Content-Type": f"multipart/form-data; boundary={boundary}"})
    try:
        with urllib.request.urlopen(req, timeout=180) as r:
            print(f"  Telegram video sent: {r.status}")
            return True
    except Exception as e:
        print(f"  Telegram video failed: {e}")
        return False

# ================= MAIN =================
def synth(script, base, rate=None):
    """Voice-over for hook + body. Returns (hook_audio, body_audio, words, total_seconds)."""
    hook_audio, _ = tts(script["hook"], base + "_hook", rate=rate)
    body_text = " ".join(script["body"]) + " " + script.get("cta", "")
    body_audio, words = tts(body_text, base + "_body", rate=rate)
    return hook_audio, body_audio, words, audio_duration(hook_audio) + GAP + audio_duration(body_audio)

def telegram_captions(item, script, k, n):
    """Returns (caption_for_the_video, extra_message_or_None). Telegram video captions stop at 1024 characters."""
    esc = N.escape_html
    tags = " ".join(script.get("hashtags") or DEFAULT_TAGS)
    extra = [x for x in (item.get("_sources") or []) if x.lower() not in item["source"].lower()][:2]
    src_line = "\U0001F4F0 Source: " + esc(item["source"]) + (f" + {esc(', '.join(extra))}" if extra else "")
    full = (f"\U0001F3AC <b>Ready to post!</b>\n\n{esc(script['hook'])}\n\n{esc(script.get('caption', ''))}\n\n"
            f"{esc(tags)}\n\n{src_line}\n\U0001F517 {esc(item['link'])}")
    if len(full) <= 1024:
        return full, None
    short = (f"\U0001F3AC <b>Reel {k} of {n}</b>\n\n{esc(script['hook'])}\n\n"
             f"\U0001F4DD Full caption in the next message.\n\U0001F517 {esc(item['link'])}")
    return short, full[:4000]

def main():
    print(f"[{time.strftime('%Y-%m-%d %H:%M:%S')}] Reel Maker - scanning feeds (last {LOOKBACK_HOURS:g}h)...")
    cands = collect_candidates(LOOKBACK_HOURS)
    print(f"Fresh candidates: {len(cands)}")
    if not cands:
        print("Nothing new to turn into a reel."); return
    picks = pick_stories(cands, REELS_PER_RUN)
    made = load_reels()
    started = time.time()
    done = 0
    for k, item in enumerate(picks, 1):
        if k > 1 and time.time() - started > MAX_RUN_SECONDS:
            print(f"\nTime budget reached - stopping after {k-1} reel(s)."); break
        print(f"\n=== Reel {k} of {len(picks)} - {item['source']}: {item['title'][:80]}")
        try:
            base = os.path.join(OUT_DIR, "tmp_" + re.sub(r'\W+', '_', item["title"])[:30])
            os.makedirs(OUT_DIR, exist_ok=True)
            script = make_script(item)
            hook_audio, body_audio, words, total = synth(script, base)
            for rate in ("+20%", "+35%"):            # keep every reel within the length cap
                if total <= MAX_SECONDS: break
                print(f"  Script runs {total:.0f}s - speaking faster ({rate})")
                hook_audio, body_audio, words, total = synth(script, base, rate)
            if total > MAX_SECONDS and len(script["body"]) > 3:
                per_line = (total - audio_duration(hook_audio)) / len(script["body"])
                drop = min(int((total - MAX_SECONDS) / max(per_line, 0.1)) + 1, len(script["body"]) - 3)
                print(f"  Still {total:.0f}s - dropping the last {drop} line(s) to fit {MAX_SECONDS:.0f}s")
                script["body"] = script["body"][:-drop]
                hook_audio, body_audio, words, total = synth(script, base, "+35%")
            if total > MAX_SECONDS:
                print(f"  WARNING: reel is {total:.0f}s, above the {MAX_SECONDS:.0f}s cap")
            wav = base + ".wav"
            concat_audio([hook_audio, body_audio], wav)
            offset = audio_duration(hook_audio) + GAP
            for w in words: w["s"] += offset; w["e"] += offset
            if os.getenv("REEL_DEBUG"): print("  timings:", [(w["w"], round(w["s"], 2)) for w in words])
            out = os.path.join(OUT_DIR, "reel_" + time.strftime("%Y%m%d_%H%M%S") + ".mp4")
            print(f"  Rendering video ({total:.0f}s)...")
            render_video(item, script, words, wav, out, offset)
            for p in (hook_audio, body_audio, wav):
                try: os.remove(p)
                except Exception: pass
            cap, extra_msg = telegram_captions(item, script, k, len(picks))
            sent = send_video(out, cap)
            if sent and extra_msg: N.send_telegram(extra_msg)
            print(f"  Saved: {out}")
        except Exception as e:
            print(f"  FAILED to make reel: {e}")
            continue
        done += 1
        if sent or not (N.TELEGRAM_BOT_TOKEN and N.TELEGRAM_CHAT_ID):
            made[item["link"]] = time.strftime("%Y-%m-%d")     # only mark done when delivered
            save_reels(made)
    print(f"\nDone. {done} of {len(picks)} reel(s) created.")

if __name__ == "__main__":
    main()
