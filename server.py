"""University information-desk robot server.
ESP32 sends raw 8 kHz PCM -> Gemini transcribes -> wake name check -> Gemini picks the matching question
from the Google Sheet -> cached edge-tts voice + Arabic text pages (for the screen) go back to the robot."""
import array
import asyncio
import base64
import csv
import difflib
import hashlib
import io
import json
import math
import operator
import os
import re
import struct
import threading
import time
from collections import OrderedDict

import edge_tts
import miniaudio
import requests
from flask import Flask, Response, request

import arabic_text
import speech_text

API_KEY = os.environ.get("GEMINI_API_KEY", "")
API_KEYS = [k for k in (API_KEY, os.environ.get("GEMINI_API_KEY_2", "").strip()) if k]       # a 2nd key from another Google project has its own free quota
GROQ_KEY = os.environ.get("GROQ_API_KEY", "")                       # optional: Groq Whisper (speech->text) + small LLM (question matching), tried before Gemini
GROQ_STT = os.environ.get("GROQ_STT_MODEL", "whisper-large-v3")                # (the -turbo one is a bit faster but less accurate on dialect)
GROQ_LLMS = [m for m in [os.environ.get("GROQ_LLM_MODEL", ""), "openai/gpt-oss-20b", "openai/gpt-oss-120b", "qwen/qwen3.6-27b"] if m]   # llama-3.x were retired
GROQ_BASE = "https://api.groq.com/openai/v1"
ROBOT_TOKEN = os.environ.get("ROBOT_TOKEN", "")          # shared secret with the robot (set it on Render)
SHEET_URL = os.environ.get("SHEET_CSV_URL", "")          # Google Sheet link (published CSV or normal share link)
SHEET_REFRESH = 60                                       # seconds between sheet re-reads
MODELS_FAST = ["gemini-flash-lite-latest", "gemini-flash-latest", "gemini-3.1-flash-lite", "gemini-3.8-flash"]       # default: fastest first
MODELS_ACCURATE = ["gemini-flash-latest", "gemini-flash-lite-latest", "gemini-3.1-flash-lite", "gemini-3.8-flash"]    # sheet: دقة الفهم = عالية
GEMINI_BUDGET = 16                                        # seconds: total time one Gemini request may take (all models together)
VOICE = "ar-IQ-BasselNeural"                              # Iraqi male voice (ar-IQ-RanaNeural = female)
IN_RATE = 8000                                            # what the robot sends
OUT_RATE = 16000                                          # what the robot plays
AUDIO_TARGET = 4000                                       # speech level (RMS) quiet recordings are lifted towards
VOICE_DRIVE = 2.0                                         # voice loudness (1 = as is, 2 = louder, 3 = very loud)
AWAKE_WINDOW = 14                                         # seconds the robot keeps listening after "نعم"
HERE = os.path.dirname(os.path.abspath(__file__))
LOCAL_SHEET = os.path.join(HERE, "sheet_sample.csv")      # used until/unless the online sheet can be read

TRANSCRIBE = "اكتب بالضبط ما قيل في هذا التسجيل الصوتي نصاً فقط، بدون اي اضافة. اذا ما في كلام بشري واضح اكتب فقط كلمة IGNORE."
MOODS = {"happy", "sad", "surprised", "love", "star", "wink", "neutral"}
LEGACY_NAME_FORMS = ["روبوت", "روبت", "ربوت", "رووبوت", "روبووت", "روبوط", "روبو",
                     "باكورت", "ربا", "ربت", "ربوط", "رابوت", "ربوتو", "روبوتو"]       # last row: how Whisper often garbles the name
GREETING_WORDS = {"hey", "hi", "hello", "ok", "okay", "yo", "يا", "هلا", "اهلا", "هاي", "مرحبا", "هلو", "الو", "اي", "سلام", "السلام", "عليكم"}

app = Flask(__name__)
lock = threading.Lock()
awake_until = 0.0


# ---------------------------------------------------------------- text helpers
def _norm(t):
    t = re.sub(r"[ً-ْـ]", "", t or "")
    t = t.replace("أ", "ا").replace("إ", "ا").replace("آ", "ا").replace("ة", "ه").replace("ى", "ي")
    return re.sub(r"[^\w\s]", " ", t).strip().lower()


def wav_from_pcm(pcm: bytes, rate: int) -> bytes:
    header = b"RIFF" + struct.pack("<I", 36 + len(pcm)) + b"WAVEfmt "
    header += struct.pack("<IHHIIHH", 16, 1, 1, rate, rate * 2, 2, 16) + b"data" + struct.pack("<I", len(pcm))
    return header + pcm


# ---------------------------------------------------------------- Google Sheet knowledge
class KB:
    university = ""
    names = ["روبوت"]
    greeting = ""
    voice = ""        # sheet override: صوت (رنا / باسل)
    rate = ""         # sheet override: سرعة الصوت
    drive = ""        # sheet override: قوة الصوت (loudness 0.8 - 3)
    quality = ""      # sheet override: دقة الفهم (عالية = stronger model first, slower)
    prons = []        # sheet: نطق rows -> [(written, spoken)]
    items = []        # {"id","questions","spoken","screen","mood","norm"}
    digest = ""
    loaded_at = 0.0
    error = ""
    source = ""


kb = KB()


def sheet_url(u):
    u = (u or "").strip()
    if not u:
        return ""
    if "output=csv" in u or "format=csv" in u or "/pub?" in u and "csv" in u:
        return u
    m = re.search(r"/spreadsheets/d/([\w-]+)", u)
    if m and "/d/e/" not in u:
        g = re.search(r"gid=(\d+)", u)
        return f"https://docs.google.com/spreadsheets/d/{m.group(1)}/export?format=csv&gid={g.group(1) if g else 0}"
    return u


def split_questions(cell):
    return [q.strip() for q in re.split(r"[/|\n;؛]+", cell or "") if q.strip()]


def parse_sheet(text):
    rows = list(csv.reader(io.StringIO(text.lstrip("﻿"))))
    uni, names, greeting, items = "", [], "", []
    st = {"voice": "", "rate": "", "drive": "", "quality": "", "prons": []}
    for r in rows:
        r = [c.strip() for c in r]
        if not r or not r[0]:
            continue
        key = _norm(r[0])
        val = r[1] if len(r) > 1 else ""
        if key.startswith("#"):
            continue
        if key.startswith("اسم الجامعه") or key == "الجامعه":
            uni = "" if ("اكتب" in val or "..." in val) else val
            continue
        if key.startswith("اسم النداء") or key == "النداء" or key.startswith("اسم الروبوت"):
            names = [n.strip() for n in re.split(r"[/|،,;؛]+", val) if n.strip()]
            continue
        if key.startswith("رساله الترحيب") or key == "الترحيب":
            greeting = val
            continue
        if key.startswith("دقه الفهم") or key.startswith("نموذج الفهم") or key.startswith("دقه التعرف"):
            st["quality"] = val
            continue
        if key == "صوت" or key.startswith("صوت الروبوت"):
            st["voice"] = val
            continue
        if key.startswith("قوه الصوت") or key.startswith("مستوي الصوت") or key.startswith("علو الصوت"):
            st["drive"] = val
            continue
        if key.startswith("سرعه") or key == "السرعه":
            st["rate"] = val
            continue
        if key == "نطق" or key.startswith("تصحيح النطق"):
            tgt = r[2] if len(r) > 2 else ""
            if val and tgt:
                st["prons"].append((val, tgt))
            continue
        if key.startswith("الاسئله") or key in ("السؤال", "سؤال"):
            continue          # header row
        spoken = val
        if not spoken:
            continue
        screen = r[2] if len(r) > 2 and r[2] else spoken
        mood = r[3].strip().lower() if len(r) > 3 and r[3].strip().lower() in MOODS else "neutral"
        qs = split_questions(r[0])
        spoken_en = r[4] if len(r) > 4 else ""
        screen_en = r[5] if len(r) > 5 and r[5] else spoken_en
        if qs:
            items.append({"id": len(items) + 1, "questions": qs, "spoken": spoken, "screen": screen, "mood": mood,
                          "spoken_en": spoken_en, "screen_en": screen_en,
                          "norm": [_norm(q) for q in qs]})
    parse_sheet.settings = st
    return uni, names, greeting, items


def load_sheet(force=False):
    """Read the sheet (online if SHEET_CSV_URL is set, otherwise the bundled sample)."""
    url = sheet_url(SHEET_URL)
    text, src = None, ""
    if url:
        try:
            r = requests.get(url + ("&" if "?" in url else "?") + f"_cb={int(time.time())}", headers={"Cache-Control": "no-cache"}, timeout=12)      # cache-buster: Google may serve a stale copy
            r.encoding = "utf-8"
            if r.status_code == 200 and "<html" not in r.text[:300].lower():
                text, src = r.text, "online"
            else:
                kb.error = f"sheet http {r.status_code} (is it shared as 'anyone with the link'?)"
        except Exception as e:
            kb.error = f"sheet error {e}"
    if text is None and not kb.items:
        try:
            with open(LOCAL_SHEET, encoding="utf-8") as f:
                text, src = f.read(), "sample file"
        except Exception as e:
            kb.error += f" | no sample: {e}"
    if text is None:
        return
    d = hashlib.md5(text.encode()).hexdigest()
    if d == kb.digest and not force:
        kb.loaded_at = time.time()
        return
    uni, names, greeting, items = parse_sheet(text)
    kb.university, kb.names, kb.greeting, kb.items = uni, names or ["روبوت"], greeting, items
    st = getattr(parse_sheet, "settings", {})
    kb.voice, kb.rate, kb.prons = st.get("voice", ""), st.get("rate", ""), st.get("prons", [])
    kb.drive = st.get("drive", "")
    kb.quality = st.get("quality", "")
    kb.digest, kb.loaded_at, kb.source = d, time.time(), src
    if src == "online":
        kb.error = ""
    print(f"sheet loaded ({src}): {len(items)} questions ({sum(1 for i in items if i.get('spoken_en'))} with English answers), university={uni!r}, names={kb.names}")
    threading.Thread(target=prewarm, daemon=True).start()


def sheet_loop():
    while True:
        time.sleep(SHEET_REFRESH)
        try:
            load_sheet()
        except Exception as e:
            print("sheet loop error", e)


# ---------------------------------------------------------------- audio check
def analyze_audio(pcm, rate):
    """Measure the recording (logged) and gently lift quiet speech. -> (pcm, stats)."""
    s = array.array("h")
    s.frombytes(pcm[: len(pcm) // 2 * 2])
    n = len(s)
    st = {"seconds": round(n / rate, 2), "peak": 0, "speech": 0, "noise": 0, "snr_db": 0.0, "clipped_pct": 0.0, "gain": 1.0}
    if n < rate // 10:
        return pcm, st
    mean = sum(s) / n
    frame = max(1, rate // 50)                                 # 20 ms frames
    levels = []
    for i in range(0, n - frame + 1, frame):
        seg = s[i:i + frame:4]                                 # every 4th sample is plenty for a level, and 4x faster
        ms = sum(map(operator.mul, seg, seg)) / len(seg) - mean * mean
        levels.append(math.sqrt(ms) if ms > 0 else 0.0)
    levels.sort()
    noise = levels[len(levels) // 10]                          # quiet frames = room noise
    speech = levels[min(len(levels) - 1, int(len(levels) * 0.9))]   # loud frames = voice
    peak = max(max(s), -min(s))
    clipped = sum(1 for v in s if v >= 32000 or v <= -32000) if peak >= 32000 else 0      # full count only when something touched the ceiling
    st.update(peak=int(peak), speech=int(speech), noise=int(noise),
              snr_db=round(20 * math.log10(max(speech, 1) / max(noise, 1)), 1), clipped_pct=round(100 * clipped / n, 2))
    gain = 1.0
    if speech > 1:
        gain = min(6.0, AUDIO_TARGET / speech, 30000 / max(peak, 1))      # lift quiet voices, never past full scale
    if gain < 1.25:
        gain = 1.0
    st["gain"] = round(gain, 2)
    if gain == 1.0 and abs(mean) < 50:
        return pcm, st
    out = array.array("h", (max(-32768, min(32767, int((v - mean) * gain))) for v in s))
    return out.tobytes(), st


# ---------------------------------------------------------------- Gemini
_last_sorry = 0.0
_cool = {}          # model -> time until we skip it (quota exceeded / not available / too slow)
_tl = threading.local()


def models_order():
    q = _norm(kb.quality)
    return MODELS_ACCURATE if q.startswith(("عال", "دقي", "اعلي", "high", "accur", "best")) else MODELS_FAST


_kcool = {}         # (model, key index) -> time until that key is skipped for that model


def _call_model(model, body, plain, timeout):
    """One Gemini call, trying each API key in turn (a key whose quota is used up is skipped for a while).
    -> text or None (cooldowns are updated here)."""
    url = f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent"
    keys = API_KEYS or [API_KEY]
    t_start = time.time()
    tried = 0
    for i, key in enumerate(keys):
        if _kcool.get((model, i), 0) > time.time():
            continue
        left = timeout - (time.time() - t_start)
        if tried and left < 2:
            break
        tried += 1
        try:
            fast = json.loads(json.dumps(body))
            fast["generationConfig"]["thinkingConfig"] = {"thinkingBudget": 0}     # no "thinking" = faster
            t0 = time.time()
            r = requests.post(url, headers={"x-goog-api-key": key}, json=fast, timeout=max(2, left))
            if r.status_code == 400:          # model doesn't accept that setting: retry plain
                r = requests.post(url, headers={"x-goog-api-key": key}, json=plain,
                                  timeout=max(2, left - (time.time() - t0)))
            if r.status_code == 200:
                parts = r.json()["candidates"][0]["content"]["parts"]
                return "".join(p.get("text", "") for p in parts).strip()
            print("gemini", model, f"key{i + 1}", r.status_code, r.text[:200])
            if r.status_code == 429:
                _kcool[(model, i)] = time.time() + 600          # quota used up: not coming back within minutes
                continue                                         # the other key may still have quota
            if r.status_code == 503:
                _cool[model] = time.time() + 90
            elif r.status_code in (403, 404):
                _kcool[(model, i)] = time.time() + 3600
                if r.status_code == 404 or i == len(keys) - 1:
                    _cool[model] = time.time() + 3600
                continue
            return None
        except Exception as e:
            print("gemini error", model, e)
            _cool[model] = time.time() + 90          # slow right now: next requests go straight to the next model for a while
            return None
    if all(_kcool.get((model, i), 0) > time.time() for i in range(len(keys))):
        _cool[model] = max(_cool.get(model, 0), min(_kcool[(model, i)] for i in range(len(keys))))
    return None


def _gemini(body, budget=GEMINI_BUDGET):
    """Ask two models at the same time and take the first answer; if both fail, try the rest one by one,
    all inside one total time budget. The model that answered is kept in _tl.model."""
    from concurrent.futures import ThreadPoolExecutor, wait, FIRST_COMPLETED
    body = json.loads(json.dumps(body))
    body.setdefault("generationConfig", {}).setdefault("temperature", 0)        # same audio -> same text
    t_start = time.time()
    _tl.model = ""
    _tl.failed = False
    order = [m for m in models_order() if _cool.get(m, 0) <= t_start] or models_order()[:2]
    first, rest = order[:2], order[2:]
    left = budget - (time.time() - t_start)
    ex = ThreadPoolExecutor(max_workers=len(first))
    try:
        pending = {ex.submit(_call_model, m, body, body, min(9, left)): m for m in first}
        while pending:
            left = budget - (time.time() - t_start)
            if left <= 0:
                break
            done, _ = wait(list(pending), timeout=left, return_when=FIRST_COMPLETED)
            if not done:
                break
            for f in done:
                m = pending.pop(f)
                text = f.result()
                if text is not None:
                    _tl.model = m
                    return text
    finally:
        ex.shutdown(wait=False)          # a slower duplicate call may finish on its own; its answer is dropped
    for model in rest:
        left = budget - (time.time() - t_start)
        if left < 2:
            break
        text = _call_model(model, body, body, min(9, left))
        if text is not None:
            _tl.model = model
            return text
    _tl.failed = True
    return None


def transcribe(pcm, rate=IN_RATE):
    import base64
    audio = {"inlineData": {"mimeType": "audio/wav", "data": base64.b64encode(wav_from_pcm(pcm, rate)).decode()}}
    body = {"contents": [{"role": "user", "parts": [{"text": TRANSCRIBE}, audio]}], "generationConfig": {"maxOutputTokens": 150}}
    t = _gemini(body)
    print("transcript:", t)
    if not t or "IGNORE" in t:
        return None
    return t.strip()


def snippet(it, n=60):
    """Start of the answer: lets the model tell apart rows whose questions look alike (e.g. fees of different departments)."""
    t = re.sub(r"\s+", " ", fix_salam(it.get("spoken") or it.get("screen") or "")).strip()
    return t[:n] + ("…" if len(t) > n else "")


def listing_for(items):
    return "\n".join(f"{it['id']}: " + " / ".join(it["questions"][:6]) + f"  ⟵ {snippet(it)}" for it in items)


# ---------------------------------------------------------------- Groq (free): Whisper speech->text, then match the text to a sheet row
_groq_cool = {"stt": 0.0, "llm": 0.0}
WHISPER_JUNK = ("اشتركوا في القناة", "اشترك في القناة", "ترجمة نانسي قنقر", "شكرا للمشاهدة", "شكرا لمشاهدتكم",
                "subscribe to", "thanks for watching", "thank you for watching", "amara.org")


def _stt_hint():
    """Whisper imitates the style of this text: wake name first, then the college words and a sample question."""
    nm = kb.names[0] if kb.names else "روبوت"
    parts = [f"{nm}، " + (kb.items[0]["questions"][0] if kb.items and kb.items[0].get("questions") else ""), kb.university or ""]
    parts += [it["questions"][0] for it in kb.items[1:10] if it.get("questions")]
    return " . ".join(p for p in parts if p)[:400]


def _groq_stt(pcm, rate, language=None, hint=True):
    data = {"model": GROQ_STT, "response_format": "verbose_json", "temperature": "0"}
    if hint:
        data["prompt"] = _stt_hint()
    if language:
        data["language"] = language
    r = requests.post(GROQ_BASE + "/audio/transcriptions", headers={"Authorization": "Bearer " + GROQ_KEY},
                      files={"file": ("audio.wav", wav_from_pcm(pcm, rate), "audio/wav")}, data=data, timeout=7)
    if r.status_code != 200:
        print("groq stt", r.status_code, r.text[:160])
        _groq_cool["stt"] = time.time() + (120 if r.status_code in (401, 403) else 60 if r.status_code == 429 else 15)
        return None
    return r.json()


def _stt_is_junk(j):
    """Whisper invents sentences out of noise ('subscribe to the channel'): drop those."""
    text = (j.get("text") or "").strip()
    if len(re.sub(r"[\W_]+", "", text)) < 2:
        return True
    n = _norm(text)
    if any(_norm(p) in n for p in WHISPER_JUNK):
        return True
    segs = j.get("segments") or []
    return bool(segs) and all(s.get("no_speech_prob", 0) > 0.6 and s.get("avg_logprob", 0) < -0.8 for s in segs)


_groq_llm_cool = {}


def _groq_chat(prompt):
    """First available model of GROQ_LLMS answers; a model that does not exist / is out of quota is skipped for a while."""
    now = time.time()
    for model in GROQ_LLMS:
        if _groq_llm_cool.get(model, 0) > now:
            continue
        body = {"model": model, "messages": [{"role": "user", "content": prompt}], "temperature": 0, "max_tokens": 300}
        if model.startswith("openai/gpt-oss"):
            body["reasoning_effort"] = "low"
        try:
            r = requests.post(GROQ_BASE + "/chat/completions", headers={"Authorization": "Bearer " + GROQ_KEY}, json=body, timeout=5)
            if r.status_code != 200:
                print("groq llm", model, r.status_code, r.text[:160])
                _groq_llm_cool[model] = time.time() + (3600 if r.status_code in (400, 401, 403, 404) else 60 if r.status_code == 429 else 20)
                continue
            t = re.sub(r"<think>.*?</think>", "", r.json()["choices"][0]["message"].get("content") or "", flags=re.S).strip()
            if t:
                return t
        except Exception as e:
            print("groq llm error", model, e)
            _groq_llm_cool[model] = time.time() + 20
    return None


def groq_match(question):
    """-> ('item', item) | ('HELLO'|'THANKS'|'WHO'|'NONE', None). Clear local match first, else the LLM chooses among the 8 closest rows."""
    items = kb.items
    if not items:
        return "NONE", None
    q = _norm(question)
    scored = sorted(((local_score(q, it), it) for it in items), key=lambda x: -x[0])
    top1 = scored[0][0]
    top2 = scored[1][0] if len(scored) > 1 else 0.0
    if top1 >= 0.6 and top1 - top2 >= 0.15:
        return "item", scored[0][1]
    cands = [it for _, it in scored[:8]]
    prompt = (f"انت مصنف اسئلة لروبوت استعلامات في {kb.university or 'الجامعة'}. القائمة فيها رقم لكل سؤال معروف وصيغه وبداية جوابه.\n"
              f"{listing_for(cands)}\n\nسؤال الطالب (من تسجيل صوتي وقد فيه اخطاء سمع): «{question}»\n"
              "اكتب فقط رقم السطر الذي يسأل عن نفس الموضوع حتى لو اختلفت الصياغة او اللهجة او اللغة. "
              "اذا السؤال عن قسم معين فاختر سطر ذلك القسم ان وجد والا فالسطر العام. "
              "مجرد ترحيب او سلام: HELLO. شكر: THANKS. يسأل من انت: WHO. "
              "اذا الموضوع غير موجود في القائمة اكتب NONE ولا تختر سطراً بعيداً عن الموضوع. بدون اي شرح.")
    t = _groq_chat(prompt)
    print("groq match raw:", t)
    if t:
        up = t.upper()
        for k in ("HELLO", "THANKS", "WHO", "NONE"):
            if k in up:
                return k, None
        m = re.search(r"\d+", t)
        if m:
            for it in items:
                if it["id"] == int(m.group()):
                    return "item", it
        return "NONE", None
    return ("item", scored[0][1]) if top1 >= 0.35 else ("NONE", None)


def _groq_listen(pcm, rate):
    """-> (heard, kind, item), or None when Groq is unavailable (the caller then uses Gemini)."""
    if time.time() < _groq_cool["stt"]:
        return None
    try:
        j = _groq_stt(pcm, rate)
        if j is None:
            return None
        lang = (j.get("language") or "").lower()
        if lang not in ("arabic", "english", "ar", "en"):          # dialect sometimes detected as Persian/Urdu: ask again as Arabic
            j2 = _groq_stt(pcm, rate, "ar")
            if j2 is not None:
                j, lang = j2, "arabic"
    except Exception as e:
        print("groq stt error", e)
        _groq_cool["stt"] = time.time() + 15
        return None
    if _stt_is_junk(j):                                            # often just "." : the hint prompt can confuse Whisper, try once without it
        try:
            j2 = _groq_stt(pcm, rate, "ar", hint=False)
        except Exception as e:
            print("groq stt retry error", e)
            j2 = None
        if j2 is not None and not _stt_is_junk(j2):
            j, lang = j2, "arabic"
    text = re.sub(r"^[\W_]+", "", (j.get("text") or "").strip()).strip()
    j["text"] = text
    print("groq heard:", text, "| lang:", lang)
    _tl.model = "groq"
    if _stt_is_junk(j):
        return None, "JUNK", None                                   # Gemini decides whether real speech was there
    _tl.lang = "EN" if (lang.startswith("en") or is_english(text)) else "AR"
    if not starts_with_name(text):
        top = local_top(text, 1)
        if top and top[0][1] >= 0.7:                               # no name, but plainly a sheet question
            return text, "item", next(it for it in kb.items if it["id"] == top[0][0])
        return text, "RESCUE", None                                # maybe Whisper garbled the name: Gemini decides (also used when Groq finds no matching row: Gemini hears dialect better)
    kind, item = groq_match(strip_name(text) or text)
    return text, kind, item


def listen_and_match(pcm, rate=IN_RATE):
    """Groq first (fast, free); Gemini when Groq is down or cannot settle it. -> (heard, kind, item) ; heard None = nothing said."""
    items = kb.items
    _tl.lang = ""
    _tl.failed = False
    _tl.model = ""
    if GROQ_KEY and items:
        r = _groq_listen(pcm, rate)
        if r is not None:
            if r[1] == "JUNK":
                st = analyze_audio(pcm, rate)[1]
                if st.get("seconds", 0) < 0.4 or st.get("snr_db", 0) < 12:   # really just noise: no need to spend Gemini quota
                    return None, "NONE", None
            elif r[0] is None or r[1] not in ("RESCUE", "NONE"):        # nothing said, or Groq found a row / greeting: done
                return r
            lang = _tl.lang
            g = _gemini_listen(pcm, rate, items)
            if _tl.failed:                                  # Gemini unavailable too: keep Groq's text (ignored without the name), no apology for side talk
                _tl.failed, _tl.model, _tl.lang = False, "groq", lang
                return (r[0], "NONE", None) if r[1] != "JUNK" else (None, "NONE", None)
            return g
    return _gemini_listen(pcm, rate, items)


def _gemini_listen(pcm, rate, items):
    """One Gemini call: transcript + matched row."""
    import base64
    _tl.lang = ""
    if not items:
        return transcribe(pcm, rate), "NONE", None
    listing = listing_for(items if len(items) <= 120 else items[:120])
    prompt = (f"انت جهاز فهم كلام لروبوت استعلامات في {kb.university or 'الجامعة'}. التسجيل لشخص يسأل الروبوت بالعربية "
              "(غالباً باللهجة العراقية الجنوبية) او بالانجليزية، وقد يبدأ بنداء الروبوت مثل «روبوت».\n"
              "اكتب جوابك بهذا الشكل فقط (ثلاثة اجزاء تفصلها |||):\n"
              "الكلام المسموع ||| رقم السطر او كلمة ||| EN او AR\n\n"
              "1) ما قيل: انسخ الكلام كما قيل بنفس اللغة والحروف ولا تترجم (الانجليزي بحروف انجليزية). ابدأ بنداء الروبوت اذا قيل. "
              "اذا كلمة غير واضحة فاختر اقرب كلمة لها بالصوت والمعنى من كلمات القائمة ادناه (اسماء الاقسام والمصطلحات)، ولا تخترع كلمات غريبة.\n"
              "2) المطابقة: اختر رقم السطر الذي يسأل عن نفس الموضوع حتى لو اختلفت الصياغة او اللهجة او اللغة، وتجاهل نداء الروبوت. "
              "اذا السؤال عن قسم معين فاختر سطر ذلك القسم ان وجد والا فالسطر العام. "
              "ترحيب او سلام فقط: HELLO. شكر: THANKS. يسأل من انت او شنو تسوي: WHO. "
              "اذا الموضوع غير موجود في القائمة اصلاً (مثل الطقس او الرياضة او اسئلة عامة) اكتب NONE ولا تختر سطراً بعيداً عن الموضوع.\n"
              "3) اللغة: EN اذا السؤال بالانجليزية، والا AR.\n"
              "اذا ما في كلام بشري واضح (ضجيج او سعال او همهمة او صمت) اكتب IGNORE فقط.\n\n"
              "القائمة (الرقم: صيغ السؤال ⟵ بداية الجواب):\n" + listing)
    audio = {"inlineData": {"mimeType": "audio/wav", "data": base64.b64encode(wav_from_pcm(pcm, rate)).decode()}}
    t = _gemini({"contents": [{"role": "user", "parts": [{"text": prompt}, audio]}], "generationConfig": {"maxOutputTokens": 200}})
    print("merged raw:", t, "| model:", getattr(_tl, "model", ""))
    if not t or "IGNORE" in t:
        return None, "NONE", None
    if "|||" not in t:
        return t.strip(), None, None            # malformed: caller falls back to the 2-step path
    parts = [x.strip() for x in t.split("|||")]
    heard, code = parts[0], parts[1]
    if re.search(r"[<>]", heard) or heard in ("الكلام المسموع", "ما قيل"):   # model echoed the template instead of listening
        return None, "NONE", None
    _tl.lang = parts[2].upper() if len(parts) > 2 else ""
    up = code.upper()
    for k in ("HELLO", "THANKS", "WHO", "NONE"):
        if k in up:
            return heard, k, None
    m = re.search(r"\d+", code)
    if m:
        for it in items:
            if it["id"] == int(m.group()):
                return heard, "item", it
    return heard, "NONE", None


def fix_salam(t):
    """(ع) -> عليه السلام, so the robot reads / shows the full phrase."""
    return re.sub(r"\(\s*ع\s*\)", "عليه السلام", t or "")


# ---------------------------------------------------------------- language
def is_english(text):
    ar = len(re.findall(r"[\u0600-\u06FF]", text or ""))
    la = len(re.findall(r"[A-Za-z]", text or ""))
    return la > ar


VOICE_EN = "en-US-GuyNeural"
VOICE_EN_F = "en-US-JennyNeural"


# ---------------------------------------------------------------- wake name
def name_forms():
    forms = set()
    for n in kb.names:
        v = re.sub(r"^يا\s+", "", _norm(n))
        if v:
            forms.add(v)
        if v in ("روبوت",):
            forms.update(LEGACY_NAME_FORMS)
            forms.update(["robot", "robo", "roboat", "robbot", "rowboat", "robert"])
    return forms


def _word_is_name(w, forms):
    if w.startswith("يا") and len(w) > 3:
        w = w[2:]
    for f in forms:
        if " " in f:
            continue
        if w == f or (len(f) >= 4 and len(w) >= 4 and (f in w or difflib.SequenceMatcher(None, w, f).ratio() >= 0.8)):
            return True
    return False


def has_name(heard):
    n = _norm(heard)
    forms = name_forms()
    if any(" " in f and f in n for f in forms):
        return True
    return any(_word_is_name(w, forms) for w in n.split())


def starts_with_name(heard):
    """True only when the utterance BEGINS with the wake name (optionally after a greeting like 'يا' / 'هلا')."""
    n = _norm(heard)
    forms = name_forms()
    words = n.split()
    while words and words[0] in GREETING_WORDS:
        words = words[1:]
    if not words:
        return False
    head = " ".join(words[:3])
    if any(" " in f and head.startswith(f) for f in forms):
        return True
    return _word_is_name(words[0], forms)


def strip_name(heard):
    """Heard text without the wake name and greeting words."""
    n = _norm(heard)
    forms = name_forms()
    for f in forms:
        if " " in f:
            n = n.replace(f, " ")
    words = [w for w in n.split() if not _word_is_name(w, forms) and w not in GREETING_WORDS]
    return " ".join(words)


def strong_unnamed(heard, kind, item):
    """No wake name, but the sentence clearly IS one of the sheet questions: answer anyway (side talk matches nothing)."""
    if kind != "item" or not item:
        return False
    top = local_top(heard, 1)
    return bool(top) and top[0][0] == item["id"] and top[0][1] >= 0.7


def only_name(heard):
    return len(strip_name(heard)) < 4


# ---------------------------------------------------------------- matching a question to a sheet row
def _grams(s):
    s = f" {s} "
    return {s[i:i + 3] for i in range(max(1, len(s) - 2))}


def local_score(q, item):
    g = _grams(q)
    best = 0.0
    for nq in item["norm"]:
        h = _grams(nq)
        if g and h:
            best = max(best, len(g & h) / len(g | h))
    return best


def local_top(question, k=3):
    """Offline second opinion (character n-grams): only used for the log, to see when Gemini and the text disagree."""
    q = _norm(question)
    best = sorted(((local_score(q, it), it["id"]) for it in kb.items), reverse=True)[:k]
    return [(i, round(sc, 2)) for sc, i in best]


def match_question(question):
    """-> ('item', item) | ('HELLO'|'THANKS'|'WHO'|'NONE', None)"""
    items = kb.items
    if not items:
        return "NONE", None
    q = _norm(question)
    cands = items
    if len(items) > 80:
        cands = sorted(items, key=lambda it: -local_score(q, it))[:50]
    listing = listing_for(cands)
    prompt = (f"انت مصنف اسئلة لروبوت استعلامات في {kb.university or 'الجامعة'}. القائمة ادناه فيها رقم لكل سؤال معروف وصيغه وبداية جوابه.\n"
              f"{listing}\n\nسؤال الطالب (من تسجيل صوتي وقد فيه اخطاء سمع): «{question}»\n"
              "اكتب فقط رقم السطر الذي يسأل عن نفس الموضوع حتى لو اختلفت الصياغة او اللهجة او اللغة. "
              "اذا السؤال عن قسم معين فاختر سطر ذلك القسم ان وجد والا فالسطر العام. "
              "اذا كان مجرد ترحيب او سلام اكتب HELLO. اذا كان شكر اكتب THANKS. اذا كان يسأل من انت او شنو تسوي اكتب WHO. "
              "اذا الموضوع غير موجود في القائمة اصلاً اكتب NONE ولا تختر سطراً بعيداً عن الموضوع. لا تكتب اي شرح، فقط الرقم او الكلمة.")
    t = _gemini({"contents": [{"role": "user", "parts": [{"text": prompt}]}], "generationConfig": {"maxOutputTokens": 100}})
    print("match raw:", t)
    if t:
        up = t.upper()
        for k in ("HELLO", "THANKS", "WHO", "NONE"):
            if k in up:
                return k, None
        m = re.search(r"\d+", t)
        if m:
            for it in items:
                if it["id"] == int(m.group()):
                    return "item", it
        return "NONE", None
    # Gemini unreachable: fall back to local similarity
    best = max(items, key=lambda it: local_score(q, it))
    if local_score(q, best) >= 0.35:
        return "item", best
    return "NONE", None


def canned(kind, en=False):
    if en:
        return {"HELLO": ("Hello! How can I help you?", "happy"),
                "THANKS": ("You're welcome, happy to help!", "love"),
                "WHO": ("I'm the information desk robot. Ask me anything about the college.", "happy")}.get(
            kind, ("Sorry, I don't have an answer to this question. You can visit the information office or ask in a different way.", "neutral"))
    uni = f" في {kb.university}" if kb.university else ""
    if kind == "HELLO":
        return "هلا والله، شلون أكدر أساعدك؟", "happy"
    if kind == "THANKS":
        return "العفو، بخدمتك دائماً", "love"
    if kind == "WHO":
        return f"أنا روبوت الاستعلامات{uni}. اسألني عن اي معلومة تخص الجامعة.", "happy"
    return "عذراً، ما عندي جواب على هذا السؤال. تكدر تراجع شعبة الاستعلامات أو تسأل بطريقة ثانية.", "neutral"


def answer_for(heard, kind=None, item=None, en=False):
    """-> (spoken, screen, mood)"""
    if kind is None:
        question = strip_name(heard) or heard
        kind, item = match_question(question)
    if kind == "item":
        if en and item.get("spoken_en"):
            return item["spoken_en"], item.get("screen_en") or item["spoken_en"], item["mood"]
        return item["spoken"], item["screen"], item["mood"]
    text, mood = canned(kind, en)
    return text, text, mood


# ---------------------------------------------------------------- voice + screen caches
class LRU:
    def __init__(self, cap):
        self.cap, self.d, self.l = cap, OrderedDict(), threading.Lock()

    def get(self, k):
        with self.l:
            v = self.d.get(k)
            if v is not None:
                self.d.move_to_end(k)
            return v

    def put(self, k, v):
        with self.l:
            self.d[k] = v
            self.d.move_to_end(k)
            while len(self.d) > self.cap:
                self.d.popitem(last=False)


tts_cache = LRU(300)
page_cache = LRU(300)


def voice_name(en=False):
    v = _norm(kb.voice)
    if en:
        return VOICE_EN_F if (v.startswith("رنا") or "rana" in v or "انث" in v) else VOICE_EN
    if v.startswith("رنا") or "rana" in v or "انث" in v:
        return "ar-IQ-RanaNeural"
    if v.startswith("باسل") or "bassel" in v or "ذكر" in v:
        return "ar-IQ-BasselNeural"
    return VOICE


def voice_rate():
    r = (kb.rate or "").strip()
    n = _norm(r)
    if n.startswith("بطي"):
        return "-12%"
    if n.startswith("سريع"):
        return "+10%"
    m = re.fullmatch(r"([+-]?\d{1,2})\s*%?", r)
    if m and r:
        v = max(-40, min(40, int(m.group(1))))
        return f"{v:+d}%"
    return "+0%"


def voice_drive():
    try:
        return max(0.8, min(3.0, float((kb.drive or "").replace(",", "."))))
    except ValueError:
        return VOICE_DRIVE


def spoken_form(text, en=False):
    """The exact text the voice reads (numbers, brackets, (ع)/(AS), sheet pronunciation rules ...). Screen text is not touched."""
    return speech_text.speech_en(text, kb.prons) if en else speech_text.speech_ar(text, kb.prons)


async def _tts(text: str, voice: str, rate: str) -> bytes:
    mp3 = b""
    async for part in edge_tts.Communicate(text, voice, rate=rate).stream():
        if part["type"] == "audio":
            mp3 += part["data"]
    return mp3


def speak_pcm(text: str, en=None, voice=None) -> bytes:
    if en is None:
        en = is_english(text)
    voice, rate, drive = voice or voice_name(en), voice_rate(), voice_drive()
    said = spoken_form(text, en)
    key = f"{voice}|{rate}|{drive}|{said}"            # keyed by what is really spoken: editing a "نطق" row takes effect at once
    c = tts_cache.get(key)
    if c is not None:
        return c
    mp3 = asyncio.run(_tts(said, voice, rate))
    dec = miniaudio.decode(mp3, output_format=miniaudio.SampleFormat.SIGNED16, nchannels=1, sample_rate=OUT_RATE)
    samples = array.array("h", dec.samples.tobytes())
    peak = max(max(samples), -min(samples)) if samples else 0
    if peak > 0:                                   # normalise to ~90% of full scale: loud but never clipped
        k = drive                                # soft limiter: louder on average, no harsh clipping
        norm = math.tanh(k)
        samples = array.array("h", (int(30000 * math.tanh(k * v / peak) / norm) for v in samples))
    pcm = samples.tobytes()
    tts_cache.put(key, pcm)
    return pcm


def pages_for(text):
    c = page_cache.get(text)
    if c is None:
        c = arabic_text.render_pages(text)
        page_cache.put(text, c)
    return c


def prewarm():
    """Generate voices + screen pages for all answers in the background so replies are instant."""
    time.sleep(2)
    for t in [greeting_text(), "نعم، اسمعك"] + [canned(k)[0] for k in ("HELLO", "THANKS", "WHO", "NONE")]:
        try:
            speak_pcm(t); pages_for(t)
        except Exception as e:
            print("prewarm error", e)
    for k in ("HELLO", "THANKS", "WHO", "NONE"):
        try:
            t = canned(k, True)[0]; speak_pcm(t); pages_for(t)
        except Exception as e:
            print("prewarm error", e)
    try:
        speak_pcm("Yes, I'm listening")
    except Exception as e:
        print("prewarm error", e)
    for it in list(kb.items):
        try:
            pages_for(fix_salam(it["screen"]))
            speak_pcm(fix_salam(it["spoken"]))
            if it.get("spoken_en"):
                pages_for(it["screen_en"]); speak_pcm(it["spoken_en"])
        except Exception as e:
            print("prewarm error", e)
        time.sleep(0.2)
    print("prewarm done")


def greeting_text():
    if kb.greeting:
        return fix_salam(kb.greeting)
    uni = f" في {kb.university}" if kb.university else ""
    return f"أهلاً بيكم{uni}. أنا روبوت الاستعلامات، ناديني {kb.names[0]} واسألني."


def wants_wifi(heard):
    t = _norm(heard)
    has_net = any(w in t for w in ("وايفاي", "واي فاي", "الشبكه", "شبكه", "wifi", "wi fi"))
    has_chg = any(w in t for w in ("غير", "بدل", "تغيير", "اضبط", "اعداد", "جدد", "change"))
    return has_net and has_chg


def build_body(spoken, screen):
    pages = pages_for(screen)
    gfx = b"".join(pages)
    pcm = speak_pcm(spoken)
    headers = {"X-Gfx": str(len(gfx)), "X-Pages": str(len(pages)), "X-Dur": str(int(len(pcm) / (OUT_RATE * 2) * 1000))}
    return gfx + pcm, headers


# ---------------------------------------------------------------- routes
def authorized() -> bool:
    return (not ROBOT_TOKEN) or request.headers.get("X-Robot-Key") == ROBOT_TOKEN


def request_rate():
    """Sample rate of the uploaded audio (new firmware sends X-Rate: 16000; older firmware sends nothing = 8000)."""
    try:
        r = int(request.headers.get("X-Rate", IN_RATE))
    except ValueError:
        r = IN_RATE
    return r if r in (8000, 16000) else IN_RATE


@app.get("/ping")
def ping():
    return ("ok", 200) if authorized() else ("no", 403)


@app.get("/status")
def status():
    if not authorized():
        return ("no", 403)
    return Response(json.dumps({"university": kb.university, "names": kb.names, "questions": len(kb.items),
                                "source": kb.source, "error": kb.error, "age_s": int(time.time() - kb.loaded_at),
                                "tts_cached": len(tts_cache.d)}, ensure_ascii=False), mimetype="application/json")


@app.get("/reload")
def reload_sheet():
    if not authorized():
        return ("no", 403)
    load_sheet(force=True)
    return status()


@app.get("/hello")
def hello():
    if not authorized():
        return ("no", 403)
    return Response(speak_pcm(greeting_text()), mimetype="application/octet-stream")


@app.post("/talk")
def talk():
    global awake_until, _last_sorry
    if not authorized():
        return ("no", 403)
    rate = request_rate()
    pcm = request.get_data()
    if len(pcm) < rate // 2:
        return ("", 204)
    t0 = time.time()
    pcm, astats = analyze_audio(pcm, rate)
    if time.time() - kb.loaded_at > 20:                # sheet is re-read before answering (the background loop alone was not reliable)
        try:
            load_sheet()
        except Exception as e:
            print("sheet refresh error", e)
    heard, kind, item = listen_and_match(pcm, rate)    # slow network call: not under the lock
    en = ("EN" in getattr(_tl, "lang", "")) or is_english(heard or "")
    print(f"timing listen+match {time.time() - t0:.1f}s, lang={'EN' if en else 'AR'}, model={getattr(_tl, 'model', '')}, rate={rate}")
    print("audio:", astats)
    if heard:
        print("local top3:", local_top(strip_name(heard) or heard))
    if not heard:
        if getattr(_tl, "failed", False) and time.time() - _last_sorry > 20:      # Gemini unreachable: tell people instead of staying silent
            _last_sorry = time.time()
            try:
                body, headers = build_body("ما سمعتك زين، عيد من فضلك.", "ما سمعتك زين، عيد من فضلك")
                headers["X-Mood"] = "sad"
                return Response(body, mimetype="application/octet-stream", headers=headers)
            except Exception as e:
                print("sorry tts error", e)
        return ("", 204)
    with lock:
        awake = time.time() < awake_until or request.headers.get("X-Force") == "1"      # X-Force: robot button pressed
        if not awake:
            named = starts_with_name(heard)
            if not named and not strong_unnamed(heard, kind, item):
                print("ignored:", heard)
                return ("", 204)
            if not named:
                print("answering without the name (clear match):", heard)
            if named and only_name(heard):
                awake_until = time.time() + AWAKE_WINDOW
                print("wake only ->", heard)
                return Response(speak_pcm("Yes, I'm listening", True) if en else speak_pcm("نعم، اسمعك", False), mimetype="application/octet-stream", headers={"X-Awake": "1"})
        awake_until = 0
        spoken, screen, mood = answer_for(heard, kind, item, en)
        spoken, screen = fix_salam(spoken), fix_salam(screen)
        wifi_cmd = wants_wifi(heard)
        if wifi_cmd:
            spoken, screen, mood = "تمام، اتصل بشبكة Robot-Setup من موبايلك واختار الوايفاي الجديد.", "اتصل بشبكة Robot-Setup", "happy"
    print("heard:", heard, "| lang:", "EN" if en else "AR", "| kind:", kind, "| has_en_answer:", bool(item and item.get("spoken_en")), "| reply:", spoken, "|", mood)
    try:
        t1 = time.time()
        body, headers = build_body(spoken, screen)
        print(f"timing voice+pages {time.time() - t1:.1f}s, total {time.time() - t0:.1f}s")
    except Exception as e:
        print("tts error", e)
        return ("", 500)
    headers["X-Mood"] = mood
    if wifi_cmd:
        headers["X-Wifi"] = "1"
    return Response(body, mimetype="application/octet-stream", headers=headers)


# ---------------------------------------------------------------- lab: hear the voice / try questions without the robot
LAB_VOICES = {"rana": "ar-IQ-RanaNeural", "bassel": "ar-IQ-BasselNeural", "guy": VOICE_EN, "jenny": VOICE_EN_F}


def _json(obj, code=200):
    return Response(json.dumps(obj, ensure_ascii=False), status=code, mimetype="application/json")


def _lab_result(heard, kind, item, lang, ms, model, astats=None, rate=None):
    en = ("EN" in (lang or "")) or is_english(heard or "")
    out = {"heard": heard, "kind": kind, "lang": "EN" if en else "AR", "ms": ms, "model": model, "audio": astats, "rate": rate}
    if heard:
        out["wake"] = starts_with_name(heard)
        out["only_name"] = only_name(heard)
        out["local_top3"] = local_top(strip_name(heard) or heard)
    if item:
        out["item_id"] = item["id"]
        out["matched"] = item["questions"][0]
        out["answer"] = item["spoken_en"] if (en and item.get("spoken_en")) else item["spoken"]
    elif kind in ("HELLO", "THANKS", "WHO", "NONE"):
        out["answer"] = canned(kind, en)[0]
    return out


@app.get("/lab")
def lab_page():
    with open(os.path.join(HERE, "lab.html"), encoding="utf-8") as f:
        return Response(f.read(), mimetype="text/html")


@app.get("/lab/answers")
def lab_answers():
    if not authorized():
        return ("no", 403)
    items = [{"id": it["id"], "q": it["questions"][0], "ar": it["spoken"], "en": it.get("spoken_en", "")} for it in kb.items]
    return _json({"university": kb.university, "voice": voice_name(False), "voice_en": voice_name(True), "rate": voice_rate(),
                  "drive": voice_drive(), "models": models_order(), "quality": kb.quality or "سريعة", "prons": len(kb.prons),
                  "items": items})


@app.post("/lab/say")
def lab_say():
    if not authorized():
        return ("no", 403)
    d = request.get_json(silent=True) or {}
    text = (d.get("text") or "").strip()[:700]
    if not text:
        return _json({"error": "اكتب نص"}, 400)
    lang = d.get("lang", "auto")
    en = is_english(text) if lang == "auto" else (lang == "en")
    voice = LAB_VOICES.get(d.get("voice", ""))
    t0 = time.time()
    try:
        pcm = speak_pcm(text, en, voice)
    except Exception as e:
        print("lab say error", e)
        return _json({"error": f"فشل توليد الصوت: {e}"}, 500)
    return _json({"said": spoken_form(text, en), "voice": voice or voice_name(en), "seconds": round(len(pcm) / (OUT_RATE * 2), 1),
                  "ms": int((time.time() - t0) * 1000), "wav": base64.b64encode(wav_from_pcm(pcm, OUT_RATE)).decode()})


@app.post("/lab/listen")
def lab_listen():
    if not authorized():
        return ("no", 403)
    rate = request_rate()
    pcm = request.get_data()
    if len(pcm) < rate // 2:
        return _json({"error": "التسجيل قصير جداً"}, 400)
    pcm, astats = analyze_audio(pcm, rate)
    t0 = time.time()
    heard, kind, item = listen_and_match(pcm, rate)
    ms = int((time.time() - t0) * 1000)
    model, lang = getattr(_tl, "model", ""), getattr(_tl, "lang", "")
    if heard and kind is None:                      # malformed merged answer: same 2-step fallback as the robot
        kind, item = match_question(strip_name(heard) or heard)
    return _json(_lab_result(heard, kind or "NONE", item, lang, ms, model, astats, rate))


@app.post("/lab/match")
def lab_match():
    if not authorized():
        return ("no", 403)
    d = request.get_json(silent=True) or {}
    text = (d.get("text") or "").strip()[:300]
    if not text:
        return _json({"error": "اكتب سؤال"}, 400)
    t0 = time.time()
    kind, item = match_question(strip_name(text) or text)
    return _json(_lab_result(text, kind, item, "EN" if is_english(text) else "AR", int((time.time() - t0) * 1000), getattr(_tl, "model", "")))


@app.get("/")
def index():
    return "robot server running"


load_sheet(force=True)
threading.Thread(target=sheet_loop, daemon=True).start()
