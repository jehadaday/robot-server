"""Text -> what the voice actually reads.

Only the text sent to the text-to-speech voice is changed here. The text shown on the robot screen is never touched.
The editable rules from the sheet ("نطق" rows) always run first, on the raw text, so they win over the built-in steps.
"""
import re

# ---------------------------------------------------------------- numbers -> Arabic words (spoken style)
_ONES_M = ["صفر", "واحد", "اثنين", "ثلاثة", "أربعة", "خمسة", "ستة", "سبعة", "ثمانية", "تسعة", "عشرة"]
_ONES_F = ["صفر", "واحدة", "اثنتين", "ثلاث", "أربع", "خمس", "ست", "سبع", "ثماني", "تسع", "عشر"]
_TEENS_M = {11: "أحد عشر", 12: "اثني عشر", 13: "ثلاثة عشر", 14: "أربعة عشر", 15: "خمسة عشر",
            16: "ستة عشر", 17: "سبعة عشر", 18: "ثمانية عشر", 19: "تسعة عشر"}
_TEENS_F = {11: "إحدى عشرة", 12: "اثنتي عشرة", 13: "ثلاث عشرة", 14: "أربع عشرة", 15: "خمس عشرة",
            16: "ست عشرة", 17: "سبع عشرة", 18: "ثماني عشرة", 19: "تسع عشرة"}
_TENS = {2: "عشرين", 3: "ثلاثين", 4: "أربعين", 5: "خمسين", 6: "ستين", 7: "سبعين", 8: "ثمانين", 9: "تسعين"}
_HUND = {1: "مئة", 2: "مئتين", 3: "ثلاثمئة", 4: "أربعمئة", 5: "خمسمئة", 6: "ستمئة", 7: "سبعمئة", 8: "ثمانمئة", 9: "تسعمئة"}
_SCALES = [(10 ** 9, "مليار", "مليارين", "مليارات"), (10 ** 6, "مليون", "مليونين", "ملايين"), (10 ** 3, "ألف", "ألفين", "آلاف")]

# feminine nouns: 3-10 before them lose the final ة ("ثلاث سنوات", not "ثلاثة سنوات")
_FEM_NOUNS = {"سنة", "سنوات", "ساعة", "ساعات", "مرحلة", "مراحل", "دقيقة", "دقائق", "وحدة", "وحدات", "مادة", "مواد",
              "محاضرة", "محاضرات", "درجة", "درجات", "كلية", "كليات", "جامعة", "جامعات", "دفعة", "دفعات", "مرة", "مرات",
              "نسخة", "فرصة", "فرص", "قاعة", "قاعات", "شعبة", "شعب", "ورقة", "أوراق", "صورة", "وثيقة", "وثائق", "فقرة", "نقطة", "نقاط"}


def _below_1000(n, fem=False):
    ones, teens = (_ONES_F, _TEENS_F) if fem else (_ONES_M, _TEENS_M)
    parts = []
    h, r = divmod(n, 100)
    if h:
        parts.append(_HUND[h])
    if r:
        if r <= 10:
            parts.append(ones[r])
        elif r < 20:
            parts.append(teens[r])
        else:
            t, o = divmod(r, 10)
            parts.append(f"{ones[o]} و{_TENS[t]}" if o else _TENS[t])
    return " و".join(parts)


def num_to_ar(n, fem=False):
    """0 .. 10**12-1 as spoken Arabic (colloquial-friendly forms: مئتين، عشرين، ألفين)."""
    if n == 0:
        return "صفر"
    parts = []
    for val, one, two, few in _SCALES:
        q, n = divmod(n, val)
        if not q:
            continue
        if q == 1:
            parts.append(one)
        elif q == 2:
            parts.append(two)
        elif q <= 10:
            parts.append(f"{_below_1000(q)} {few}")
        else:
            w = num_to_ar(q) if q >= 1000 else ("مئتي" if q == 200 else _below_1000(q))
            parts.append(f"{w} {one}")
    if n:
        parts.append(_below_1000(n, fem))
    return " و".join(parts)


def _digits_each(s):
    return " ".join(_ONES_M[int(c)] for c in s if c.isdigit())


_AR_DIGITS = str.maketrans("٠١٢٣٤٥٦٧٨٩٫٬", "0123456789.,")
_NUM_RE = re.compile(r"(?<![\w.])(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?(?:\s*%)?")


def _next_word(text, pos):
    m = re.match(r"\s*([؀-ۿ]+)", text[pos:])
    return m.group(1) if m else ""


def _numbers_ar(text):
    text = text.translate(_AR_DIGITS)
    # times 8:30 -> "ثمانية ونصف"
    def _time(m):
        h, mi = int(m.group(1)), int(m.group(2))
        if mi == 0:
            return num_to_ar(h)
        if mi == 30:
            return f"{num_to_ar(h)} ونصف"
        if mi == 15:
            return f"{num_to_ar(h)} وربع"
        if mi == 45:
            return f"{num_to_ar(h % 12 + 1)} إلا ربع"
        return f"{num_to_ar(h)} و{num_to_ar(mi)} دقيقة"
    text = re.sub(r"(?<!\d)([01]?\d|2[0-3]):([0-5]\d)(?!\d)", _time, text)
    # ranges 50-60 / 2026-2027 -> "X إلى Y"
    text = re.sub(r"(?<=\d)\s*[-–—]\s*(?=\d)", " إلى ", text)

    def _one(m):
        raw = m.group(0)
        pct = raw.rstrip().endswith("%")
        core = raw.rstrip("% \t").replace(",", "")
        has_comma = "," in raw
        if "." in core:
            ip, fp = core.split(".", 1)
            out = f"{num_to_ar(int(ip))} فاصلة {_digits_each(fp)}"
        elif (not has_comma and len(core) >= 9 and core.startswith("0")) or (not has_comma and len(core) >= 10) or \
                (core.startswith("0") and len(core) > 1):
            out = _digits_each(core)                       # phone numbers / codes: digit by digit
        else:
            n = int(core)
            fem = 3 <= n <= 10 and _next_word(m.string, m.end()) in _FEM_NOUNS
            out = num_to_ar(n, fem) if n < 10 ** 12 else _digits_each(core)
        return out + (" بالمئة" if pct else "")

    return _NUM_RE.sub(_one, text)


# ---------------------------------------------------------------- Latin words inside Arabic text
_LATIN_AR = {
    "ID": "آي دي", "IT": "آي تي", "GPA": "جي بي إي", "PDF": "بي دي إف", "WiFi": "واي فاي", "Wi-Fi": "واي فاي",
    "online": "أونلاين", "Facebook": "فيسبوك", "Instagram": "إنستغرام", "Telegram": "تلغرام", "WhatsApp": "واتساب",
    "Google": "غوغل", "Gmail": "جيميل", "Zoom": "زوم", "Teams": "تيمز", "Moodle": "مودل", "Excel": "إكسل", "Word": "وورد",
    "AI": "إي آي", "USB": "يو إس بي", "CV": "سي في", "QR": "كيو آر",
}
_LATIN_RE = re.compile(r"(?<![A-Za-z])(" + "|".join(re.escape(k) for k in sorted(_LATIN_AR, key=len, reverse=True)) + r")(?![A-Za-z])", re.I)


def _latin_ar(text):
    low = {k.lower(): v for k, v in _LATIN_AR.items()}
    return _LATIN_RE.sub(lambda m: low.get(m.group(1).lower(), m.group(1)), text)


# ---------------------------------------------------------------- clean-up shared by both languages
_JUNK = re.compile("[\U0001F000-\U0001FAFF☀-➿⬀-⯿︀-️​-‏‪-‮⁦-⁩ـ*#`~•·▪►◄→←↔]")
_END_PUNCT = ".!?؟:;،,"


def _clean(text, comma="،"):
    def _newlines(m):
        before = m.string[:m.start()].rstrip()
        return " " if (not before or before[-1] in _END_PUNCT) else comma + " "
    t = _JUNK.sub("", text)
    t = re.sub(r"[«»\"“”„]", "", t)
    t = re.sub(r"\s*\n+\s*", _newlines, t)
    t = re.sub(r"(?<!\d)\s+[-–—]\s+(?!\d)", comma + " ", t)
    t = t.replace("…", comma)
    return t


def _tidy(t):
    t = re.sub(r"\s+([،,.!?؟:;])", r"\1", t)
    t = re.sub(r"([،,]\s*){2,}", lambda m: m.group(0)[0] + " ", t)
    t = re.sub(r"[،,]\s*([.!?؟])", r"\1", t)
    t = re.sub(r"([:;؛])\s*[،,]", r"\1", t)
    t = re.sub(r"\s{2,}", " ", t)
    return t.strip(" ،,")


def _brackets_to_commas(t, comma):
    t = re.sub(r"\s*[(\[{]\s*", comma + " ", t)
    return re.sub(r"\s*[)\]}]\s*", comma + " ", t)


# ---------------------------------------------------------------- public
def speech_ar(text, prons=()):
    t = text or ""
    for a, b in prons:                                         # sheet rules first: they always win
        t = t.replace(a, b)
    t = re.sub(r"\(\s*ع\s*\)", "عليه السلام", t)
    t = re.sub(r"عل[يى]ه?ة? السلام", "عَلَيْهِ السَّلَام", t)       # spelled with marks so the voice does not swallow it
    t = _clean(t)
    t = _numbers_ar(t)
    t = _latin_ar(t)
    t = re.sub(r"\s*&\s*", " و", t)
    t = re.sub(r"(?<=[؀-ۿ])\s*/\s*(?=[؀-ۿ])", " أو ", t)
    t = _brackets_to_commas(t, "،")
    return _tidy(t)


def speech_en(text, prons=()):
    t = text or ""
    for a, b in prons:
        t = t.replace(a, b)
    t = re.sub(r"\(\s*(?:A\.?\s?S\.?|PBUH|ع)\s*\)", ", peace be upon him,", t, flags=re.I)
    t = _clean(t, ",")
    t = re.sub(r"(?<=\d)\s*[-–—]\s*(?=\d)", " to ", t)
    t = re.sub(r"\s*&\s*", " and ", t)
    t = _brackets_to_commas(t, ",")
    return _tidy(t)
