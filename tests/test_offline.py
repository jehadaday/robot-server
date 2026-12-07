import time
"""Offline tests: Gemini and the TTS library are replaced by stand-ins, so they run anywhere (no keys, no internet).
Run:  python -m pytest tests -q
"""
import array
import asyncio
import math
import os
import sys
import types

import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

# ---- stand-ins for libraries that need the internet / native code (only if they are not installed)
TTS_CALLS = []          # (text, voice, rate) every time the "voice" is asked to speak


def _install_stubs():
    try:
        import edge_tts  # noqa: F401
        real_edge = True
    except ImportError:
        real_edge = False
    if not real_edge:
        m = types.ModuleType("edge_tts")

        class Communicate:
            def __init__(self, text, voice, rate="+0%"):
                self.text, self.voice, self.rate = text, voice, rate

            async def stream(self):
                TTS_CALLS.append((self.text, self.voice, self.rate))
                yield {"type": "audio", "data": b"MP3:" + self.text.encode()}
        m.Communicate = Communicate
        sys.modules["edge_tts"] = m
        mm = types.ModuleType("miniaudio")

        class SampleFormat:
            SIGNED16 = 1
        mm.SampleFormat = SampleFormat

        def decode(data, output_format=None, nchannels=1, sample_rate=16000):
            n = sample_rate // 2
            a = array.array("h", (int(8000 * math.sin(i / 7)) for i in range(n)))
            return types.SimpleNamespace(samples=a)
        mm.decode = decode
        sys.modules["miniaudio"] = mm


_install_stubs()
os.environ.setdefault("GEMINI_API_KEY", "test")
os.environ["ROBOT_TOKEN"] = "secret"
os.environ["SHEET_CSV_URL"] = ""
import threading  # noqa: E402
_real_start = threading.Thread.start
threading.Thread.start = lambda self: None          # no background sheet loop / prewarm while testing
import server  # noqa: E402
threading.Thread.start = _real_start
import speech_text  # noqa: E402

SHEET = """اسم الجامعة,كلية الإمام الكاظم (ع),,,,
اسم النداء,روبوت,,,,
صوت,رنا,,,,
دقة الفهم,عالية,,,,
نطق,ميسان,مَيْسَان,,,
الأسئلة,الجواب المنطوق,النص على الشاشة,الشعور,Spoken answer (English),Screen text (English)
كم القسط / شكد القسط / how much are the fees,الدراسة الصباحية مجانية والمسائية مليون وخمسمئة ألف دينار,الصباحية مجانية,neutral,Morning study is free; evening is 1,500,000 dinars,Morning is free,neutral
متى تأسست الكلية / when was the college founded,تأسست الكلية (ع) سنة 2004 في بغداد وفرع ميسان,تأسست 2004,neutral,Imam Al-Kadhim (AS) College was founded in 2004,Founded 2004,neutral
"""


class Resp:
    def __init__(self, text, code=200):
        self.status_code, self._t = code, text
        self.text = text

    def json(self):
        return {"candidates": [{"content": {"parts": [{"text": self._t}]}}]}


@pytest.fixture(autouse=True)
def fresh(monkeypatch):
    TTS_CALLS.clear()
    server.tts_cache.d.clear()
    server._cool.clear()
    server.kb.digest = ""
    uni, names, greeting, items = server.parse_sheet(SHEET)
    st = server.parse_sheet.settings
    server.kb.university, server.kb.names, server.kb.greeting, server.kb.items = uni, names, greeting, items
    server.kb.voice, server.kb.rate, server.kb.prons, server.kb.drive, server.kb.quality = st["voice"], st["rate"], st["prons"], st["drive"], st["quality"]
    server.kb.loaded_at = 1e18          # never re-read the sheet during tests
    server.awake_until = 0
    yield


def client():
    return server.app.test_client()


H = {"X-Robot-Key": "secret"}


def pcm_sine(seconds, rate, amp, freq=300, dc=0):
    return array.array("h", (int(dc + amp * math.sin(2 * math.pi * freq * i / rate)) for i in range(int(seconds * rate)))).tobytes()


# ------------------------------------------------------------------ sheet settings
def test_quality_setting_switches_model_order():
    assert server.kb.quality == "عالية"
    assert server.models_order() == server.MODELS_ACCURATE
    server.kb.quality = ""
    assert server.models_order() == server.MODELS_FAST
    server.kb.quality = "دقيق"
    assert server.models_order() == server.MODELS_ACCURATE


# ------------------------------------------------------------------ Gemini wrapper
def test_gemini_temperature_zero_and_model_recorded(monkeypatch):
    seen = []

    def post(url, headers=None, json=None, timeout=0):
        seen.append((url, json, timeout))
        return Resp("ok")
    monkeypatch.setattr(server.requests, "post", post)
    assert server._gemini({"contents": []}) == "ok"
    assert seen[0][1]["generationConfig"]["temperature"] == 0
    assert server._tl.model == server.MODELS_ACCURATE[0]
    assert server.MODELS_ACCURATE[0] in seen[0][0]


def test_gemini_slow_model_falls_through_and_is_skipped_next_time(monkeypatch):
    for m in list(server._cool):
        server._cool.pop(m)
    slow = server.models_order()[0]
    calls = []

    def post(url, headers=None, json=None, timeout=0):
        calls.append(url)
        if slow + ":" in url:
            raise server.requests.Timeout("slow")
        return Resp("fine")
    monkeypatch.setattr(server.requests, "post", post)
    assert server._gemini({"contents": []}) == "fine"
    assert any(slow + ":" in u for u in calls)
    assert server._tl.model and server._tl.model != slow
    import time as _t
    _t.sleep(0.2)                     # the slow duplicate finishes on its own thread and marks its cooldown
    calls.clear()
    assert server._gemini({"contents": []}) == "fine"
    assert not any(slow + ":" in u for u in calls)          # cooled down: straight to the next model


def test_gemini_all_cooled_still_tries_first(monkeypatch):
    for m in server.MODELS_ACCURATE:
        server._cool[m] = 1e18
    monkeypatch.setattr(server.requests, "post", lambda *a, **k: Resp("x"))
    assert server._gemini({"contents": []}) == "x"


def test_gemini_budget_stops_the_loop(monkeypatch):
    t = [1000.0]
    monkeypatch.setattr(server.time, "time", lambda: t[0])
    n = []

    def post(url, headers=None, json=None, timeout=0):
        n.append(timeout)
        t[0] += 9
        raise server.requests.Timeout("slow")
    monkeypatch.setattr(server.requests, "post", post)
    assert server._gemini({"contents": []}, budget=16) is None
    assert len(n) <= 3 and max(n) <= 9               # stops inside the budget; not four full waits


# ------------------------------------------------------------------ merged prompt
def test_merged_prompt_has_snippets_rules_and_parses(monkeypatch):
    got = {}

    def post(url, headers=None, json=None, timeout=0):
        got["body"] = json
        return Resp("روبوت كم القسط ||| 1 ||| AR")
    monkeypatch.setattr(server.requests, "post", post)
    heard, kind, item = server.listen_and_match(pcm_sine(1, 8000, 3000), 8000)
    assert (heard, kind, item["id"]) == ("روبوت كم القسط", "item", 1)
    text = got["body"]["contents"][0]["parts"][0]["text"]
    assert "⟵ الدراسة الصباحية مجانية" in text                 # answer snippet next to the question variants
    assert "NONE" in text and "IGNORE" in text and "EN او AR" in text
    assert got["body"]["generationConfig"]["temperature"] == 0


def test_merged_prompt_sends_the_real_rate(monkeypatch):
    import base64
    got = {}

    def post(url, headers=None, json=None, timeout=0):
        got["audio"] = json["contents"][0]["parts"][1]["inlineData"]["data"]
        return Resp("hello ||| NONE ||| EN")
    monkeypatch.setattr(server.requests, "post", post)
    server.listen_and_match(pcm_sine(1, 16000, 3000), 16000)
    wav = base64.b64decode(got["audio"])
    assert int.from_bytes(wav[24:28], "little") == 16000


# ------------------------------------------------------------------ audio analysis
def test_quiet_audio_is_lifted_and_dc_removed():
    pcm = pcm_sine(1, 8000, 800, dc=400)
    out, st = server.analyze_audio(pcm, 8000)
    assert st["gain"] > 1.5 and st["speech"] < 1000
    a = array.array("h"); a.frombytes(out)
    assert abs(sum(a) / len(a)) < 20 and max(a) > 1500 and max(a) <= 32767


def test_loud_audio_untouched_and_clipping_reported():
    pcm = pcm_sine(1, 8000, 32767, freq=200)
    out, st = server.analyze_audio(pcm, 8000)
    assert out == pcm and st["gain"] == 1.0 and st["clipped_pct"] > 0


def test_short_audio_unchanged():
    pcm = pcm_sine(0.05, 8000, 500)
    out, st = server.analyze_audio(pcm, 8000)
    assert out == pcm


def test_gain_never_clips():
    pcm = pcm_sine(0.5, 8000, 900) + pcm_sine(0.5, 8000, 20000, freq=50)
    out, st = server.analyze_audio(pcm, 8000)
    a = array.array("h"); a.frombytes(out)
    assert max(a) <= 32767 and min(a) >= -32768


# ------------------------------------------------------------------ pronunciation
def test_spoken_form_keys_cache_so_rule_edits_apply_at_once():
    server.speak_pcm("تأسست في ميسان")
    assert "مَيْسَان" in TTS_CALLS[-1][0]
    n = len(TTS_CALLS)
    server.speak_pcm("تأسست في ميسان")
    assert len(TTS_CALLS) == n                       # cached
    server.kb.prons = [("ميسان", "مَيسَان")]
    server.speak_pcm("تأسست في ميسان")
    assert len(TTS_CALLS) == n + 1 and "مَيسَان" in TTS_CALLS[-1][0]


def test_english_gets_rules_and_peace_be_upon_him():
    server.kb.prons = [("Maysan", "May-san")]
    server.speak_pcm("Imam Al-Kadhim (AS) College, Maysan branch", True)
    said, voice, _ = TTS_CALLS[-1]
    assert "peace be upon him" in said and "May-san" in said and "(AS)" not in said
    assert voice == "en-US-JennyNeural"            # sheet voice = رنا -> female English voice


def test_arabic_numbers_and_salam_spoken():
    server.speak_pcm("تأسست الكلية (ع) سنة 2004")
    said = TTS_CALLS[-1][0]
    assert "ألفين وأربعة" in said and "(ع)" not in said and "عَلَيْهِ السَّلَام" in said


# ------------------------------------------------------------------ /talk
def test_talk_requires_key():
    assert client().post("/talk", data=b"x" * 9000).status_code == 403


def test_talk_16k_header_and_answer(monkeypatch):
    seen = {}

    def post(url, headers=None, json=None, timeout=0):
        seen["rate"] = int.from_bytes(__import__("base64").b64decode(json["contents"][0]["parts"][1]["inlineData"]["data"])[24:28], "little")
        return Resp("روبوت كم القسط ||| 1 ||| AR")
    monkeypatch.setattr(server.requests, "post", post)
    r = client().post("/talk", data=pcm_sine(2, 16000, 3000), headers={**H, "X-Rate": "16000"})
    assert r.status_code == 200 and seen["rate"] == 16000
    assert int(r.headers["X-Dur"]) > 0 and int(r.headers["X-Pages"]) >= 1


def test_talk_old_firmware_without_rate_header(monkeypatch):
    seen = {}

    def post(url, headers=None, json=None, timeout=0):
        seen["rate"] = int.from_bytes(__import__("base64").b64decode(json["contents"][0]["parts"][1]["inlineData"]["data"])[24:28], "little")
        return Resp("robot how much are the fees ||| 1 ||| EN")
    monkeypatch.setattr(server.requests, "post", post)
    r = client().post("/talk", data=pcm_sine(2, 8000, 3000), headers=H)
    assert r.status_code == 200 and seen["rate"] == 8000
    assert "Morning study is free" in TTS_CALLS[-1][0]            # English answer spoken


def test_talk_bad_rate_header_falls_back_to_8000(monkeypatch):
    monkeypatch.setattr(server.requests, "post", lambda *a, **k: Resp("روبوت ||| HELLO ||| AR"))
    r = client().post("/talk", data=pcm_sine(2, 8000, 3000), headers={**H, "X-Rate": "abc"})
    assert r.status_code == 200


def test_talk_ignores_side_talk_without_name(monkeypatch):
    monkeypatch.setattr(server.requests, "post", lambda *a, **k: Resp("اليوم الجو حار مرة وما اطيق ||| 1 ||| AR"))
    assert client().post("/talk", data=pcm_sine(2, 8000, 3000), headers=H).status_code == 204


def test_talk_answers_clear_sheet_question_without_name(monkeypatch):
    monkeypatch.setattr(server.requests, "post", lambda *a, **k: Resp("شكد القسط ||| 1 ||| AR"))
    assert client().post("/talk", data=pcm_sine(2, 8000, 3000), headers=H).status_code == 200


def test_talk_too_short():
    assert client().post("/talk", data=b"\0" * 100, headers=H).status_code == 204


# ------------------------------------------------------------------ lab
def test_lab_page_is_public_but_api_needs_key():
    c = client()
    assert c.get("/lab").status_code == 200 and "مختبر الروبوت" in c.get("/lab").get_data(as_text=True)
    for path in ("/lab/answers",):
        assert c.get(path).status_code == 403
    for path in ("/lab/say", "/lab/listen", "/lab/match"):
        assert c.post(path, data=b"{}").status_code == 403


def test_lab_answers():
    j = client().get("/lab/answers", headers=H).get_json()
    assert len(j["items"]) == 2 and j["quality"] == "عالية" and j["prons"] == 1
    assert j["items"][0]["en"].startswith("Morning")


def test_lab_say_returns_wav_and_spoken_text():
    import base64
    r = client().post("/lab/say", json={"text": "تأسست سنة 2004 (ع)", "lang": "auto", "voice": "bassel"}, headers=H)
    j = r.get_json()
    assert r.status_code == 200 and "ألفين وأربعة" in j["said"] and j["voice"] == "ar-IQ-BasselNeural"
    wav = base64.b64decode(j["wav"])
    assert wav[:4] == b"RIFF" and j["seconds"] > 0


def test_lab_say_empty_and_english():
    assert client().post("/lab/say", json={"text": " "}, headers=H).status_code == 400
    j = client().post("/lab/say", json={"text": "Imam Al-Kadhim (AS) College", "lang": "auto"}, headers=H).get_json()
    assert "peace be upon him" in j["said"] and j["voice"] == "en-US-JennyNeural"


def test_lab_listen_and_match(monkeypatch):
    monkeypatch.setattr(server.requests, "post", lambda *a, **k: Resp("روبوت شكد القسط ||| 1 ||| AR"))
    j = client().post("/lab/listen", data=pcm_sine(2, 8000, 1000), headers={**H, "X-Rate": "8000"}).get_json()
    assert j["heard"] == "روبوت شكد القسط" and j["item_id"] == 1 and j["wake"] is True and j["lang"] == "AR"
    assert j["audio"]["gain"] > 1 and j["model"] and j["local_top3"][0][0] == 1
    monkeypatch.setattr(server.requests, "post", lambda *a, **k: Resp("2"))
    j = client().post("/lab/match", json={"text": "متى تأسست الكلية"}, headers=H).get_json()
    assert j["item_id"] == 2 and "2004" in j["answer"]


def test_lab_listen_nothing_said(monkeypatch):
    monkeypatch.setattr(server.requests, "post", lambda *a, **k: Resp("IGNORE"))
    j = client().post("/lab/listen", data=pcm_sine(2, 8000, 100), headers=H).get_json()
    assert j["heard"] is None and "item_id" not in j


def test_gemini_two_models_in_parallel_first_answer_wins(monkeypatch):
    import time as _t
    for m in list(server._cool):
        server._cool.pop(m)

    def post(url, headers=None, json=None, timeout=0):
        if server.models_order()[0] + ":" in url:
            _t.sleep(0.6)
            return Resp("slow-one")
        return Resp("fast-one")
    monkeypatch.setattr(server.requests, "post", post)
    t0 = _t.time()
    assert server._gemini({"contents": []}) == "fast-one"
    assert _t.time() - t0 < 0.5


def test_gemini_total_failure_sets_failed_flag(monkeypatch):
    for m in list(server._cool):
        server._cool.pop(m)

    class R503:
        status_code = 503
        text = "busy"
    monkeypatch.setattr(server.requests, "post", lambda *a, **k: R503())
    assert server._gemini({"contents": []}) is None
    assert server._tl.failed is True


# ------------------------------------------------------------------ Groq path
class GResp:
    def __init__(self, payload, code=200):
        self.status_code, self._p, self.text = code, payload, str(payload)

    def json(self):
        return self._p


def _groq_setup(monkeypatch, stt_payload, llm_text="1", stt_code=200):
    monkeypatch.setattr(server, "GROQ_KEY", "k")
    server._groq_cool.update(stt=0.0, llm=0.0)
    calls = []

    def post(url, **kw):
        calls.append(url)
        if "audio/transcriptions" in url:
            return GResp(stt_payload, stt_code)
        if "chat/completions" in url:
            return GResp({"choices": [{"message": {"content": llm_text}}]})
        raise AssertionError("Gemini must not be called when Groq answered: " + url)
    monkeypatch.setattr(server.requests, "post", post)
    return calls


def test_groq_clear_question_needs_no_llm(monkeypatch):
    calls = _groq_setup(monkeypatch, {"text": "روبوت شكد القسط", "language": "Arabic", "segments": []})
    heard, kind, item = server.listen_and_match(pcm_sine(2, 16000, 3000), 16000)
    assert kind == "item" and item["id"] == 1 and server._tl.model == "groq"
    assert not any("chat/completions" in u for u in calls)


def test_groq_unclear_question_uses_llm_among_candidates(monkeypatch):
    monkeypatch.setattr(server, "GROQ_KEY", "k")
    server._groq_cool.update(stt=0.0, llm=0.0)
    server._groq_llm_cool.clear()
    for m in list(server._cool):
        server._cool.pop(m)

    def post(url, **kw):
        if "audio/transcriptions" in url:
            return GResp({"text": "روبوت اريد اعرف عن الشي ذاك", "language": "Arabic"})
        if "chat/completions" in url:
            return GResp({"choices": [{"message": {"content": "2"}}]})
        raise AssertionError("Gemini must not be called when the LLM picked a row")
    monkeypatch.setattr(server.requests, "post", post)
    heard, kind, item = server.listen_and_match(pcm_sine(2, 16000, 3000), 16000)
    assert kind == "item" and item["id"] == 2 and server._tl.model == "groq"


def test_groq_no_row_found_asks_gemini_who_hears_dialect_better(monkeypatch):
    monkeypatch.setattr(server, "GROQ_KEY", "k")
    server._groq_cool.update(stt=0.0, llm=0.0)
    server._groq_llm_cool.clear()
    for m in list(server._cool):
        server._cool.pop(m)

    def post(url, **kw):
        if "audio/transcriptions" in url:
            return GResp({"text": "يا روبوت وين وقع التجيل", "language": "Arabic"})
        if "chat/completions" in url:
            return GResp({"choices": [{"message": {"content": "NONE"}}]})
        return Resp("روبوت وين مكان التسجيل ||| 1 ||| AR")
    monkeypatch.setattr(server.requests, "post", post)
    heard, kind, item = server.listen_and_match(pcm_sine(2, 16000, 3000), 16000)
    assert kind == "item" and item["id"] == 1


def test_groq_whisper_junk_is_ignored(monkeypatch):
    _groq_setup(monkeypatch, {"text": "اشتركوا في القناة", "language": "Arabic"})
    heard, kind, item = server.listen_and_match(pcm_sine(2, 16000, 3000), 16000)
    assert heard is None and getattr(server._tl, "failed", False) is False


def test_groq_failure_falls_back_to_gemini(monkeypatch):
    monkeypatch.setattr(server, "GROQ_KEY", "k")
    server._groq_cool.update(stt=0.0, llm=0.0)
    for m in list(server._cool):
        server._cool.pop(m)

    def post(url, **kw):
        if "api.groq.com" in url:
            return GResp({}, 503)
        return Resp("روبوت شكد القسط ||| 1 ||| AR")
    monkeypatch.setattr(server.requests, "post", post)
    heard, kind, item = server.listen_and_match(pcm_sine(2, 16000, 3000), 16000)
    assert kind == "item" and server._tl.model != "groq"
    assert server._groq_cool["stt"] > time.time()               # skipped for a while, not retried on every question
    server._groq_cool.update(stt=0.0, llm=0.0)


def test_groq_llm_model_404_skips_to_next_model(monkeypatch):
    monkeypatch.setattr(server, "GROQ_KEY", "k")
    server._groq_cool.update(stt=0.0, llm=0.0)
    server._groq_llm_cool.clear()
    used = []

    def post(url, **kw):
        if "audio/transcriptions" in url:
            return GResp({"text": "روبوت اريد اعرف عن الشي ذاك", "language": "Arabic"})
        if "generativelanguage" in url:
            return Resp("روبوت اريد اعرف عن الشي ذاك ||| NONE ||| AR")
        model = kw["json"]["model"]
        used.append(model)
        if model == server.GROQ_LLMS[0]:
            return GResp({"error": "model_not_found"}, 404)
        return GResp({"choices": [{"message": {"content": "NONE"}}]})
    monkeypatch.setattr(server.requests, "post", post)
    heard, kind, item = server.listen_and_match(pcm_sine(2, 16000, 3000), 16000)
    assert kind == "NONE" and used[:2] == [server.GROQ_LLMS[0], server.GROQ_LLMS[1]]
    server._groq_llm_cool.clear()


def test_groq_unnamed_clear_question_answers_without_gemini(monkeypatch):
    calls = _groq_setup(monkeypatch, {"text": "شكد القسط", "language": "Arabic"})
    heard, kind, item = server.listen_and_match(pcm_sine(2, 16000, 3000), 16000)
    assert kind == "item" and item["id"] == 1


def test_groq_unnamed_weak_goes_to_gemini_rescue(monkeypatch):
    monkeypatch.setattr(server, "GROQ_KEY", "k")
    server._groq_cool.update(stt=0.0, llm=0.0)
    for m in list(server._cool):
        server._cool.pop(m)

    def post(url, **kw):
        if "api.groq.com" in url:
            return GResp({"text": "يرى بطماء الاقسام", "language": "Arabic"})
        return Resp("روبوت ما هي الاقسام ||| 2 ||| AR")
    monkeypatch.setattr(server.requests, "post", post)
    heard, kind, item = server.listen_and_match(pcm_sine(2, 16000, 3000), 16000)
    assert heard.startswith("روبوت") and kind == "item" and item["id"] == 2


def test_groq_rescue_with_gemini_down_is_silent_not_apology(monkeypatch):
    monkeypatch.setattr(server, "GROQ_KEY", "k")
    server._groq_cool.update(stt=0.0, llm=0.0)
    for m in list(server._cool):
        server._cool.pop(m)

    class R503:
        status_code = 503
        text = "busy"

    def post(url, **kw):
        if "api.groq.com" in url:
            return GResp({"text": "كلام جانبي ما له علاقة", "language": "Arabic"})
        return R503()
    monkeypatch.setattr(server.requests, "post", post)
    heard, kind, item = server.listen_and_match(pcm_sine(2, 16000, 3000), 16000)
    assert kind == "NONE" and server._tl.failed is False


def test_groq_dot_result_retried_without_hint_prompt(monkeypatch):
    monkeypatch.setattr(server, "GROQ_KEY", "k")
    server._groq_cool.update(stt=0.0, llm=0.0)
    server._groq_llm_cool.clear()
    calls = []

    def post(url, **kw):
        if "audio/transcriptions" in url:
            calls.append("prompt" in kw["data"])
            if "prompt" in kw["data"]:
                return GResp({"text": ".", "language": "english"})
            return GResp({"text": "روبوت شكد القسط", "language": "Arabic"})
        if "chat/completions" in url:
            return GResp({"choices": [{"message": {"content": "1"}}]})
        raise AssertionError("Gemini not needed")
    monkeypatch.setattr(server.requests, "post", post)
    heard, kind, item = server.listen_and_match(pcm_sine(2, 16000, 3000), 16000)
    assert calls == [True, False] and kind == "item" and item["id"] == 1


def test_gemini_template_echo_is_ignored(monkeypatch):
    monkeypatch.setattr(server, "GROQ_KEY", "")
    for m in list(server._cool):
        server._cool.pop(m)
    monkeypatch.setattr(server.requests, "post", lambda url, **kw: Resp("<ما قيل> ||| 1 ||| AR"))
    heard, kind, item = server.listen_and_match(pcm_sine(2, 16000, 3000), 16000)
    assert heard is None and item is None


def test_second_gemini_key_used_when_first_has_no_quota(monkeypatch):
    server._cool.clear()
    server._kcool.clear()
    monkeypatch.setattr(server, "API_KEYS", ["k1", "k2"])
    seen = []

    def post(url, **kw):
        key = kw["headers"]["x-goog-api-key"]
        seen.append(key)
        if key == "k1":
            return types.SimpleNamespace(status_code=429, text="quota", json=lambda: {})
        return Resp("روبوت مرحبا ||| HELLO ||| AR")
    monkeypatch.setattr(server.requests, "post", post)
    out = server._call_model("gemini-flash-lite-latest", {"generationConfig": {}}, {"generationConfig": {}}, 9)
    assert out and "HELLO" in out and seen == ["k1", "k2"]
    seen.clear()
    server._call_model("gemini-flash-lite-latest", {"generationConfig": {}}, {"generationConfig": {}}, 9)
    assert seen == ["k2"]                      # k1 is skipped while its quota is used up
    server._kcool.clear()


@pytest.mark.parametrize("heard", ["باكورت ما الأقسام المتوفرة", "يا ربا ما هي تكلفة اللغة", "رابوت شكد القسط"])
def test_garbled_wake_name_is_accepted(heard):
    assert server.starts_with_name(heard)


@pytest.mark.parametrize("heard", ["ما الأقسام المتوفرة", "شكد القسط", "كم تكلفة الدراسة"])
def test_normal_questions_do_not_look_like_a_name(heard):
    assert not server.starts_with_name(heard)
