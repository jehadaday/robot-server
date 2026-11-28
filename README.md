# robot-server
University information-desk robot server (Gemini + edge-tts + Google Sheet).
Start command: `gunicorn server:app --bind 0.0.0.0:$PORT --timeout 120 --workers 1 --threads 4`
Environment variables: `GEMINI_API_KEY`, `ROBOT_TOKEN`, `SHEET_CSV_URL` (Google Sheet link; shared "anyone with the link can view")
Sheet layout: see sheet_sample.csv (settings rows, then Q&A rows: Arabic question variants / spoken answer / screen text / mood / English spoken / English screen).

## Sheet settings rows (column A = name, column B = value)
| Row | Meaning |
|---|---|
| اسم الجامعة / اسم النداء / رسالة الترحيب | university, wake name(s), greeting |
| صوت | رنا or باسل (English voice follows: Jenny / Guy) |
| سرعة الصوت | e.g. `بطيء`, `سريع`, or a number like `-10` |
| قوة الصوت | loudness 0.8 - 3 |
| دقة الفهم | `عالية` = stronger Gemini model first (more accurate, slower). Empty = fastest model first |
| نطق | pronunciation fix, column B = written word, column C = how the voice should read it (works for Arabic **and** English answers) |

## What the server does to improve understanding / pronunciation
* Audio: levels are measured and logged (`audio:` line); quiet speech is lifted (never past full scale). The robot may upload 8 kHz (old firmware) or 16 kHz (`X-Rate: 16000`, firmware v28).
* Gemini: temperature 0; one total time budget (16 s) for all models; a slow model is skipped for a short while; the prompt lists every question with the start of its answer.
* Text for the voice (`speech_text.py`): numbers -> Arabic words, % / ranges / times, brackets, markdown and emoji removed, `(ع)` -> عليه السلام, English `(AS)` -> "peace be upon him"; sheet "نطق" rows run first and win. Screen text is never changed.
* `/lab` (open in any browser, enter ROBOT_TOKEN): hear any text or any sheet answer exactly as the robot would say it, record a question from the phone and see what was heard / matched / how long it took (can compare 8 kHz and 16 kHz on the same recording).

## Tests
`python -m pytest tests -q` (offline, no keys needed)
