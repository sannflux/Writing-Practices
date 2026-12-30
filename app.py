"""English Podcast Maker: two natural AI voices at your CEFR level and length."""

import hmac
import io
import json
import logging
import math
import os
import random
import re
import time
import wave
from datetime import datetime, timedelta, timezone
from typing import Literal

import gspread
import httpx2
import lameenc
import streamlit as st
from google import genai
from google.auth import exceptions as auth_errors
from google.genai import errors, types
from pydantic import BaseModel
from streamlit.errors import StreamlitSecretNotFoundError


# Every model ID can be overridden in Streamlit secrets or environment variables.
SCRIPT_MODEL = "gemini-3.5-flash-lite"  # setting: SCRIPT_MODEL
BACKUP_SCRIPT_MODEL = "gemini-3.5-flash"
# 3.5 Flash thinks at "medium" by default, which is slower and can time out.
THINKING_LEVELS = {"gemini-3.5-flash": types.ThinkingLevel.LOW}
BUSY_CODES = (429, 500, 502, 503)
TEXT_TIMEOUT_MS = 120_000  # give up on a silent writing request after 2 minutes
TTS_MODELS = {
    "Most expressive (Flash TTS)": ("TTS_MODEL", "gemini-3.8-flash-tts"),
    "Lighter (Flash-Lite TTS)": ("TTS_LITE_MODEL", "gemini-3.8-flash-lite-tts"),
}

COOLDOWNS = (15, 30, 60)  # seconds to wait when every key is busy
SAMPLE_RATE = 24_000  # Gemini TTS audio: 24 kHz, mono, 16-bit
MINUTES_PER_PART = 5  # each part costs one voice request
LENGTHS = [3, 5, 10, 15, 20, 30]  # minimum minutes of audio
PACE_MARGIN = 1.15  # write extra words, because voices often talk faster than planned
MAX_CONTINUATIONS = 3  # extra writing requests for a text that is still too short
MAX_CHUNK_MINUTES = 8  # one voice request can return only about 10 minutes of audio

# Grammar focus uses the fast writing model; set GRAMMAR_MODEL to choose another.
MAX_GRAMMAR_POINTS = 12
GRAMMAR_ROUNDS = 1  # rounds of corrections before the result is reported as it is
GRAMMAR_TIMEOUT_MS = 60_000  # the check is extra, so it gives up sooner than the writing
GRAMMAR_TIME_LIMIT = 90  # seconds; after this, no more corrections are started
GRAMMAR_RULES = """Judge grammar by form and time meaning together. A condition about a
finished past event needs the past perfect: "If I forgot my bags yesterday, I would have..."
is wrong. A past condition with a past result is a third conditional, not a mixed one.
Mixed: "If I had studied, I would have a job now" or "If I were careful, I would not have
made that mistake yesterday"."""

# New words taught in an episode of each length.
VOCABULARY_SIZE = {3: 3, 5: 5, 10: 7, 15: 9, 20: 10, 30: 12}
HOSTS = ("Maya", "Ben")
RECAP_LEADS = ("Next,", "Then there was", "Another one was", "We also heard")

# Level: (words per minute, writing guide, speaking style).
LEVELS = {
    "A1": (
        100,
        "Very common words only. Very short sentences. Repeat key words often.",
        "speaking slowly and very clearly",
    ),
    "A2": (
        115,
        "High-frequency words, short simple sentences, useful phrases repeated.",
        "speaking slowly and clearly",
    ),
    "B1": (
        130,
        "Everyday vocabulary, some common phrasal verbs, mostly clear sentences.",
        "relaxed and clear, a little slower than usual",
    ),
    "B2": (
        145,
        "Natural vocabulary, idioms and phrasal verbs, varied sentences.",
        "relaxed, natural conversational pace",
    ),
    "C1": (
        160,
        "Rich idiomatic English with nuance, humour and opinions.",
        "lively, natural pace",
    ),
    "C2": (
        170,
        "Unrestricted native English: wit, irony, cultural references.",
        "fast, spontaneous conversation",
    ),
}

# Topic history lives in its own tab, so your other tabs are never touched.
HISTORY_TAB = "Podcast Topics"
HISTORY_HEADER = ["Date", "Title", "Theme", "Talking points", "Words", "Level", "Minutes"]
SHEETS_SCOPE = ["https://www.googleapis.com/auth/spreadsheets"]
LOCAL_TIME = timezone(timedelta(hours=7))  # Asia/Jakarta, for the Date column
TOPIC_AREAS = [
    "food",
    "travel",
    "work",
    "study",
    "technology",
    "nature",
    "health",
    "sport",
    "money",
    "family",
    "friendship",
    "city life",
    "hobbies",
    "science",
    "history",
    "culture",
    "the environment",
    "shopping",
    "books",
    "animals",
    "home",
    "transport",
    "holidays",
]
SMALL_WORDS = {
    "a", "an", "the", "and", "or", "of", "in", "on", "at", "to", "for",
    "with", "our", "your", "my", "how", "why", "what",
}

VOICES = {
    "Sulafat": "warm",
    "Achird": "friendly",
    "Aoede": "breezy",
    "Puck": "upbeat",
    "Kore": "firm",
    "Charon": "informative",
    "Algieba": "smooth",
    "Zubenelgenubi": "casual",
}

SYSTEM_PROMPT = """You write English-learning podcasts for passive listening.
Two friends, Maya and Ben, chat like real people: turns of one to three sentences,
contractions, reactions, follow-up questions and small personal stories. Keep one clear
thread that is easy to follow without reading, and bring key words back naturally.
Teach vocabulary inside the chat: when a harder word comes up, pause for a moment, explain
it in simple English, then carry on. Vary how: one host asks "Wait, what does that mean?",
or the speaker adds "that means ...", or the friend checks with an example. Keep all other
language at the listener's level, so that no difficult word goes unexplained.
Write only the words they say: no stage directions, headings, emojis, links or markdown.
Now and then, where it feels natural, add <laugh>, <sigh> or <short pause>, or a brief
reaction from the listener between pipes inside a turn, such as |mm-hm| or |oh really?|.
Keep it suitable for a general audience."""


CHECKER_PROMPT = f"You are a careful, strict English grammar examiner. {GRAMMAR_RULES}"


class PodcastError(Exception):
    """A problem that can be shown to the user as it is."""


class Turn(BaseModel):
    speaker: Literal["Maya", "Ben"]
    text: str


class ScriptPart(BaseModel):
    turns: list[Turn]


class Word(BaseModel):
    word: str
    meaning: str
    example: str


class Outline(BaseModel):
    title: str
    theme: str
    points: list[str]
    vocabulary: list[Word]


class GrammarChecklist(BaseModel):
    points: list[str]


class GrammarUse(BaseModel):
    line: int
    point: int
    quote: str
    correct: bool


class GrammarReview(BaseModel):
    uses: list[GrammarUse]


class LineEdit(BaseModel):
    line: int
    text: str


class LineEdits(BaseModel):
    edits: list[LineEdit]


# ---------- Settings and API keys ----------


def read_setting(name: str):
    try:
        value = st.secrets.get(name)
    except (FileNotFoundError, StreamlitSecretNotFoundError):
        value = None
    return value or os.getenv(name)


def get_setting(name: str, default: str) -> str:
    return str(read_setting(name) or default).strip()


def get_api_keys() -> list[str]:
    """Accept one key, a list of keys, or comma-separated text."""
    for name in ("GEMINI_API_KEY", "GOOGLE_API_KEY"):
        value = read_setting(name) or []
        if isinstance(value, str):
            value = value.strip().strip("[]").split(",")
        keys = [str(key).strip().strip("\"'") for key in value]
        keys = list(dict.fromkeys(key for key in keys if key))
        if keys:
            return keys
    return []


class KeyPool:
    """Take turns between several API keys and skip the ones that fail."""

    def __init__(self, api_keys: list[str]):
        self.clients = [
            genai.Client(
                api_key=key,
                http_options=types.HttpOptions(
                    api_version="v1beta",
                    timeout=300_000,  # milliseconds; audio takes a while
                    # No retry_options: the library would repeat slow requests silently.
                    # Retries happen in generate_content below, where you can see them.
                ),
            )
            for key in api_keys
        ]
        self.rejected = set()
        self.turn = 0

    def __enter__(self):
        return self

    def __exit__(self, *exc_info):
        for client in self.clients:
            client.close()

    def generate_content(self, cooldowns=COOLDOWNS, **request):
        count = len(self.clients)
        for wait in (*cooldowns, None):
            busy_error = key_error = None
            for step in range(count):
                index = (self.turn + step) % count
                if index in self.rejected:
                    continue
                try:
                    response = self.clients[index].models.generate_content(**request)
                except errors.APIError as exc:
                    if exc.code in (401, 403) or (
                        exc.code == 400 and "api key" in str(exc).lower()
                    ):
                        self.rejected.add(index)
                        key_error = exc
                    elif exc.code in BUSY_CODES:
                        busy_error = exc
                    else:
                        raise
                    logging.warning("API key #%d failed with error %s", index + 1, exc.code)
                else:
                    self.turn = (index + 1) % count
                    return response
            if busy_error is None:
                raise key_error or PodcastError("No working API key is left.")
            if wait is None:
                raise busy_error
            st.toast(f"Gemini is busy. Retrying in {wait} s…")
            time.sleep(wait)


def check_finished(response) -> None:
    candidate = response.candidates[0] if response.candidates else None
    reason = candidate.finish_reason if candidate else None
    if (
        not candidate
        or not candidate.content
        or reason not in (None, types.FinishReason.STOP)
    ):
        detail = reason.name if reason else "blocked"
        raise PodcastError(f"Gemini did not finish ({detail}). Try again or change the topic.")


# ---------- Topic history (Google Sheets) ----------


def history_enabled() -> bool:
    return bool(read_setting("SPREADSHEET_ID") or read_setting("gcp_service_account"))


def open_history():
    """Open the history tab, creating it the first time."""
    account = read_setting("gcp_service_account")
    if isinstance(account, str):  # environment variable holding the JSON key file
        account = json.loads(account)
    account = dict(account or {})
    sheet_id = read_setting("SPREADSHEET_ID") or account.get("SPREADSHEET_ID")
    if not sheet_id or not account.get("private_key"):
        raise PodcastError("Add both SPREADSHEET_ID and [gcp_service_account] to your secrets.")
    book = gspread.service_account_from_dict(account, scopes=SHEETS_SCOPE).open_by_key(sheet_id)
    try:
        return book.worksheet(HISTORY_TAB)
    except gspread.WorksheetNotFound:
        tab = book.add_worksheet(HISTORY_TAB, rows=200, cols=len(HISTORY_HEADER))
        tab.append_row(HISTORY_HEADER, value_input_option="RAW")
        return tab


def history_problem(exc: Exception) -> str:
    """Explain a Sheets failure without ever showing the private key."""
    account = read_setting("gcp_service_account")
    email = account.get("client_email") if hasattr(account, "get") else None
    if isinstance(exc, PodcastError):
        return str(exc)
    denied = isinstance(exc, PermissionError) or (
        isinstance(exc, gspread.exceptions.APIError) and exc.response.status_code == 403
    )
    if denied:  # not shared, shared as Viewer only, or the Sheets API is off
        return (
            f"Share the sheet with {email or 'your service account'} as Editor, and turn on "
            f"the Google Sheets API for that project. Google said: {exc.__cause__ or exc}"
        )
    if isinstance(exc, gspread.SpreadsheetNotFound):
        return "No sheet was found with that SPREADSHEET_ID."
    if isinstance(exc, auth_errors.RefreshError):
        return "Google rejected the service account key. Check that it has not been deleted."
    if isinstance(exc, ValueError):
        return "The [gcp_service_account] block is incomplete or its private_key is damaged."
    if isinstance(exc, gspread.exceptions.APIError):
        return f"Google Sheets said: {exc}"
    return f"Could not reach Google Sheets ({type(exc).__name__}). Please try again."


def read_history() -> list[dict]:
    """Return one entry for every episode already made."""
    if not history_enabled():
        return []
    try:
        tab = open_history()
        rows = tab.get_all_values()
        if not any(any(row) for row in rows):
            tab.append_row(HISTORY_HEADER, value_input_option="RAW")
    except Exception as exc:
        logging.warning("Topic history could not be read: %s", type(exc).__name__)
        raise PodcastError(
            f"Nothing was created, because your topic history could not be read. "
            f"{history_problem(exc)}"
        ) from None
    return [
        dict(zip(HISTORY_HEADER, row))
        for row in rows
        if any(row) and row[:2] != HISTORY_HEADER[:2]
    ]


def save_topic(episode: dict) -> None:
    """Add one row for this episode."""
    if episode.get("saved") or not history_enabled():
        return
    row = [
        datetime.now(LOCAL_TIME).strftime("%Y-%m-%d %H:%M"),
        episode["title"],
        episode["theme"],
        "; ".join(episode["points"]),
        ", ".join(item.word for item in episode["vocabulary"]),
        episode["level"],
        episode["minutes"],
    ]
    try:
        open_history().append_row(row, value_input_option="RAW")
    except Exception as exc:
        logging.warning("Topic could not be saved: %s", type(exc).__name__)
        episode["save_error"] = history_problem(exc)
    else:
        episode["saved"] = True
        episode.pop("save_error", None)


def key_words(text: str) -> set[str]:
    words = re.findall(r"[a-z0-9]+", text.lower())
    return {
        word[:-1] if len(word) > 3 and word.endswith("s") else word
        for word in words
        if word not in SMALL_WORDS
    }


def same_theme(first: str, second: str) -> bool:
    """True when two short themes share most of their words."""
    a, b = key_words(first), key_words(second)
    return bool(a and b) and len(a & b) / min(len(a), len(b)) > 0.6


def is_repeat(outline, history: list[dict]) -> bool:
    title = key_words(outline.title)
    return any(
        same_theme(outline.theme, entry.get("Theme", ""))
        or (title and title == key_words(entry.get("Title", "")))
        for entry in history
    )


# ---------- Script ----------


def numbered(items: list[str]) -> str:
    return "\n".join(f"{number}. {item}" for number, item in enumerate(items, start=1))


def grammar_focus_instruction(points: list[str], need: int) -> str:
    """Return grammar instructions only when the user entered a focus."""
    if not points:
        return ""

    return (
        "\n\nREQUIRED GRAMMAR (every item is mandatory):\n"
        f"{numbered(points)}\n\n"
        f"Across the whole episode, use each item correctly in at least {need} different "
        "sentences. Use them even if they are harder than the listener's level, and keep "
        "the words around them simple. Keep the chat natural, with no separate grammar "
        "lesson. The first time a mixed conditional appears, a host may briefly say what "
        "it means.\n"
        f"{GRAMMAR_RULES}\n"
    )


def ask_script(pool: KeyPool, prompt: str, schema, system=SYSTEM_PROMPT, preferred=None, quick=False):
    """Try the writing model, then the backup; wait and retry only if both were busy."""
    main = preferred or get_setting("SCRIPT_MODEL", SCRIPT_MODEL)
    backup = BACKUP_SCRIPT_MODEL if main != BACKUP_SCRIPT_MODEL else SCRIPT_MODEL
    attempts = [(main, ()), (backup, ())]
    if not quick:
        attempts.append((main, COOLDOWNS))
    switch = (404, *BUSY_CODES) if quick else (None, 404, 504, *BUSY_CODES)
    first_code = None
    for number, (model, cooldowns) in enumerate(attempts, start=1):
        level = THINKING_LEVELS.get(model)
        try:
            response = pool.generate_content(
                cooldowns=cooldowns,
                model=model,
                contents=prompt,
                config=types.GenerateContentConfig(
                    system_instruction=system,
                    response_mime_type="application/json",
                    response_schema=schema,
                    max_output_tokens=16_384,
                    thinking_config=types.ThinkingConfig(thinking_level=level) if level else None,
                    http_options=types.HttpOptions(
                        timeout=GRAMMAR_TIMEOUT_MS if quick else TEXT_TIMEOUT_MS
                    ),
                ),
            )
            break
        except (errors.APIError, httpx2.TransportError) as exc:
            code = getattr(exc, "code", None)
            logging.warning("%s failed (%s)", model, code or type(exc).__name__)
            if number == 1 and code in switch:
                first_code = code
                st.toast("The writing model is not answering. Trying the backup…")
            elif number != 2 or quick or first_code not in BUSY_CODES:
                raise
    check_finished(response)
    try:
        return schema.model_validate_json(response.text or "")
    except ValueError as exc:
        raise PodcastError("Gemini returned an unreadable script. Please try again.") from exc


def spoken_text(text: str) -> str:
    """Remove sound tags such as <laugh> and |mm-hm|."""
    return " ".join(re.sub(r"<[^>]*>|\|[^|]*\|", " ", text).split())


def count_words(turns: list[Turn]) -> int:
    return sum(len(spoken_text(turn.text).split()) for turn in turns)


def missing_words(words: list[Word], turns: list[Turn]) -> list[str]:
    """Loose check, so that 'commuting' still counts for 'commute'."""
    text = " ".join(turn.text for turn in turns).lower()
    missing = []
    for item in words:
        stems = [token[: max(3, len(token) - 2)] for token in item.word.lower().split()]
        if not all(re.search(rf"\b{re.escape(stem)}", text) for stem in stems):
            missing.append(item.word)
    return missing


def sentence(text: str) -> str:
    """Start with a capital letter and end with punctuation."""
    text = text.strip()
    if not text:
        return ""
    text = text[0].upper() + text[1:]
    return text if text.rstrip("\"'”’").endswith((".", "!", "?")) else f"{text}."


def build_recap(vocabulary: list[Word]) -> list[Turn]:
    """Write the ending here: the words are already known, so no request is needed."""
    turns = [
        Turn(speaker="Maya", text="Before we go, let's look at today's words. <short pause>")
    ]
    for number, item in enumerate(vocabulary):
        if number == 0:
            lead = "First, we had"
        elif number == len(vocabulary) - 1:
            lead = "And finally,"
        else:
            lead = RECAP_LEADS[(number - 1) % len(RECAP_LEADS)]
        text = f"{lead} {item.word}. <short pause> {sentence(item.meaning)}"
        if item.example.strip():
            text += f" For example: {sentence(item.example)}"
        turns.append(
            Turn(speaker=HOSTS[(number + 1) % 2], text=f"{text} <short pause>")
        )
    return turns + [
        Turn(speaker="Maya", text="And that's all for today. Thanks for listening!"),
        Turn(speaker="Ben", text="See you next time. Bye!"),
    ]


def extend(pool, brief: str, history: list[Turn], words: int, missing=()) -> list[Turn]:
    """Ask for the next lines of a conversation that is still too short."""
    so_far = "\n".join(f"{turn.speaker}: {turn.text}" for turn in history[-30:])
    prompt = (
        f"{brief}\n\nTHE CONVERSATION SO FAR ENDS LIKE THIS:\n{so_far}\n\n"
        f"It is too short. Write only the NEXT lines: about {words} more spoken words with "
        "new details, examples or small stories on the same topic. If it sounds finished, "
        "carry on with something like \"Oh, and one more thing\". Do not repeat earlier "
        "lines, greet, recap the words or say goodbye."
    )
    if missing:
        prompt += f" Use and explain these words: {', '.join(missing)}."
    return [
        turn
        for turn in ask_script(pool, prompt, ScriptPart).turns
        if turn.text.strip()
    ]


def ask_grammar(pool, prompt: str, schema, system=CHECKER_PROMPT):
    model = get_setting("GRAMMAR_MODEL", get_setting("SCRIPT_MODEL", SCRIPT_MODEL))
    return ask_script(pool, prompt, schema, system=system, preferred=model, quick=True)


def plan_grammar(pool, grammar_focus: str) -> list[str]:
    """Turn the free-text focus into separate items that can each be checked."""
    if not grammar_focus.strip():
        return []
    prompt = (
        f"A learner asked to practise this grammar:\n{grammar_focus.strip()}\n\n"
        "Make a checklist: one item per structure, each with a short form pattern. Split "
        'groups into their parts, so "all conditionals" means zero, first, second, third and '
        "mixed. List mixed conditionals as two items: past condition with present result, "
        "and present condition with past result. Add nothing the learner did not ask for."
    )
    try:
        points = ask_grammar(pool, prompt, GrammarChecklist).points
    except (PodcastError, errors.APIError, httpx2.TransportError) as exc:
        logging.warning("Grammar checklist failed: %s", type(exc).__name__)
        points = []
    # Without an answer, use what was typed, split at commas and new lines.
    points = [point.strip() for point in points if point.strip()] or [
        point.strip() for point in re.split(r"[,;\n]+", grammar_focus) if point.strip()
    ]
    return list(dict.fromkeys(points))[:MAX_GRAMMAR_POINTS]


def plain(text: str) -> str:
    """Make a sentence comparable: no sound tags, case or end punctuation."""
    return spoken_text(text).lower().replace("\u2019", "'").strip(" .!?\"'")


def review_grammar(pool, points: list[str], turns: list[Turn]) -> list[GrammarUse]:
    """Find where each item is used. Quotes that are not in the script are thrown away."""
    script = numbered([f"{turn.speaker}: {spoken_text(turn.text)}" for turn in turns])
    prompt = (
        f"GRAMMAR ITEMS:\n{numbered(points)}\n\nSCRIPT:\n{script}\n\n"
        "Report every sentence that uses, or tries to use, one of the items: its line "
        "number, the item number, the whole sentence copied exactly, and whether it is "
        "correct. A sentence with any grammar mistake is not correct."
    )
    return [
        use
        for use in ask_grammar(pool, prompt, GrammarReview).uses
        if 1 <= use.line <= len(turns)
        and 1 <= use.point <= len(points)
        and len(use.quote.split()) >= 3
        and plain(use.quote) in plain(turns[use.line - 1].text)
    ]


def revise_grammar(pool, points, turns, wrong, short, vocabulary, brief) -> None:
    """Rewrite only the lines needed. Changes the turns in place."""
    script = numbered([f"{turn.speaker}: {turn.text}" for turn in turns])
    tasks = [
        f'Correct line {use.line}: "{use.quote}" (item {use.point})' for use in wrong
    ] + [
        f"Add {missing} more correct sentence(s) for item {point}: {points[point - 1]}"
        for point, missing in short
    ]
    prompt = (
        f"{brief}\n\nSCRIPT:\n{script}\n\nDO THESE:\n" + "\n".join(tasks) + "\n\n"
        "Return only the lines you change, each with its number and the complete new text "
        "without the speaker name. Keep the meaning, the explained words and the sound tags. "
        "You may add a sentence to a line. Spread new examples over different lines."
    )
    for edit in ask_grammar(pool, prompt, LineEdits, system=SYSTEM_PROMPT).edits:
        text = re.sub(r"^\s*(?:\d+\.\s*)?(?:Maya|Ben):\s*", "", edit.text).strip()
        if not 1 <= edit.line <= len(turns) or not spoken_text(text):
            continue
        turn = turns[edit.line - 1]
        new = Turn(speaker=turn.speaker, text=text)
        # Never lose a vocabulary word that this line was teaching.
        lost = set(missing_words(vocabulary, [new])) - set(missing_words(vocabulary, [turn]))
        if not lost:
            turn.text = text


def enforce_grammar(
    pool, points, turns, need, vocabulary, brief, note=lambda text: None
) -> dict:
    """Check, revise, and check again. A failure here never throws the script away."""
    report = {"points": points, "need": need, "found": None, "wrong": []}
    deadline = time.monotonic() + GRAMMAR_TIME_LIMIT
    try:
        for number in range(GRAMMAR_ROUNDS + 1):
            note("Checking the grammar…")
            uses = review_grammar(pool, points, turns)
            wrong = [use for use in uses if not use.correct]
            bad = {plain(use.quote) for use in wrong}
            found = [{} for _ in points]  # one dictionary each, to count a sentence once
            for use in uses:
                if plain(use.quote) not in bad:
                    found[use.point - 1][plain(use.quote)] = use.quote.strip()
            report["found"] = [list(quotes.values()) for quotes in found]
            report["wrong"] = [use.quote.strip() for use in wrong]
            short = [
                (point, need - len(quotes))
                for point, quotes in enumerate(found, start=1)
                if len(quotes) < need
            ]
            late = time.monotonic() > deadline
            if number == GRAMMAR_ROUNDS or late or not (wrong or short):
                break
            note("Fixing the grammar…")
            revise_grammar(pool, points, turns, wrong, short, vocabulary, brief)
    except (PodcastError, errors.APIError, httpx2.TransportError) as exc:
        logging.warning("Grammar check failed: %s", type(exc).__name__)
        report["error"] = str(exc)
    return report


def plan_episode(
    pool,
    brief: str,
    level: str,
    minutes: int,
    topic: str,
    history: list[dict],
):
    """Plan an episode that has not been made before, and pick words not yet taught."""
    count = math.ceil(minutes / MINUTES_PER_PART)
    size = VOCABULARY_SIZE[minutes]
    taught = [
        word.strip().lower()
        for entry in history
        for word in entry.get("Words", "").split(",")
        if word.strip()
    ]
    request = (
        f"{brief}\n\nPlan a {minutes}-minute episode: a title, a theme in 2 to 4 plain words, "
        f"and exactly {count} talking point(s) that flow into one another. Also pick exactly "
        f"{size + 4 if taught else size} useful words or phrases for this topic that a {level} "
        "listener probably does not know yet. Give each a meaning in English simpler than the "
        "word itself, and a short example."
    )
    if history:
        past = "\n".join(
            f"- {entry.get('Theme', '')}: {entry.get('Title', '')} "
            f"({entry.get('Talking points', '')})"
            for entry in history[-60:]
        )
        request += f"\n\nEPISODES ALREADY MADE:\n{past}\n" + (
            "The listener chose this topic, so take a clearly new angle with new talking points."
            if topic
            else "Choose a theme clearly different from every one of these."
        )
    if taught:
        request += f"\nWords already taught, so do not pick them: {', '.join(taught[-150:])}."

    areas = [
        area
        for area in TOPIC_AREAS
        if not any(same_theme(area, entry.get("Theme", "")) for entry in history)
    ]
    rejected: list[str] = []
    for _ in range(3):
        prompt = request
        if not topic:
            prompt += f"\nFor example, something about {random.choice(areas or TOPIC_AREAS)}."
        if rejected:
            prompt += f"\nAlready used, choose something else: {', '.join(rejected)}."
        outline = ask_script(pool, prompt, Outline)
        if topic or not is_repeat(outline, history):
            break
        rejected.append(outline.theme)
    else:
        raise PodcastError(
            "Gemini kept suggesting topics you already have. Type a topic yourself, or try again."
        )

    unique = {
        item.word.strip().lower(): item
        for item in outline.vocabulary
        if item.word.strip()
    }
    fresh = [item for word, item in unique.items() if word not in taught]
    vocabulary = (fresh or list(unique.values()))[:size]
    if not vocabulary:
        raise PodcastError("Gemini returned no vocabulary. Please try again.")
    return outline, vocabulary


def write_script(
    pool,
    level: str,
    minutes: int,
    topic: str,
    speed: float,
    history,
    progress,
    grammar_focus: str = "",
):
    """Plan and write all podcast parts, optionally emphasizing selected grammar."""
    guide = LEVELS[level][1]
    count = math.ceil(minutes / MINUTES_PER_PART)

    progress(0.02, text="Planning the episode… this can take a minute or two.")
    # An empty grammar field adds no grammar-specific instructions or requests.
    started = time.monotonic()
    points = plan_grammar(pool, grammar_focus)
    grammar_seconds = time.monotonic() - started
    need = 2 if minutes < 10 else 3  # correct sentences wanted for each item
    brief = (
        f"Listener level: CEFR {level}. {guide}\n"
        + grammar_focus_instruction(points, need)
    )
    outline, vocabulary = plan_episode(
        pool,
        brief + f"Topic: {topic or 'choose an interesting everyday topic'}",
        level,
        minutes,
        topic,
        history,
    )
    brief += f"Topic: {topic or outline.theme}"

    recap = build_recap(vocabulary)
    per_part = math.ceil(minutes * speed * PACE_MARGIN / count)
    parts: list[list[Turn]] = []

    for number in range(1, count + 1):
        progress((number - 1) / count, text=f"Writing part {number} of {count}…")

        # The last part is shorter to leave room for the recap.
        words = per_part
        if number == count:
            words = max(round(0.4 * per_part), per_part - count_words(recap))

        point = outline.points[number - 1] if number <= len(outline.points) else "the same topic"
        new_words = vocabulary[number - 1 :: count]
        teach = "\n".join(f"- {item.word}: {item.meaning}" for item in new_words)
        earlier = [turn for part in parts for turn in part]
        so_far = "\n".join(f"{turn.speaker}: {turn.text}" for turn in earlier)
        opening = (
            "Open with a short welcome, name the topic and say listeners will learn some words."
            if number == 1
            else "Continue the conversation; do not greet or introduce yourselves again."
        )
        closing = (
            "Bring the chat to a natural close, but no word recap or goodbye yet."
            if number == count
            else "Do not wrap up or say goodbye yet."
        )
        prompt = (
            f"{brief}\nEpisode: {outline.title}\n"
            f"Talking points: {'; '.join(outline.points)}\n\n"
            f"CONVERSATION SO FAR:\n{so_far or '(nothing yet)'}\n\n"
            f"Write part {number} of {count}, about: {point}\n"
            f"NEW WORDS for this part (use each one and explain it when it first appears):\n"
            f"{teach or '(none)'}\n"
            f"Length: about {words} spoken words. {opening} {closing}"
        )
        if points:
            prompt += (
                "\nGRAMMAR for this part: use every required item correctly in at least "
                f"{math.ceil(need / count)} sentence(s)."
            )
        turns = [
            turn
            for turn in ask_script(pool, prompt, ScriptPart).turns
            if turn.text.strip()
        ]
        if not turns:
            raise PodcastError("Gemini returned an empty script. Please try again.")

        # Writers often stop early, so keep adding lines until the part is long enough.
        for _ in range(MAX_CONTINUATIONS):
            short = words - count_words(turns)
            missing = missing_words(new_words, turns)
            if short <= 0.05 * words and not missing:
                break
            progress(
                (number - 1) / count,
                text=f"Part {number} of {count} is short. Adding lines…",
            )
            turns += extend(pool, brief, earlier + turns, max(short, 60), missing)

        parts.append(turns)

    report = None
    if points:  # before the recap is added, and before any audio is recorded
        chat = [turn for part in parts for turn in part]
        before_check = time.monotonic()
        report = enforce_grammar(
            pool, points, chat, need, vocabulary, brief,
            note=lambda text: progress(0.97, text=text),
        )
        grammar_seconds += time.monotonic() - before_check

    title = outline.title.strip() or "English Podcast"
    parts[-1] = parts[-1] + recap
    return {
        "title": title,
        "level": level,
        "minutes": minutes,
        "brief": brief,
        "parts": parts,
        "audio": [],
        "vocabulary": vocabulary,
        "recap_turns": len(recap),
        "theme": outline.theme.strip(),
        "points": outline.points,
        "grammar_focus": grammar_focus.strip(),
        "grammar": report,
        "timings": {
            "script": time.monotonic() - started - grammar_seconds,
            "grammar": grammar_seconds,
        },
    }


# ---------- Audio ----------


def to_pcm(data: bytes) -> bytes:
    """Return the raw samples, whether the API sends a WAV file or bare PCM."""
    if not data.startswith(b"RIFF"):
        return data
    with wave.open(io.BytesIO(data)) as audio:
        if (
            audio.getframerate(),
            audio.getnchannels(),
            audio.getsampwidth(),
        ) != (SAMPLE_RATE, 1, 2):
            raise PodcastError("The voice model returned an unexpected audio format.")
        return audio.readframes(audio.getnframes())


def record_part(pool, model: str, turns: list[Turn], level: str, voices) -> bytes:
    style = LEVELS[level][2]
    spoken = [
        types.Part(
            text=turn.text,
            speech_metadata=types.SpeechMetadata(speaker=turn.speaker, style=style),
        )
        for turn in turns
    ]
    speakers = [
        types.SpeakerVoiceConfig(
            speaker=host,
            voice_config=types.VoiceConfig(
                prebuilt_voice_config=types.PrebuiltVoiceConfig(voice_name=voice)
            ),
        )
        for host, voice in zip(HOSTS, voices)
    ]
    response = pool.generate_content(
        model=model,
        contents=[types.Content(role="user", parts=spoken)],
        config=types.GenerateContentConfig(
            response_modalities=["AUDIO"],
            speech_config=types.SpeechConfig(
                multi_speaker_voice_config=types.MultiSpeakerVoiceConfig(
                    speaker_voice_configs=speakers
                )
            ),
        ),
    )
    check_finished(response)
    audio = b"".join(
        to_pcm(part.inline_data.data)
        for part in response.candidates[0].content.parts or []
        if part.inline_data and part.inline_data.data
    )
    if not audio:
        raise PodcastError("The voice model returned no audio. Please try again.")
    return audio


def to_mp3(chunks: list[bytes]) -> bytes:
    encoder = lameenc.Encoder()
    encoder.set_bit_rate(64)
    encoder.set_in_sample_rate(SAMPLE_RATE)
    encoder.set_channels(1)
    encoder.set_quality(2)
    pause = bytes(SAMPLE_RATE)  # half a second of silence between parts
    return bytes(encoder.encode(pause.join(chunks)) + encoder.flush())


def seconds_of(audio: list[bytes]) -> float:
    return sum(len(chunk) for chunk in audio) / (SAMPLE_RATE * 2)


def speaking_speed(parts: list[list[Turn]], audio: list[bytes]) -> float:
    """Words per minute that the voices really spoke, kept within sensible limits."""
    words = count_words([turn for part in parts for turn in part])
    return min(max(words / max(seconds_of(audio) / 60, 0.1), 80), 220)


def transcript(parts: list[list[Turn]]) -> str:
    lines = []
    for part in parts:
        for turn in part:
            lines.append(f"{turn.speaker}: {spoken_text(turn.text)}")
    return "\n\n".join(lines)


# ---------- App ----------


def lengthen(pool, episode: dict, index: int, seconds: float, speed: float) -> list[Turn]:
    """Return part `index` with enough chat in it to last `seconds`."""
    parts = episode["parts"]
    part = parts[index]
    # The last part ends with the recap, so new lines go in front of it.
    cut = len(part) - (episode["recap_turns"] if index == len(parts) - 1 else 0)
    chat, recap = part[:cut], part[cut:]
    earlier = [turn for other in parts[:index] for turn in other]
    needed = min(seconds / 60 * speed * 1.08, MAX_CHUNK_MINUTES * speed)
    before = len(chat)
    for _ in range(MAX_CONTINUATIONS):
        short = round(needed - count_words(chat + recap))
        if short <= 0:
            break
        # episode["brief"] retains the grammar-focus instruction for every continuation.
        chat = chat + extend(pool, episode["brief"], earlier + chat, max(short, 60))
    report = episode.get("grammar")
    # Only correct mistakes here; skip it if the grammar service already failed.
    if report and not report.get("error") and chat[before:]:
        extra = enforce_grammar(
            pool,
            report["points"],
            chat[before:],
            0,
            episode["vocabulary"],
            episode["brief"],
        )
        report["wrong"] = report["wrong"] + extra["wrong"]
        if extra.get("error"):
            report["error"] = extra["error"]
    return chat + recap


def record_missing(api_keys: list[str], model: str) -> None:
    """Record the parts that have no audio yet, then check the minimum length."""
    episode = st.session_state.episode
    parts, audio = episode["parts"], episode["audio"]
    level, voices = episode["level"], episode["voices"]
    minimum = episode["minutes"] * 60
    bar = st.progress(len(audio) / len(parts), text="Recording…")
    started = time.monotonic()
    try:
        with KeyPool(api_keys) as pool:
            for index in range(len(audio), len(parts)):
                if index:
                    # The earlier parts show how fast these voices really talk.
                    speed = speaking_speed(parts[:index], audio)
                    share = (minimum - seconds_of(audio)) / (len(parts) - index)
                    parts[index] = lengthen(pool, episode, index, share, speed)
                bar.progress(
                    index / len(parts),
                    text=f"Recording part {index + 1} of {len(parts)}… this can take a few minutes.",
                )
                audio.append(record_part(pool, model, parts[index], level, voices))
                save_topic(episode)  # once there is something to listen to

            for _ in range(2):  # still short: add chat and record the last part again
                short = minimum - seconds_of(audio)
                if short <= 0:
                    break
                bar.progress(0.95, text="The audio is short. Making it longer…")
                speed = speaking_speed(parts, audio)
                seconds = seconds_of(audio[-1:]) + short
                longer = lengthen(pool, episode, len(parts) - 1, seconds, speed)
                if count_words(longer) <= count_words(parts[-1]):
                    break  # this part cannot grow any further
                new_audio = record_part(pool, model, longer, level, voices)
                parts[-1], audio[-1] = longer, new_audio  # replace only after success
    finally:
        bar.empty()
        timings = episode.setdefault("timings", {})
        timings["audio"] = timings.get("audio", 0) + time.monotonic() - started
    st.session_state.setdefault("speeds", {})[level] = speaking_speed(parts, audio)


def create_episode(
    api_keys,
    tts_model,
    level,
    minutes,
    topic,
    voices,
    grammar_focus: str = "",
) -> None:
    # Use the speed measured in an earlier episode, if there is one.
    speed = st.session_state.get("speeds", {}).get(level, LEVELS[level][0])
    bar = st.progress(0.0, text="Starting…")
    try:
        history = read_history()  # first, so a Sheets problem costs no Gemini requests
        with KeyPool(api_keys) as pool:
            episode = write_script(
                pool,
                level,
                minutes,
                topic.strip(),
                speed,
                history,
                bar.progress,
                grammar_focus=grammar_focus,
            )
    finally:
        bar.empty()
    st.session_state.episode = {**episode, "voices": voices}
    record_missing(api_keys, tts_model)


def run_safely(action) -> None:
    try:
        action()
    except PodcastError as exc:
        st.error(str(exc))
    except errors.APIError as exc:
        hints = {
            400: "Check your API keys and that the model supports this request.",
            404: "A model ID was not found. Update it in your secrets.",
            429: "You reached a Gemini limit. Wait, switch the voice model, or continue later.",
            503: "Gemini is overloaded. Try again in a few minutes.",
            504: "Gemini ran out of time on its side. Try again in a few minutes.",
        }
        st.error(
            f"Gemini API error {exc.code}: {exc.message}\n\n"
            f"{hints.get(exc.code, 'Please try again.')}"
        )
    except httpx2.TransportError:
        st.error("Gemini did not answer in time, or the connection dropped. Please try again.")
    except Exception as exc:
        logging.exception("Podcast creation failed")
        st.error(f"Something went wrong ({type(exc).__name__}): {exc}")


def ask_to_resume() -> None:
    st.session_state.resume = True


def show_grammar(report: dict) -> None:
    st.subheader("Grammar check")
    if report.get("error"):
        st.warning(f"The grammar check could not finish: {report['error']}")
    for point, quotes in zip(report["points"], report["found"] or []):
        mark = "✅" if len(quotes) >= report["need"] else "⚠️"
        with st.expander(f"{mark} {point} ({len(quotes)} found, target {report['need']})"):
            for quote in quotes:
                st.text(quote)
    if report["wrong"]:
        st.warning("These sentences may still be wrong:")
        for quote in report["wrong"]:
            st.text(quote)


def show_episode() -> None:
    episode = st.session_state.get("episode")
    if not episode:
        return

    parts, audio = episode["parts"], episode["audio"]
    name = re.sub(r"[^A-Za-z0-9]+", "_", episode["title"]).strip("_")[:60] or "podcast"
    name = f"{name}_{episode['level']}"

    st.header(episode["title"])
    if episode.get("grammar_focus"):
        st.caption(f"Grammar focus: {episode['grammar_focus']}")
    if episode.get("timings"):
        st.caption(
            "Time taken: "
            + "  •  ".join(
                f"{step} {int(seconds) // 60}:{int(seconds) % 60:02}"
                for step, seconds in episode["timings"].items()
            )
        )

    if len(audio) < len(parts):
        st.warning(f"Audio is ready for {len(audio)} of {len(parts)} parts. Your script is saved.")
        st.button("Continue the audio", type="primary", on_click=ask_to_resume)

    if len(audio) == len(parts) and seconds_of(audio) < episode["minutes"] * 60:
        st.warning(f"This audio is still shorter than {episode['minutes']} minutes.")
        st.button("Make it longer", type="primary", on_click=ask_to_resume)

    if audio:
        size = sum(len(chunk) for chunk in audio)
        if episode.get("mp3_size") != size:
            episode["mp3"], episode["mp3_size"] = to_mp3(audio), size
        seconds = int(seconds_of(audio))
        st.caption(
            f"Level {episode['level']}  •  {seconds // 60}:{seconds % 60:02} of audio"
        )
        st.audio(episode["mp3"], format="audio/mpeg")
        st.download_button(
            "⬇️ Download MP3",
            episode["mp3"],
            f"{name}.mp3",
            "audio/mpeg",
            type="primary",
            on_click="ignore",
        )

    if audio and history_enabled():
        if episode.get("saved"):
            st.caption(f"Topic saved to your sheet: {episode['theme']}")
        else:
            st.warning(f"The topic was not saved. {episode.get('save_error', '')}")
            st.button("Save topic to sheet", on_click=save_topic, args=(episode,))

    if episode.get("grammar"):
        show_grammar(episode["grammar"])

    st.subheader("Today's words")
    for item in episode["vocabulary"]:
        st.markdown(f"**{item.word}**: {item.meaning}")
        st.caption(item.example)

    text = transcript(parts)
    word_list = "\n".join(
        f"{item.word}: {item.meaning}\n  Example: {item.example}"
        for item in episode["vocabulary"]
    )
    st.download_button(
        "⬇️ Download transcript and words",
        f"{text}\n\nVOCABULARY\n\n{word_list}\n",
        f"{name}.txt",
        "text/plain",
        on_click="ignore",
    )

    with st.expander("Read the transcript"):
        for line in text.split("\n\n"):
            st.text(line)


def app_password() -> str:
    try:
        return str(st.secrets.get("APP_PASSWORD", ""))
    except Exception:  # no secrets file
        return ""


def require_password() -> None:
    """Stop here, before any data is loaded, until the password is typed."""
    password = app_password()
    if not password or st.session_state.get("unlocked"):
        return
    st.title("🎧 English Podcast Maker")
    with st.form("login"):
        typed = st.text_input("Password", type="password")
        submitted = st.form_submit_button("Open", type="primary")
    if submitted:
        if hmac.compare_digest(typed.encode(), password.encode()):
            st.session_state.unlocked = True
            st.rerun()
        time.sleep(2)  # slows down guessing
        st.error("Wrong password.")
    st.stop()


def main() -> None:
    st.set_page_config(page_title="English Podcast Maker", page_icon="🎧")
    require_password()
    st.title("🎧 English Podcast Maker")
    if not app_password():
        st.warning("No APP_PASSWORD in Secrets: anyone with the link can use this app.")

    api_keys = get_api_keys()
    st.caption(f"API keys loaded: {len(api_keys)}")
    st.caption(
        f"Topic history: Google Sheets, tab “{HISTORY_TAB}”"
        if history_enabled()
        else "Topic history: off (add SPREADSHEET_ID and [gcp_service_account] to your secrets)"
    )

    # Outside the form, so you can switch models before continuing an episode.
    quality = st.radio("Voice model", list(TTS_MODELS))
    setting, default = TTS_MODELS[quality]
    tts_model = get_setting(setting, default)

    with st.form("podcast_form"):
        level = st.selectbox("English level", list(LEVELS), index=2)
        minutes = st.select_slider("Minimum length (minutes)", LENGTHS, value=10)
        topic = st.text_input(
            "Topic (optional)",
            max_chars=300,
            placeholder="e.g. life at a night market",
        )

        # Optional free-text field: users can enter one or several grammar points.
        # Leaving it empty means the podcast receives no extra grammar-focus instruction.
        grammar_focus = st.text_area(
            "Grammar to emphasize (optional)",
            max_chars=500,
            placeholder=(
                "e.g. Present perfect, past simple vs. present perfect, "
                "second conditional, relative clauses..."
            ),
            help=(
                "Each point is made mandatory, then checked and revised before recording. "
                "Leave this blank for a normal podcast with no specific grammar focus."
            ),
            height=100,
        )

        label = lambda voice: f"{voice} ({VOICES[voice]})"
        first = st.selectbox("Maya's voice", list(VOICES), index=0, format_func=label)
        second = st.selectbox("Ben's voice", list(VOICES), index=1, format_func=label)
        submitted = st.form_submit_button("Create podcast", type="primary")

    resume = st.session_state.pop("resume", False)
    if submitted or resume:
        if not api_keys:
            st.error(
                "No API key found. Add GEMINI_API_KEY to your secrets or environment. "
                "In secrets, it must be above the [gcp_service_account] line."
            )
        elif submitted and first == second:
            st.warning("Choose two different voices.")
        elif submitted:
            st.session_state.pop("episode", None)
            run_safely(
                lambda: create_episode(
                    api_keys,
                    tts_model,
                    level,
                    minutes,
                    topic,
                    (first, second),
                    grammar_focus=grammar_focus,
                )
            )
        else:
            # Resume the already-created episode; its original grammar instructions
            # remain stored in episode["brief"] and are reused for any extra dialogue.
            run_safely(lambda: record_missing(api_keys, tts_model))

    show_episode()


if __name__ == "__main__":
    main()
