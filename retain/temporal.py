"""Date extracted facts by code: relative phrases ("last Friday") resolved against the time the
message was said, and model timestamps validated, corrected or dropped.

The model lands "last Friday" a week early and sometimes counts a date back from a duration,
so code decides these dates; see resolve_relative_dates. docs/RETAIN_NOTES.md ("Time") has the
rules and the cases behind them.
"""

import re
from datetime import date, datetime, timedelta, timezone
from typing import NamedTuple

from retain.models import Category, FactType
from retain.wording import FILLER_WORDS

# --- Timestamps the model wrote --------------------------------------------------------------


def _parse_timestamp(value):
    if value is None:
        return None
    if isinstance(value, datetime):
        if value.utcoffset() is None:
            raise ValueError("Date-time values must include a timezone")
        return value
    if not isinstance(value, str) or not value.strip():
        raise ValueError("Timestamps must be ISO strings or null")
    value = value.strip()
    if re.fullmatch(r"\d{4}-\d{2}-\d{2}", value):
        return datetime.fromisoformat(value).replace(tzinfo=timezone.utc)
    result = datetime.fromisoformat(value.replace("Z", "+00:00"))
    if result.utcoffset() is None:
        raise ValueError("Date-time values must include a timezone")
    return result


def _partial_date_parts(value):
    """(year, month or None) for a reduced-precision ISO date ("2023", "2024-03"), else None."""
    if not isinstance(value, str):
        return None
    match = re.fullmatch(r"([0-9]{4})(?:-([0-9]{2}))?", value.strip())
    if match is None:
        return None
    year = int(match[1])
    month = int(match[2]) if match[2] is not None else None
    if not 1 <= year <= 9999 or (month is not None and not 1 <= month <= 12):
        raise ValueError("Partial dates require a valid year and month")
    return year, month


def parse_fact_timestamp(value, details: dict, field: str) -> datetime | None:
    """A model timestamp as an aware datetime. A year or month alone cannot be stored as one:
    it goes to details["when"] (never made up as January 1 or the 1st) and None is returned."""
    if _partial_date_parts(value) is None:
        return _parse_timestamp(value)
    partial = value.strip()
    existing = details.get("when")
    if existing is None:
        details["when"] = partial
    elif existing != partial:
        details["when"] = f"{existing}; {field}: {partial}"
    return None


def _model_day(row, field):
    """The row's full timestamp in `field`, or None when absent, partial or invalid."""
    value = row[field]
    if not value or _partial_date_parts(value) is not None:
        return None
    try:
        return _parse_timestamp(value)
    except ValueError:
        return None


# --- Relative date phrases -------------------------------------------------------------------

_NUMBER = (
    r"(?P<n>\d+|an?|one|two|three|four|five|six|seven|eight|nine|ten|eleven|twelve|"
    r"(?:a )?couple(?: of)?|several)"
)
_NUMBERS = {
    "a": 1, "an": 1, "one": 1, "two": 2, "three": 3, "four": 4, "five": 5, "six": 6,
    "seven": 7, "eight": 8, "nine": 9, "ten": 10, "eleven": 11, "twelve": 12,
    "a couple": 2, "a couple of": 2, "couple": 2, "couple of": 2,
}  # fmt: skip
_WEEKDAY = (
    r"(?P<day>mon(?:day)?|tue(?:s(?:day)?)?|wed(?:nesday)?|thu(?:r(?:s(?:day)?)?)?|"
    r"fri(?:day)?|sat(?:urday)?|sun(?:day)?)"
)
_WEEKDAYS = ("mon", "tue", "wed", "thu", "fri", "sat", "sun")
_MONTHS = (
    "January", "February", "March", "April", "May", "June", "July", "August", "September",
    "October", "November", "December",
)  # fmt: skip
# (pattern, unit, sign): checked in order, so longer phrases win over their parts.
_RELATIVE = tuple(
    (re.compile(rf"(?<![\w-]){pattern}(?![\w-])", re.IGNORECASE), unit, sign)
    for pattern, unit, sign in (
        (r"the day before yesterday", "day2", -1),
        (r"yesterday|last night", "day", -1),
        (r"today|tonight|this (?:morning|afternoon|evening)|earlier today", "day0", 0),
        (r"tomorrow", "day", 1),
        (rf"{_NUMBER} days? ago", "days", -1),
        (rf"in {_NUMBER} days?", "days", 1),
        (rf"(?:last|this past|past) {_WEEKDAY}", "weekday", -1),
        (rf"next {_WEEKDAY}", "weekday", 1),
        (r"(?:last|this past|past) weekend", "weekend1", -1),
        (rf"{_NUMBER} weekends? ago", "weekends", -1),
        (r"(?:last|this past|past) week", "week1", -1),
        (rf"{_NUMBER} weeks? ago", "weeks", -1),
        (r"(?:last|past) month", "month1", -1),
        (rf"{_NUMBER} months? ago", "months", -1),
        (r"next month", "month1", 1),
        (r"last year", "year1", -1),
        (rf"{_NUMBER} years? ago", "years", -1),
        (r"next year", "year1", 1),
    )
)


class RelativeDate(NamedTuple):
    """A resolved phrase. `value` is a date (kind day or week), (year, month) or a year;
    `display` is how the fact text states it ("on 5 May 2023", "in April 2023")."""

    match: re.Match
    kind: str
    value: object
    display: str


def _count(match):
    word = " ".join((match.groupdict().get("n") or "1").casefold().split())
    if word.isdigit():
        return int(word)
    return _NUMBERS.get(word, 3)  # "several"


def _day_text(day):
    return f"{day.day} {_MONTHS[day.month - 1]} {day.year}"


def relative_dates(text: str, said_on: datetime) -> list[RelativeDate]:
    """Every relative date phrase in `text`, in order, resolved against the day it was said.
    Overlapping phrases keep the longer one ("the day before yesterday")."""
    found = []
    for pattern, unit, sign in _RELATIVE:
        for match in pattern.finditer(text):
            found.append((match.start(), -len(match[0]), match, unit, sign))
    found.sort(key=lambda row: row[:2])
    resolved, end = [], -1
    for start, _, match, unit, sign in found:
        if start >= end:
            resolved.append(_resolve_phrase(match, unit, sign, said_on.date()))
            end = match.end()
    return resolved


def relative_date(text: str, said_on: datetime) -> RelativeDate | None:
    """The first relative date phrase in `text`, or None."""
    found = relative_dates(text, said_on)
    return found[0] if found else None


def _resolve_phrase(match, unit, sign, today):
    if unit in {"day", "day0", "day2", "days"}:
        n = {"day": 1, "day0": 0, "day2": 2}.get(unit) or _count(match)
        day = today + timedelta(days=sign * n)
        return RelativeDate(match, "day", day, "on " + _day_text(day))
    if unit == "weekday":
        target = _WEEKDAYS.index(match["day"].casefold()[:3])
        step = (today.weekday() - target) % 7 or 7  # strictly before (or after) today
        day = today - timedelta(days=step) if sign < 0 else today + timedelta(days=(-step) % 7 or 7)
        return RelativeDate(match, "day", day, "on " + _day_text(day))
    if unit in {"weekend1", "weekends"}:
        n = 1 if unit == "weekend1" else _count(match)
        # The Saturday before this week's Monday; said on a weekend, that is the one before.
        monday = today - timedelta(days=today.weekday())
        saturday = monday - timedelta(days=2) - timedelta(weeks=n - 1)
        return RelativeDate(match, "day", saturday, "the weekend of " + _day_text(saturday))
    if unit in {"week1", "weeks"}:
        n = 1 if unit == "week1" else _count(match)
        day = today - timedelta(weeks=n)
        before = "the week" if n == 1 else f"{n} weeks"
        return RelativeDate(match, "week", day, f"{before} before {_day_text(today)}")
    if unit in {"month1", "months"}:
        n = (1 if unit == "month1" else _count(match)) * sign
        index = today.year * 12 + today.month - 1 + n
        year, month = divmod(index, 12)
        return RelativeDate(match, "month", (year, month + 1), f"in {_MONTHS[month]} {year}")
    n = 1 if unit == "year1" else _count(match)
    year = today.year + sign * n
    if unit == "year1":
        return RelativeDate(match, "year", year, f"in {year}")
    return RelativeDate(match, "year", year, f"{match[0]} (around {year})")


# --- Which phrase dates this fact ------------------------------------------------------------

_SENTENCE_END = re.compile(r"(?<=[.!?])\s+")
# Clause boundaries: sentence ends, semicolons and joining conjunctions ("... and I fly out").
_CLAUSE_BREAK = re.compile(r"(?<=[.!?])\s+|\s*;\s*|,?\s+(?:and|but|while|whereas)\s+", re.I)
_TIME_WORDS = frozenset(
    """last next past ago week weeks weekend weekends month months year years day days yesterday
    today tomorrow tonight night morning afternoon evening earlier couple several monday tuesday
    wednesday thursday friday saturday sunday mon tue tues wed thu thur thurs fri sat sun""".split()
)


def _sentence_of(text, quote):
    """The sentence(s) of `text` that hold `quote`: a short quote often leaves out the
    "last week" said a few words later."""
    start = text.find(quote)
    if start < 0:
        return quote
    end = start + len(quote)
    bounds = [0, *(m.end() for m in _SENTENCE_END.finditer(text)), len(text)]
    left = max(b for b in bounds if b <= start)
    right = min((b for b in bounds if b >= end), default=len(text))
    return text[left:right]


def _content_words(text, skip):
    return {
        word[:5]
        for word in re.findall(r"[^\W\d_]{3,}", text.casefold())
        if word not in FILLER_WORDS and word not in _TIME_WORDS and word not in skip
    }


def _own_relative_dates(source, fact_text, said_on, skip=frozenset()):
    """The relative date phrases of `source` that belong to this fact.

    A phrase in another clause dates another event: in "My sister arrived on Tuesday and I fly
    out next Friday", "next Friday" is not when the sister arrived. A source of one clause
    keeps every phrase; otherwise a phrase counts only when its clause shares a content word
    with the fact text.
    """
    found = relative_dates(source, said_on)
    bounds = [0, *(m.end() for m in _CLAUSE_BREAK.finditer(source)), len(source) + 1]
    if len(bounds) <= 2 or not found:
        return found
    fact_words = _content_words(fact_text, skip)
    owned = []
    for item in found:
        start = item.match.start()
        left = max(b for b in bounds if b <= start)
        right = min(b for b in bounds if b > start)
        clause = source[left:right].replace(item.match[0], " ")
        if fact_words & _content_words(clause, skip):
            owned.append(item)
    return owned


def resolve_relative_dates(row: dict, chunk) -> dict:
    """Date a fact row from a relative phrase in what was said, overriding the model's date.

    The phrase is looked for in the quote, then the sentence around it, then the fact text;
    in the quote and the sentence it must sit in a clause about this fact. Failing those, a
    model date a few days off the chunk's only day phrase, on the same side of the day said,
    is replaced when that phrase's clause is about this fact: the model computed it from that
    phrase (often a week early), and code does it reliably.
    A disagreement never drops the fact: the code's date wins. The fact text gets the
    absolute date, so an answer never counts back from it a second time.

    `row` is updated in place (text, occurred_at/valid_from, details["when"]) and returned.
    """
    details = row["details"]
    said_on = chunk.document.occurred_at
    field = (
        "occurred_at"
        if row["category"] == Category.EVENT or row["fact_type"] == FactType.EXPERIENCE
        else "valid_from"
    )
    skip = frozenset({chunk.document.name.casefold()} if chunk.document.name else ())
    found = None
    for source in (row["evidence"], _sentence_of(chunk.text, row["evidence"])):
        owned = _own_relative_dates(source, row["text"], said_on, skip)
        if owned:
            found = owned[0]
            break
    else:
        found = relative_date(row["text"], said_on)
    when = details.get("when")
    if found is None:
        supplied = _model_day(row, field) or _model_day(row, "occurred_at")
        candidates = [f for f in relative_dates(chunk.text, said_on) if f.kind == "day"]
        owned = [
            f
            for f in _own_relative_dates(chunk.text, row["text"], said_on, skip)
            if f.kind == "day"
        ]
        day = supplied.astimezone(said_on.tzinfo).date() if supplied is not None else None
        if (
            day is not None
            and day != said_on.date()
            and len({f.value for f in candidates}) == 1
            and owned
            and (day < said_on.date()) == (candidates[0].value < said_on.date())
            and 0 < abs((day - candidates[0].value).days) <= 14  # the model's off-by-a-week date
            and not _ABSOLUTE_DAY.search(chunk.text)
        ):
            found = candidates[0]
        elif isinstance(when, str) and relative_date(when, said_on):
            details["when"] = None  # a relative phrase the source doesn't support
            return row
        else:
            return _drop_invented_dates(row, chunk.text, said_on)
    match, kind, value, display = found
    if _SHARED_MEDIA.match(row["text"]):
        # "Melanie shared a photo of a painting she did last week": the phrase dates the
        # painting, but the sharing happened when it was said. Only the text gets the date.
        row["text"] = _absolute_text(row["text"], match[0], kind, display, value)
        return row
    if kind in {"day", "week"}:
        resolved = datetime(value.year, value.month, value.day, tzinfo=said_on.tzinfo)
        supplied = _model_day(row, field)
        keep = supplied is not None and supplied.astimezone(said_on.tzinfo).date() == value
        row[field] = (supplied if keep else resolved).isoformat()
        if field == "valid_from" and _model_day(row, "occurred_at") is not None:
            row["occurred_at"] = row[field]
    else:
        row[field] = None
    if kind != "day" and (not isinstance(when, str) or relative_date(when, said_on)):
        details["when"] = _when_text(kind, value, display)
    # The text may word the phrase differently from the quote ("last Friday" for "Last Fri").
    worded = relative_date(row["text"], said_on)
    same = worded is not None and (worded.kind, worded.value) == (kind, value)
    phrase = worded.match[0] if same else match[0]
    row["text"] = _absolute_text(
        row["text"], phrase, kind, display, value, add=field == "occurred_at"
    )
    return row


def _when_text(kind, value, display):
    """details["when"] for a week, month or year phrase (a day is a full timestamp)."""
    if kind == "week":
        return display
    if kind == "month":
        year, month = value
        return f"{_MONTHS[month - 1]} {year}"
    return str(value)


# A fact about showing something in the turn itself ("Melanie shared a photo of ...").
_SHARED_MEDIA = re.compile(
    r"[^\W\d][\w .'-]{0,39} (?:shared|showed|sent) (?:a |an |her |his |their )?"
    r"(?:photo|photograph|photography|picture|pic|image|video)\b",
    re.IGNORECASE,
)


# --- Dates the model invented ----------------------------------------------------------------


def _drop_invented_dates(row, source, said_on):
    """Drop a full date far from the day said when the turn shows it was counted from a duration.

    "I've known them for 4 years" once came back dated 2019, and the answer then counted back
    four more years; "5 years already!" came back as 2018 although the only date phrase in
    the turn was a figurative "feels like just yesterday". Only such a duration is evidence
    against the date: "Book my flight for Dec 20" and "invoice 12/30" keep theirs. Even then a
    month, year, season or holiday may be where the date came from, so it stands, and a
    relative phrase supports it if it resolves to about that date. Otherwise the message time
    stands instead.
    """
    if not _DURATION.search(source) or _DATE_WORDS.search(source):
        return row
    phrases = [found.value for found in relative_dates(source, said_on) if found.kind == "day"]
    for field in ("occurred_at", "valid_from"):
        day = _model_day(row, field)
        if day is None:
            continue
        day = day.astimezone(said_on.tzinfo)
        supported = any(abs((day.date() - value).days) <= 31 for value in phrases)
        if not supported and abs((day - said_on).days) > 31:
            row[field] = None
    return row


_WEEKDAY_NAME = r"(?:(?:mon|tues|wednes|thurs|fri|satur|sun)day,? (?:the )?)?"
_MONTH_NAME = "|".join(_MONTHS)
_ORDINAL = r"(?:st|nd|rd|th)?"
# An absolute day the model wrote itself: "on Friday, 7 July 2023", "July 7th, 2023".
_ABSOLUTE_DAY = re.compile(
    rf"(?:\b(?:on|in) )?\b{_WEEKDAY_NAME}"
    rf"(?:(?P<d1>\d{{1,2}}){_ORDINAL}(?: of)? (?P<m1>{_MONTH_NAME})"
    rf"|(?P<m2>{_MONTH_NAME}) (?P<d2>\d{{1,2}}){_ORDINAL})(?:,? (?P<y>\d{{4}}))?\b",
    re.IGNORECASE,
)
# Any month, year, season or holiday in the source: the model's date may come from it.
_DATE_WORDS = re.compile(
    rf"\b(?:{_MONTH_NAME}|(?:19|20)\d{{2}}|spring|summer|fall|autumn|winter|christmas|"
    r"thanksgiving|easter|halloween|new year)\b",
    re.IGNORECASE,
)
# A length of time ("for 4 years", "5 years already!"), not a point in time ("in 2 years",
# "3 years ago", "a 5 year old").
_DURATION = re.compile(
    rf"(?<![\w-])(?<!\bin ){_NUMBER} (?:years?|months?|weeks?|decades?)(?![\w-])"
    r"(?! (?:ago|from now|later|earlier|before|after|old)\b)(?![ -]old\b)",
    re.IGNORECASE,
)
_MONTH_YEAR = re.compile(rf"\b(?:{_MONTH_NAME}) \d{{4}}\b|\b(?:19|20)\d{{2}}\b", re.IGNORECASE)


# --- Writing the date into the fact text -----------------------------------------------------


def _absolute_day(match, default_year):
    month = next(m for m in _MONTHS if m.casefold() == (match["m1"] or match["m2"]).casefold())
    try:
        return date(
            int(match["y"] or default_year),
            _MONTHS.index(month) + 1,
            int(match["d1"] or match["d2"]),
        )
    except ValueError:
        return None


def _absolute_text(text, phrase, kind, display, value=None, add=False):
    """Put the resolved date in the fact text exactly once.

    The relative phrase becomes the date, or is dropped when the date is already there. A day
    the model computed itself (a week early, say) is replaced when it is the only date given.
    An event whose text gives no date at all gets one (`add`), since answers read the text.
    """
    pattern = re.compile(
        rf"(?:\b(?:on|in|during|over) )?(?<![\w-]){re.escape(phrase)}(?![\w-])", re.IGNORECASE
    )
    if kind == "year" and "(around" in display:
        return pattern.sub(lambda m: m[0] + display[len(phrase) :], text, count=1)
    if pattern.search(text):
        if kind == "day" and _day_text(value).casefold() in text.casefold():
            text = pattern.sub("", text, count=1)
        else:
            return pattern.sub(display, text, count=1)
    elif add and kind != "year" and not _ABSOLUTE_DAY.search(text) and not _MONTH_YEAR.search(text):
        body, end = re.match(r"(.*?)([.!]?)\s*$", text, re.DOTALL).groups()
        text = f"{body} {display}{end or '.'}"
    elif kind == "day":
        days = list(_ABSOLUTE_DAY.finditer(text))
        if len(days) == 1:
            written = _absolute_day(days[0], value.year)
            if written is not None and written != value and abs((written - value).days) <= 14:
                lead = "on " if days[0][0].casefold().startswith(("on ", "in ")) else ""
                text = text[: days[0].start()] + lead + _day_text(value) + text[days[0].end() :]
    return re.sub(r"\s+([,.;!?])", r"\1", re.sub(r" {2,}", " ", text)).strip()
