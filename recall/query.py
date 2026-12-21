"""Query analysis: resolve time phrases to a date window and split multi-part questions."""

import json
import logging
import re
from datetime import date, datetime, timedelta

from recall.models import QueryPlan, TimeWindow, as_aware
from shared.llm import Generate, generate_with_retry

logger = logging.getLogger(__name__)

# Retry a temporary provider error at most once in query analysis (see analyze_query).
QUERY_ANALYSIS_ATTEMPTS = 2

_MONTHS = [
    "january", "february", "march", "april", "may", "june",
    "july", "august", "september", "october", "november", "december",
]  # fmt: skip
_LAST_N_RE = re.compile(r"\b(?:last|past|previous)\s+(\d+)\s+(day|week|month|year)s?\b")
_MONTH_RE = re.compile(r"\b(?:in|during)\s+(" + "|".join(_MONTHS) + r")(?:\s+((?:19|20)\d{2}))?\b")
_MONTH_NAMES = "|".join(_MONTHS)
_DAY_FIRST_RE = re.compile(
    r"\bon\s+(\d{1,2})(?:st|nd|rd|th)?\s+(" + _MONTH_NAMES + r"),?\s+((?:19|20)\d{2})\b"
)
_MONTH_FIRST_RE = re.compile(
    r"\bon\s+(" + _MONTH_NAMES + r")\s+(\d{1,2})(?:st|nd|rd|th)?,?\s+((?:19|20)\d{2})\b"
)
_YEAR_RE = re.compile(r"\b(?:in|during)\s+((?:19|20)\d{2})\b")


def _shift_month(year: int, month: int, delta: int) -> tuple[int, int]:
    index = year * 12 + (month - 1) + delta
    return index // 12, index % 12 + 1


def _month_window(year: int, month: int, tz) -> TimeWindow:
    next_year, next_month = _shift_month(year, month, 1)
    return TimeWindow(
        datetime(year, month, 1, tzinfo=tz), datetime(next_year, next_month, 1, tzinfo=tz)
    )


def _year_window(year: int, tz) -> TimeWindow:
    return TimeWindow(datetime(year, 1, 1, tzinfo=tz), datetime(year + 1, 1, 1, tzinfo=tz))


def _months_ago(now: datetime, months: int) -> datetime:
    year, month = _shift_month(now.year, now.month, -months)
    next_year, next_month = _shift_month(year, month, 1)
    last_day = (datetime(next_year, next_month, 1) - timedelta(days=1)).day
    return now.replace(year=year, month=month, day=min(now.day, last_day))


def parse_time_phrase(text: str, now: datetime) -> TimeWindow | None:
    """Resolves common relative time phrases without an LLM; returns None when none match or
    the dates fall outside the calendar ("last 3000 years")."""
    try:
        return _time_phrase_window(text, now)
    except (ValueError, OverflowError):
        return None


def _time_phrase_window(text: str, now: datetime) -> TimeWindow | None:
    now = as_aware(now)
    tz = now.tzinfo
    lowered = text.lower()
    today = now.replace(hour=0, minute=0, second=0, microsecond=0)
    monday = today - timedelta(days=today.weekday())

    match = _LAST_N_RE.search(lowered)
    if match and int(match.group(1)) > 0:
        count, unit = int(match.group(1)), match.group(2)
        if unit == "day":
            start = now - timedelta(days=count)
        elif unit == "week":
            start = now - timedelta(weeks=count)
        else:
            start = _months_ago(now, count * (12 if unit == "year" else 1))
        return TimeWindow(start, now)

    if re.search(r"\byesterday\b", lowered):
        return TimeWindow(today - timedelta(days=1), today)
    if re.search(r"\btoday\b", lowered):
        return TimeWindow(today, today + timedelta(days=1))
    if re.search(r"\b(?:last|previous) week\b", lowered):
        return TimeWindow(monday - timedelta(weeks=1), monday)
    if re.search(r"\bthis week\b", lowered):
        return TimeWindow(monday, monday + timedelta(weeks=1))
    if re.search(r"\b(?:last|previous) month\b", lowered):
        return _month_window(*_shift_month(now.year, now.month, -1), tz)
    if re.search(r"\bthis month\b", lowered):
        return _month_window(now.year, now.month, tz)
    if re.search(r"\b(?:last|previous) year\b", lowered):
        return _year_window(now.year - 1, tz)
    if re.search(r"\bthis year\b", lowered):
        return _year_window(now.year, tz)

    match = _MONTH_RE.search(lowered)
    if match:
        month = _MONTHS.index(match.group(1)) + 1
        year = int(match.group(2)) if match.group(2) else now.year - (month > now.month)
        return _month_window(year, month, tz)
    match = _YEAR_RE.search(lowered)
    if match:
        return _year_window(int(match.group(1)), tz)
    return None


def said_on_day(text: str) -> date | None:
    """The exact day a question names ("on 16 June, 2023", "on May 3, 2023"), else None."""
    lowered = text.lower()
    match = _DAY_FIRST_RE.search(lowered)
    if match:
        day, month, year = match.group(1), match.group(2), match.group(3)
    else:
        match = _MONTH_FIRST_RE.search(lowered)
        if not match:
            return None
        month, day, year = match.group(1), match.group(2), match.group(3)
    try:
        return date(int(year), _MONTHS.index(month) + 1, int(day))
    except ValueError:
        return None


def parse_time_range(text: str | None, now: datetime) -> TimeWindow | None:
    """Accepts "START/END" ISO dates (end date inclusive) or a phrase such as "last month"."""
    if not text or not text.strip():
        return None
    if "/" not in text:
        return parse_time_phrase(text, now)
    start_text, end_text = (part.strip() for part in text.split("/", 1))
    tz = as_aware(now).tzinfo
    start = as_aware(datetime.fromisoformat(start_text), tz)
    end = as_aware(datetime.fromisoformat(end_text), tz)
    # Agents write "no end" as 9999-12-31, which has no next day.
    end = min(end, datetime(2200, 1, 1, tzinfo=tz))
    if len(end_text) == 10:  # a bare date includes that whole day
        end += timedelta(days=1)
    return TimeWindow(start, end)


def _strip_fences(text: str) -> str:
    text = text.strip()
    if text.startswith("```"):
        text = text.removeprefix("```json").removeprefix("```").removesuffix("```").strip()
    return text


_POINTING = re.compile(
    r"\b(?:that|those|this|these|the one|the same|earlier|before|previous(?:ly)?|again|"
    r"last time|we|us|our|you|your|i|me|my)\b",
    re.IGNORECASE,
)
# "this year", "that week", "these days" name a period, not earlier talk.
_PERIOD = re.compile(
    r"\b(?:this|that|these|those)\s+(?:year|month|week|weekend|day|morning|afternoon|evening|"
    r"night|summer|winter|spring|autumn|fall|season|time|days|weeks|months|years)\b",
    re.IGNORECASE,
)
_WH_START = re.compile(r"\s*(?:what|which|who|whom|whose|when|where|why|how)\b", re.IGNORECASE)


def points_back(query: str) -> bool:
    """True when the query has a word pointing at earlier talk (that, earlier, we, my...),
    not counting period phrases such as "this year"."""
    return bool(_POINTING.search(_PERIOD.sub(" ", query)))


def _is_third_person_question(query: str) -> bool:
    """A wh-question naming someone after its first word: "What did Caroline research?"."""
    words = re.findall(r"[A-Za-z][A-Za-z']*", query)
    return bool(_WH_START.match(query)) and any(w[0].isupper() and w != "I" for w in words[1:])


def confirm_refers_back(query: str, llm_refers_back: bool) -> bool:
    """Whether a query the model flagged as a back-reference really is one.

    The model also flags plain third-person questions ("How did Melanie's son handle the
    accident?"), which pulls raw rounds over specific facts; those count only with a word
    pointing at the talk itself. Agent requests ("Restart the database server", "Check the
    status of the server from yesterday") keep the model's judgement: they often name what
    the user asked about before without any pointing word.
    """
    if not llm_refers_back:
        return False
    return points_back(query) if _is_third_person_question(query) else True


def _decomposition_prompt(query: str, query_time: datetime, max_sub_queries: int) -> str:
    return f"""You prepare questions for an AI agent's memory search. Return at most {max_sub_queries} search queries in total.

1. If the question asks about more than one distinct thing, split it into self-contained search queries; otherwise return it as the only query.
2. If the question refers back to something discussed earlier without naming it ("that database server", "those issues we talked about"), add one query naming it in general terms as what the user asked about before, e.g. "database server the user asked to check" or "problems the user asked about". Set refers_back to true.
3. If the question uses an abbreviation, add one query with it spelled out, e.g. "AI" -> "artificial intelligence".
4. If answering needs a fact about another person or thing first, add one query for that fact, e.g. "which book did Melanie read on Caroline's advice?" -> "books Caroline mentioned or loves". If the question names a general status or trait, add one query in the concrete words an answer would use, e.g. "Caroline's relationship status" -> "Caroline single, partner, dating, breakup".
5. Only return a time_window for an explicit period such as "last week", "in March" or "before the launch". Words like now, currently, right now, latest and recent are not windows; return null. The current time is {query_time.isoformat()}. The end date is exclusive.
6. Set list to true when the question asks for several items or a count ("what events", "which books", "how many times"); otherwise false.
7. Write answer_statements: 1 to 3 short declarative sentences, each a claim that one stored memory needed for the answer would make true. They are checked by entailment against each memory, and a memory counts if it makes any one of them true, so:
   - If the answer combines several facts (a difference, a comparison, an order, a duration between two events), write one statement per fact, never one sentence joining them, e.g. how many days after buying the tent did I go camping? -> The user actually bought a tent. and The user actually went camping.
   - Always make the person the subject who actually did, has or experienced the thing, and say so with actually or personally, e.g. which sports does Caroline play? -> Caroline actually plays a sport.; how many bikes have I repaired? -> The user has personally repaired a bike. A memory where someone only asked about, planned, wanted or considered it must not make the sentence true.
   - If the question itself asks about plans, wishes, preferences or what was asked, state that instead, e.g. The user plans to travel somewhere., The user asked the assistant for a recipe.
   - Name the general class, never a list of members or alternatives: berries, not strawberries, blueberries or raspberries.
   - Leave out question words, counts and the answer itself.
   - Return [] if refers_back is true or the question is not about stored facts.
8. Return ONLY JSON: {{"sub_queries": ["..."], "time_window": {{"start": "YYYY-MM-DD", "end": "YYYY-MM-DD"}} or null, "refers_back": true or false, "list": true or false, "answer_statements": ["..."]}}

Question: {query}
JSON:"""


def analyze_query(
    query: str,
    query_time: datetime,
    temporal_window: TimeWindow | None = None,
    decompose: bool = True,
    generate: Generate | None = None,
    max_sub_queries: int = 4,
    *,
    strict: bool = False,
) -> QueryPlan:
    """Turns time phrases into a date window and splits multi-part questions.

    Window precedence: explicit argument, then the rule parser, then the LLM. The LLM also
    adds queries for back-references and abbreviations and reports refers_back. The original
    query is always the first sub-query. decompose=False (used by Reflect) skips the LLM.
    """
    plan = QueryPlan(sub_queries=[query], window=temporal_window)
    if temporal_window:
        plan.window_source = "explicit"
    else:
        plan.window = parse_time_phrase(query, query_time)
        plan.window_source = "rules" if plan.window else None

    if not decompose or generate is None:
        return plan

    try:
        prompt = _decomposition_prompt(query, query_time, max_sub_queries)
        # Query analysis is on the answer path: retry a temporary error once (one 429 used to
        # end the answer), but not four times, which after deadline errors cost 4 timeouts
        # plus 21 s of backoff before falling back to the original query.
        data = json.loads(
            _strip_fences(generate_with_retry(generate, prompt, attempts=QUERY_ANALYSIS_ATTEMPTS))
        )
        plan.llm_used = True
        seen = {query.lower()}
        for sub_query in [str(q).strip() for q in data.get("sub_queries") or []][:max_sub_queries]:
            if sub_query and sub_query.lower() not in seen:
                seen.add(sub_query.lower())
                plan.sub_queries.append(sub_query)
        plan.refers_back = confirm_refers_back(query, data.get("refers_back") is True)
        plan.wants_list = data.get("list") is True
        if not plan.refers_back:
            statements = [str(x).strip() for x in data.get("answer_statements") or []]
            plan.answer_statements = [x for x in statements if x][:3]
        window = data.get("time_window")
        has_window = isinstance(window, dict) and window.get("start") and window.get("end")
        if plan.window is None and has_window:
            tz = query_time.tzinfo
            llm_window = TimeWindow(
                as_aware(datetime.fromisoformat(window["start"].strip()), tz),
                as_aware(datetime.fromisoformat(window["end"].strip()), tz),
            )
            # "Right now" can come back as today's window, which would penalise every older
            # memory; drop windows starting today or later (rules already handle "today").
            today = query_time.replace(hour=0, minute=0, second=0, microsecond=0)
            if llm_window.start < today:
                plan.window = llm_window
                plan.window_source = "llm"
    except Exception as e:
        if strict:
            raise
        logger.warning("Query analysis fell back to the original query: %s", e)
    return plan


def agent_plan(
    query: str,
    query_time: datetime,
    *,
    queries: list[str] | None = None,
    time_range: str | None = None,
    entities: list[str] | None = None,
    wants_list: bool = False,
    refers_back: bool = False,
    max_sub_queries: int = 4,
) -> tuple[QueryPlan, list[str]]:
    """A QueryPlan from analysis the calling agent already did; no model call.

    `query` comes first, then up to `max_sub_queries` of the agent's `queries`, then one query
    naming the `entities` (it feeds the entity channel). `time_range` takes "START/END" dates
    (end inclusive) or a phrase; without one, the rule parser reads a phrase in `query`.
    Returns the plan and warnings for arguments that were ignored.
    """
    warnings: list[str] = []
    sub_queries, seen = [query], {query.strip().lower()}
    extra = [str(q).strip() for q in queries or [] if str(q).strip()][:max_sub_queries]
    names = [str(e).strip() for e in entities or [] if str(e).strip()]
    if names:
        extra.append(" ".join(names))
    for text in extra:
        if text.lower() not in seen:
            seen.add(text.lower())
            sub_queries.append(text)
    plan = QueryPlan(sub_queries=sub_queries, window=None, refers_back=bool(refers_back),
                     wants_list=bool(wants_list))  # fmt: skip
    if time_range and time_range.strip():
        try:
            plan.window = parse_time_range(time_range, query_time)
        except ValueError as error:
            warnings.append(f"time_range ignored: {error}")
        if plan.window is None and not warnings:
            warnings.append(f"time_range ignored: could not resolve {time_range!r}")
        plan.window_source = "explicit" if plan.window else None
    if plan.window is None:
        plan.window = parse_time_phrase(query, query_time)
        plan.window_source = "rules" if plan.window else plan.window_source
    return plan, warnings
