"""Facts Retain builds from message structure rather than asking the model.

- Tool calls and JSON tool results become facts quoted exactly as sent, since low-thinking
  extraction tends to skip or paraphrase them.
- A request or a person's turn the model recorded nothing from is kept verbatim, unless it is
  small talk; later questions refer back to requests.
- evidenced_by links join each round's request, tool events and answer.

Their texts start with models.CODE_BUILT_PREFIXES, so later stages can tell them apart.
"""

import dataclasses
import json
import re
from collections import defaultdict

from retain.models import (
    Category,
    ClaimType,
    EntityMention,
    EntityRole,
    EntityType,
    ExtractedFact,
    FactType,
    Speaker,
    Visibility,
)
from retain.wording import FILLER_WORDS, is_acknowledgement

_MAX_ENTITIES = 8  # per code-built fact
_RESULT_CHARS = 600  # a tool result's fact text is cut here


def json_list(text: str) -> list | None:
    """`text` parsed as a JSON array (a serialized event list), else None."""
    try:
        value = json.loads(text)
    except ValueError:
        return None
    return value if isinstance(value, list) else None


def _json(value):
    return json.dumps(value, ensure_ascii=False)


# --- Tool calls and results ------------------------------------------------------------------


def _tool_calls(text):
    """(quote, function) for each function call in a serialized event list
    ([{"tool_calls": [{"function": {...}}]}, ...])."""
    return [
        (_json(call["function"]), call["function"])
        for event in json_list(text) or ()
        if isinstance(event, dict) and isinstance(event.get("tool_calls"), list)
        for call in event["tool_calls"]
        if isinstance(call, dict)
        and isinstance(call.get("function"), dict)
        and isinstance(call["function"].get("name"), str)
        and call["function"]["name"].strip()
    ]


def _tool_results(text):
    """(quote, parsed object) for each JSON object tool result in a serialized event list.
    The quote is the content as escaped inside the serialized events."""
    results = []
    for event in json_list(text) or ():
        if not isinstance(event, dict) or event.get("role") != "tool":
            continue
        content = event.get("content")
        if not isinstance(content, str):
            continue
        try:
            value = json.loads(content)
        except ValueError:
            continue
        if isinstance(value, dict) and value:
            results.append((_json(content)[1:-1], value))
    return results


def _tool_events(chunks, parse):
    """(chunk, quote, item) for each event `parse` finds in a non-user document, when the quote
    lies inside exactly one place in the chunk; an event split across chunks is left to the
    model."""
    parsed = {}
    for chunk in chunks:
        document = chunk.document
        if document.speaker == Speaker.USER:
            continue
        if document.document_id not in parsed:
            parsed[document.document_id] = parse(document.text)
        for quote, item in parsed[document.document_id]:
            if chunk.text.count(quote) == 1:
                yield chunk, quote, item


def _tool_fact(key, chunk, text, evidence, what, names, dates_known):
    return ExtractedFact(
        key=key,
        chunk_id=chunk.chunk_id,
        text=text,
        evidence=evidence,
        fact_type=FactType.EXPERIENCE,
        category=Category.EVENT,
        claim_type=ClaimType.ASSERTED,
        visibility=Visibility.SESSION,
        occurred_at=chunk.document.occurred_at if dates_known else None,
        details={"what": what},
        entities=_object_mentions(names),
    )


def _object_mentions(names):
    return tuple(EntityMention(name, EntityType.OTHER, EntityRole.OBJECT) for name in names)


def _arguments(arguments):
    """Call arguments; a JSON-string payload is parsed when it can be."""
    if isinstance(arguments, str):
        try:
            return json.loads(arguments) if arguments.strip() else {}
        except ValueError:
            pass
    return arguments


def tool_call_facts(chunks, first_key: int, dates_known: bool) -> list[ExtractedFact]:
    """One fact per tool call, built from its JSON so names and arguments stay exact."""
    facts = []
    for chunk, quote, function in _tool_events(chunks, _tool_calls):
        arguments = _arguments(function.get("arguments", {}))
        if isinstance(arguments, dict):
            shown = ", ".join(f"{name} = {_json(value)}" for name, value in arguments.items())
        else:
            shown = _json(arguments)
        name = function["name"].strip()
        text = f"The assistant called the {name} tool with {shown or 'no arguments'}."
        facts.append(
            _tool_fact(
                first_key + len(facts),
                chunk,
                text,
                quote,
                f"called {name}",
                _identifiers(arguments),
                dates_known,
            )
        )
    return facts


def tool_result_facts(chunks, first_key: int, dates_known: bool) -> list[ExtractedFact]:
    """One fact per JSON tool result, listing its scalar fields exactly as returned."""
    facts = []
    for chunk, quote, value in _tool_events(chunks, _tool_results):
        fields = [
            f"{name} = {_json(item)}"
            for name, item in value.items()
            if isinstance(item, (str, int, float)) and not isinstance(item, bool)
        ]
        nested = [_json(item) for item in value.values() if isinstance(item, (list, dict))]
        shown = "; ".join(fields + nested)
        if not shown:
            continue
        if len(shown) > _RESULT_CHARS:
            shown = shown[:_RESULT_CHARS] + "..."
        facts.append(
            _tool_fact(
                first_key + len(facts),
                chunk,
                f"A tool returned: {shown}.",
                quote,
                "tool result",
                _identifiers(value),
                dates_known,
            )
        )
    return facts


# Fields whose values name something (a server, file, person, company), whatever they look like.
_NAME_FIELD = re.compile(
    r"(?:^|_)(?:id|ids|name|title|path|url|uri|host|hostname|domain|file|filename|subject|source|"
    r"company|make|model|vehicle|driver|author|manager|city|address|symbol|ticker|server|device|"
    r"robot)$"
)
_NOT_NAMES = frozenset(
    {"success", "ok", "error", "failed", "true", "false", "none", "null", "yes", "no", "n/a"}
)
_ISO_DATE = re.compile(r"\d{4}-\d{2}-\d{2}")


def _identifiers(value):
    """Entity names in tool JSON: values of naming fields, plus ID-like tokens anywhere else.

    Tool names are left out; they would be hub entities with little to match in a question.
    """
    return tuple(list(dict.fromkeys(_names(value, "")))[:_MAX_ENTITIES])


def _names(value, field):
    if isinstance(value, dict):
        for key, item in value.items():
            # camelCase keys match the snake_case field patterns
            yield from _names(item, re.sub(r"(?<=[a-z0-9])(?=[A-Z])", "_", str(key)).lower())
    elif isinstance(value, list):
        for item in value:
            yield from _names(item, field)
    elif isinstance(value, (str, int)) and not isinstance(value, bool):
        text = " ".join(str(value).split())
        if _NAME_FIELD.search(field) and _is_name(text):
            yield text
        elif isinstance(value, str):
            yield from _id_tokens(text)


def _is_name(text):
    return (
        0 < len(text) <= 80
        and len(text.split()) <= 10
        and text.casefold() not in _NOT_NAMES
        and _ISO_DATE.match(text) is None
    )


def _id_tokens(text):
    tokens = (token.strip(".,;:!?()[]{}'\"") for token in text.split())
    return [token for token in dict.fromkeys(tokens) if _looks_like_id(token)]


def _looks_like_id(value):
    """Short single-token values mixing letters and digits (psql-001, RBT-1234), not dates."""
    return (
        0 < len(value) <= 80
        and not re.search(r"\s", value)
        and re.search(r"\d", value) is not None
        and re.search(r"[^\W\d_]", value) is not None
        and _ISO_DATE.match(value) is None
    )


# --- Turns the model skipped -----------------------------------------------------------------

# Words that open a request ("check the status ...", "can you ...").
_REQUEST_WORDS = (
    r"please|pls|can|could|would|will|should|let'?s|i need|i want|i'd like|check|show|find|get|"
    r"tell|give|help|make|set|send|book|remind|open|run|restart|stop|start|update|create|delete|"
    r"remove|add|list|look"
)
# A short turn that opens like a request or question is kept even without a name or number.
_REQUEST_START = re.compile(
    rf"(?:{_REQUEST_WORDS}|what|when|where|who|whom|whose|why|how|which|is|are|do|does|did)\b",
    re.IGNORECASE,
)
# In a named speaker's turn only requests and answers survive as questions; ordinary
# conversational questions rely on their answers.
_REQUEST_QUESTION = re.compile(rf"(?:{_REQUEST_WORDS}|shall|yes|no)\b", re.IGNORECASE)
_CONFIRMATION_QUESTION = re.compile(
    r",\s*(?:right|correct|okay|ok|isn't it|aren't we|didn't we|don't we)\?+$",
    re.IGNORECASE,
)
# Reactions that only read as filler together ("No way!", "Can't wait!"); "no", "yes" and
# "can't" alone can answer or refuse something ("No, keep db-7.").
_REACTION_PHRASES = re.compile(r"\b(?:no way|can't wait)\b", re.IGNORECASE)
# Words that are filler only in a small-talk question ("Would you do it again?").
_QUESTION_FILLER = frozenset("can could would will tell again way ever".split())


def _straight_quotes(text):
    return text.replace("’", "'")


def _without_speaker(text):
    return re.sub(r"^[^\W\d][\w .'-]{0,39}:\s*", "", text)  # "Melanie: " prefix


def is_chit_chat(text: str, names=(), person: bool = False) -> bool:
    """A short turn with nothing to look up later: only function words and reactions.

    Any number, request, name or other content word keeps the turn ("I was so scared.",
    "Bailey is so sweet!", "The necklace stands for love, faith and strength"). A question
    is judged by the same words ("Can you help?" is kept, "No way, really?" is not), so a
    named person's requests, constraints and confirmations survive but small talk does not.
    """
    words = text.split()
    if len(words) > 12 or re.search(r"\d", text):
        return False
    body = _straight_quotes(_without_speaker(text))
    if not person and _REQUEST_START.match(body.strip()):
        return False
    filler = FILLER_WORDS | _QUESTION_FILLER if body.rstrip().endswith("?") else FILLER_WORDS
    skip = {name.casefold() for name in names}
    for word in _REACTION_PHRASES.sub(" ", body).split():
        folded = word.strip(".,;:!?()[]{}\"'").casefold()
        nickname = len(folded) >= 3 and any(name.startswith(folded) for name in skip)
        if folded and folded not in skip and not nickname and folded not in filler:
            return False
    return True


def _statements(text):
    """Statements, plus the questions worth keeping: requests, confirmations, any number."""
    parts = re.split(r"(?<=[.!?\]])\s+", _without_speaker(text))
    return " ".join(
        part
        for part in parts
        if part
        and (
            not part.rstrip().endswith("?")
            or _REQUEST_QUESTION.match(_straight_quotes(part))
            or _CONFIRMATION_QUESTION.search(_straight_quotes(part))
            or re.search(r"\d", part)
        )
    )


def unrecorded_messages(chunks, extracted, first_key: int) -> list[ExtractedFact]:
    """Keep a message chunk verbatim when extraction recorded nothing from it.

    Requests ("check the status of server psql-001") are what later questions refer back to,
    and the model tends to keep only the reply; in a conversation between people a skipped
    turn would otherwise be lost. Chit-chat ("Wow, so proud of you!") is not kept.
    """
    cited = {fact.chunk_id for fact in extracted}
    names = {c.document.name for c in chunks if c.document.name}
    facts = []
    for chunk in chunks:
        document = chunk.document
        text = " ".join(chunk.text.split())
        person = document.name is not None
        if person:
            text = _statements(text)  # "Melanie said: Melanie: ..." would repeat the name
        if (
            document.speaker == Speaker.TOOL
            or chunk.chunk_id in cited
            or len(text.split()) < 3
            or is_acknowledgement(text)
            or is_chit_chat(text, names, person)
            or json_list(document.text) is not None  # tool events, built above
        ):
            continue
        if person:
            label = f"{document.name} said: "
        elif document.speaker == Speaker.USER:
            label = "The user said: "
        else:
            continue  # an agent's own unextracted reply is not a memory
        facts.append(
            ExtractedFact(
                key=first_key + len(facts),
                chunk_id=chunk.chunk_id,
                text=label + text,
                evidence=chunk.text.strip(),
                fact_type=FactType.WORLD,
                category=Category.OTHER,
                claim_type=ClaimType.ASSERTED,
                visibility=Visibility.SESSION,
                entities=_object_mentions(_id_tokens(text)[:_MAX_ENTITIES]),
            )
        )
    return facts


# --- Round links -----------------------------------------------------------------------------


def link_rounds(facts, chunks, call_keys, result_keys, limit=3) -> list[ExtractedFact]:
    """evidenced_by links inside each round that only code can see.

    A tool call cites the user's request, a tool result the call before it, and an assistant
    fact the tool event whose names it repeats, else the request. Semantic links never join
    these: requests, tool events and answers fall in different categories. evidenced_by keeps
    Reflect from clustering every round into a macro.
    """
    by_chunk = {chunk.chunk_id: chunk for chunk in chunks}
    round_of = _round_numbers(chunk.document for chunk in chunks)
    rounds = defaultdict(list)
    for fact in facts:
        document = by_chunk[fact.chunk_id].document
        rounds[(document.episode_id, round_of[document.document_id])].append(fact)
    tool_keys = call_keys | result_keys

    def position(fact):
        chunk = by_chunk[fact.chunk_id]
        return chunk.document.position, chunk.start + max(chunk.text.find(fact.evidence), 0)

    added = defaultdict(list)
    for members in rounds.values():
        requests = [
            f.key for f in members if by_chunk[f.chunk_id].document.speaker == Speaker.USER
        ][:2]
        events = sorted((f for f in members if f.key in tool_keys), key=position)
        last_call = None
        for fact in events:
            if fact.key in call_keys:
                added[fact.key] += requests
                last_call = fact.key
            elif last_call is not None:
                added[fact.key].append(last_call)
        names = {f.key: {e.name.casefold() for e in f.entities if len(e.name) >= 3} for f in events}
        for fact in members:
            chunk = by_chunk[fact.chunk_id]
            if fact.key in tool_keys or chunk.document.speaker == Speaker.USER:
                continue
            text = fact.text.casefold()
            # Results first: they hold what the reply reports.
            cited = [
                f.key
                for f in sorted(events, key=lambda e: e.key not in result_keys)
                if any(name in text for name in names[f.key])
            ]
            added[fact.key] += cited[:limit] or requests
    return [
        dataclasses.replace(
            fact,
            evidenced_by=tuple(
                key
                for key in dict.fromkeys((*fact.evidenced_by, *added[fact.key]))
                if key != fact.key
            ),
        )
        if added[fact.key]
        else fact
        for fact in facts
    ]


def _round_numbers(documents):
    """Round index of each document in its episode: a user message after a reply starts one.

    An episode may be one exchange or a whole session retained at once."""
    by_episode = defaultdict(dict)
    for document in documents:
        by_episode[document.episode_id][document.document_id] = document
    rounds = {}
    for members in by_episode.values():
        number, replied = 0, False
        for document in sorted(members.values(), key=lambda d: d.position):
            if document.speaker == Speaker.USER and replied:
                number, replied = number + 1, False
            elif document.speaker != Speaker.USER:
                replied = True
            rounds[document.document_id] = number
    return rounds
