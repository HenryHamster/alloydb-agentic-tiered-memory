"""Word lists that tell content from small talk, shared by extraction and date resolution."""

import re

# Whole messages with nothing to remember; they skip the model call.
_ACKNOWLEDGEMENTS = frozenset(
    {
        "ok", "okay", "ok thanks", "okay thanks", "thanks", "thank you", "thanks a lot",
        "thank you so much", "great", "great thanks", "cool", "got it", "perfect", "awesome",
        "hi", "hello", "hey", "bye", "goodbye", "you're welcome", "you are welcome",
        "no problem", "sounds good",
    }
)  # fmt: skip

# Words that carry no fact on their own: function words and reactions ("wow, so proud of you").
FILLER_WORDS = frozenset(
    """a an the and or but so to of for in on at with about it its it's this that that's these
    those is am are was were be been being do does did have has had i i'm i've i'll i'd me my
    you you're your yours we we're our us he she they them their his her him just really very
    too also all much more such what how oh aw aww awww ah ahh ooh hmm wow yay yeah yep nope ok
    okay haha lol omg hey hi hello thanks thank great awesome amazing cool nice lovely beautiful
    wonderful fantastic incredible brilliant sweet good glad happy proud congrats congratulations
    sounds sound looks seems totally definitely absolutely agree true right same love
    wait hear means mean lot always here there know fun moment day time experience pic
    picture photo stuff thing things""".split()
)


def is_acknowledgement(text: str) -> bool:
    """True for an empty message or a bare "ok thanks", "hello", ..."""
    words = re.sub(r"[^\w\s']", " ", text.casefold()).split()
    return not words or " ".join(words) in _ACKNOWLEDGEMENTS
