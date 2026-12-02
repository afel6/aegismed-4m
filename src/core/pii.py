"""Keeps personal data out of prompts: ids, phone numbers, emails and patient names become fixed labels."""

import logging
import re
import unicodedata
from collections.abc import Callable, Iterable, Iterator, Sequence
from datetime import date
from itertools import batched, chain

from src.core.constants import TENANT_PREFIX
from src.core.errors import LLMUnavailableError
from src.core.ports import LLMClient
from src.core.schemas import TenantContext

log = logging.getLogger(__name__)

_EMAIL = re.compile(r"(?<![^\s@<>()\[\],;:\"])[^\s@<>()\[\],;:\"]++@[\w-]+(?:\.[\w-]+)+")
_ID = re.compile(r"(?<!\d)\d{11}(?!\d)")

# A phone number is a whole run of digits and these separators.
_SPACES = r"\s\u200b\u2060\ufeff"
_DASHES = (
    r"\-\u00ad\u058a\u05be\u1400\u1806\u2010-\u2015\u2043\u2053\u2212\u2e17\u2e1a\u2e3a\u2e3b\u2e40\u2e5d"
    r"\u301c\u3030\u30a0\ufe31\ufe32\ufe58\ufe63\uff0d\U00010ead"
)
_RUN = re.compile(rf"(?:[\d{_SPACES}{_DASHES}./()+]|,(?=\d))++")
_PREFIX = re.compile(r"(?<!\d)\+|\A\D*00")
_OPENING = re.compile(r"\D*(?:\+\d{2}|0\d{3})")  # a country code, a Turkish area code
# A run from its first '+', '(' or digit to its last digit; a ')' after that stays.
_NUMBER = re.compile(r"(?:[+(]\D*)?\d(?:.*\d)?", re.DOTALL)
_MIN_DIGITS = 10
_MIN_PREFIXED_DIGITS = 8

# Never part of a run: a patient id (no letter or digit before it) and a date, also with the time after it.
# A date whose own separator joins it to one more digit is a piece of a longer number.
_PATIENT_ID = rf"(?<![^\W_])(?:{'|'.join(TENANT_PREFIX.values())})-[0-9]{{4,6}}"
_DATE = "|".join(
    rf"(?<!\d{sep})[0-9]{{{first}}}{sep}[0-9]{{2}}{sep}[0-9]{{{last}}}(?!{sep}\d)"
    for sep, first, last in [(r"\.", 2, 4), ("/", 2, 4), ("-", 2, 4), ("-", 4, 2)]
)
_TIME = r"(?:[01][0-9]|2[0-3]):[0-5][0-9](?::[0-5][0-9])?"
_KEPT = re.compile(rf"(?:{_PATIENT_ID}|(?<!\d)(?P<date>{_DATE})(?:(?:\s+|T){_TIME})?)(?!\d)")

# I, İ, ı and i are one letter. A lower-cased İ can also arrive as i and this combining dot.
_I_FORMS = "Iİıi"
_DOT_ABOVE = "\u0307"


class Redactor:
    """Replaces personal data in a text; `names` gives the full names of the context's own patients."""

    def __init__(self, names: Callable[[TenantContext], Sequence[str]]) -> None:
        self._names = names

    def redact(self, ctx: TenantContext, text: str) -> str:
        """The text in Unicode form NFC, with [ID], [PHONE], [EMAIL] and [NAME] for what they replace."""
        return self.for_tenant(ctx)(text)

    def for_tenant(self, ctx: TenantContext) -> Callable[[str], str]:
        """`redact` for several texts of one request: the names are read once."""
        names = _names_pattern(self._names(ctx))
        return lambda text: _replace(unicodedata.normalize("NFC", text), names)


class RedactingLLM(LLMClient):
    """An LLMClient that redacts every prompt for the cloud; air-gapped prompts are unchanged."""

    def __init__(self, inner: LLMClient, redactor: Redactor) -> None:
        self._inner = inner
        self._redactor = redactor

    def chat(
        self,
        ctx: TenantContext,
        messages: list[dict[str, str]],
        *,
        json_mode: bool = False,
        max_tokens: int = 512,
    ) -> str:
        texts = [text for message in messages for key, text in message.items() if key != "role"]
        redacted = iter(self._redacted(ctx, texts))
        sent = [
            {key: text if key == "role" else next(redacted) for key, text in message.items()}
            for message in messages
        ]
        return self._inner.chat(ctx, sent, json_mode=json_mode, max_tokens=max_tokens)

    def chat_vision(self, ctx: TenantContext, prompt: str, image_bytes: bytes, mime: str) -> str:
        (sent,) = self._redacted(ctx, [prompt])
        return self._inner.chat_vision(ctx, sent, image_bytes, mime)

    def _redacted(self, ctx: TenantContext, texts: list[str]) -> list[str]:
        if ctx.mode != "CLOUD_NIM":
            return texts
        try:
            redact = self._redactor.for_tenant(ctx)
            return [redact(text) for text in texts]
        except Exception as error:  # whatever went wrong, an unredacted prompt is never sent
            log.error("prompt not redacted, not sent: %s", type(error).__name__)
            raise LLMUnavailableError(
                "The language model is unavailable: patient names could not be read."
            ) from None


def _replace(text: str, names: re.Pattern[str] | None) -> str:
    """The text with one label for each run of overlapping finds, the label of the run's first find."""
    parts, end = [], 0
    for start, stop, label in sorted(_finds(text, names), key=lambda find: (find[0], -find[1])):
        if start >= end:
            parts += [text[end:start], label]
        end = max(end, stop)
    return "".join(parts) + text[end:]


def _finds(text: str, names: re.Pattern[str] | None) -> Iterator[tuple[int, int, str]]:
    yield from ((*found.span(), "[EMAIL]") for found in _EMAIL.finditer(text))
    yield from ((*span, "[ID]") for span in _turkish_ids(text, 0, len(text)))
    yield from ((*span, "[PHONE]") for span in _phones(text))
    if names:
        yield from ((*found.span(), "[NAME]") for found in names.finditer(_fold(text)))


def _phones(text: str) -> Iterator[tuple[int, int]]:
    """Every run that is a phone number, whole, but for the Turkish ids in it.

    A patient id or a date ends a run, and the next one starts after it. Accepted cost: a long series of
    lab values is such a run too.
    """
    for start, stop in _between(_kept(text), 0, len(text)):
        for run in _RUN.finditer(text, start, stop):
            if _is_phone(run):
                yield from _numbers(text, *run.span())


def _numbers(text: str, start: int, stop: int) -> Iterator[tuple[int, int]]:
    for first, last in _between(_turkish_ids(text, start, stop), start, stop):
        if _digits(text[first:last]):
            yield _NUMBER.search(text, first, last).span()


def _between(spans: Iterable[tuple[int, int]], start: int, stop: int) -> Iterator[tuple[int, int]]:
    """The spans from start to stop that the given ones leave."""
    return batched([start, *chain.from_iterable(spans), stop], 2)


def _is_phone(run: re.Match[str]) -> bool:
    """Ten digits or more, or eight or more when '00' comes first or from a '+' that follows no digit.

    Fewer digits too when the run opens like a phone number and a date cuts it short.
    """
    written = run.group()
    prefix = _PREFIX.search(written)
    prefixed = _digits(written[prefix.start() :]) if prefix else 0
    cut_by_date = run.string[run.end() : run.end() + 1].isdecimal()  # a run takes every other digit
    opens = cut_by_date and _OPENING.match(written)
    return _digits(written) >= _MIN_DIGITS or prefixed >= _MIN_PREFIXED_DIGITS or bool(opens)


def _kept(text: str) -> Iterator[tuple[int, int]]:
    return (found.span() for found in _KEPT.finditer(text) if not found["date"] or _is_real(found["date"]))


def _is_real(written: str) -> bool:
    """The date's day exists, and its year starts with no 0 (as a Turkish area code does)."""
    parts = re.split(r"\D", written)
    year, month, day = parts if len(parts[0]) == len("YYYY") else reversed(parts)
    try:
        date(int(year), int(month), int(day))
    except ValueError:
        return False
    return not year.startswith("0")


def _digits(text: str) -> int:
    return sum(map(str.isdecimal, text))


def _turkish_ids(text: str, start: int, stop: int) -> Iterator[tuple[int, int]]:
    return (found.span() for found in _ID.finditer(text, start, stop) if _is_turkish_id(found.group()))


def _is_turkish_id(number: str) -> bool:
    """The checksum of a Turkish identity number: first digit not 0, tenth and eleventh as computed."""
    digits = [int(char) for char in number]
    tenth = (sum(digits[0:9:2]) * 7 - sum(digits[1:8:2])) % 10
    return digits[0] != 0 and digits[9] == tenth and digits[10] == sum(digits[:10]) % 10


def _names_pattern(names: Sequence[str]) -> re.Pattern[str] | None:
    """Matches a folded full name, the longest first; None when no name has a letter to match."""
    split = [_fold(unicodedata.normalize("NFC", name)).split() for name in names if name]
    longest_first = sorted(split, key=lambda words: sum(map(len, words)), reverse=True)
    forms = [_name_form(words) for words in longest_first if words]
    return re.compile("|".join(forms)) if forms else None


def _name_form(words: list[str]) -> str:
    """A full name also matches before a suffix; a name of one word only as a word ("Can", not "Cancer")."""
    plain = (re.escape(word.replace("i" + _DOT_ABOVE, "i")) for word in words)
    form = r"\s+".join(word.replace("i", f"i{_DOT_ABOVE}?") for word in plain)
    return form if len(words) > 1 else rf"(?<!\w){form}(?!\w)"


def _fold(text: str) -> str:
    """Lower case without diacritics for matching, one character for each character."""
    return "".join(map(_fold_char, text))


def _fold_char(char: str) -> str:
    if char in _I_FORMS:
        return "i"
    base = unicodedata.normalize("NFD", char)[0]
    return next((form for form in (base.casefold(), base.lower()) if len(form) == 1), base)
