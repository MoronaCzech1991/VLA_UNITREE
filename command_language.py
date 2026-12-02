"""Language check for instructions sent to a simulated robot policy."""

import re
from functools import lru_cache

from training.prompts import EXAMPLES, PHRASES

ENGLISH_HINT = 'Enter a command in English, for example "Walk to the white car."'
# Single words and very short phrases can have no language-identifying n-grams.
EXAMPLE_WORDS = {"target"} | frozenset(
    token
    for commands in (*EXAMPLES.values(), *PHRASES.values())
    for command in commands
    for token in re.findall(r"[a-z]+", command.casefold())
)


@lru_cache(maxsize=128)
def is_english_command(command):
    from py3langid import rank

    from box_colors import box_request

    text, _ = box_request(command.casefold().strip())
    tokens = re.findall(r"[^\W\d_]+", text)
    if not tokens:
        return False
    if all(word in EXAMPLE_WORDS for word in tokens):
        return True
    first, second = rank(text)[:2]
    return first[0] == "en" and first[1] - second[1] > 1.0
