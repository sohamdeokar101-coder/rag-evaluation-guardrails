import re
from typing import List, Set

# Keeps technical identifiers such as ERR-9021 or acme-service as single tokens
_TOKEN = re.compile(r"[\w-]+")

STOPWORDS: Set[str] = {
    "a", "an", "and", "are", "as", "at", "be", "by", "can", "do", "does", "for", "from", "how", "if",
    "in", "is", "it", "of", "on", "or", "should", "that", "the", "this", "to", "what", "when", "which",
    "who", "will", "with", "you", "your", "i", "we", "my", "our", "its", "after", "before", "per",
}


def tokenize(text: str) -> List[str]:
    return _TOKEN.findall(text.lower())


def content_tokens(text: str) -> Set[str]:
    return {t for t in tokenize(text) if t not in STOPWORDS}
