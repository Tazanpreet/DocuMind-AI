"""NLP layer: cleaning, sentence splitting, chunking, keyword extraction, entities."""
import re
from collections import Counter

STOPWORDS = set("""a an the and or but if while of at by for with about against between into through during before
after above below to from up down in out on off over under again further then once here there when where why how
all any both each few more most other some such no nor not only own same so than too very can will just don should
now is are was were be been being have has had having do does did doing i me my we our you your he him his she her
it its they them their what which who whom this that these those am would could may might shall also as""".split())

TOKEN_RE = re.compile(r"[A-Za-z0-9][A-Za-z0-9_\-']*")
SENT_RE = re.compile(r"(?<=[.!?])\s+(?=[A-Z0-9\"'(\[])")


def clean_text(text: str) -> str:
    text = text.replace("\x00", " ")
    text = re.sub(r"-\n(?=[a-z])", "", text)          # de-hyphenate line breaks
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def tokenize(text: str, remove_stop: bool = True) -> list[str]:
    toks = [t.lower() for t in TOKEN_RE.findall(text)]
    return [t for t in toks if t not in STOPWORDS] if remove_stop else toks


def split_sentences(text: str) -> list[str]:
    out = []
    for para in re.split(r"\n\s*\n", text):
        para = " ".join(para.split())
        if para:
            out.extend(s.strip() for s in SENT_RE.split(para) if s.strip())
    return out


def chunk_text(text: str, max_words: int = 120, overlap_sents: int = 1) -> list[str]:
    """Sentence-aware sliding window chunking with sentence overlap."""
    sents = split_sentences(text)
    chunks, cur, cur_words = [], [], 0
    for s in sents:
        w = len(s.split())
        if cur and cur_words + w > max_words:
            chunks.append(" ".join(cur))
            cur = cur[-overlap_sents:] if overlap_sents else []
            cur_words = sum(len(x.split()) for x in cur)
        cur.append(s)
        cur_words += w
    if cur:
        chunks.append(" ".join(cur))
    return chunks


def keywords(text: str, k: int = 8) -> list[str]:
    counts = Counter(tokenize(text))
    return [w for w, _ in counts.most_common(k)]


ENTITY_PATTERNS = {
    "DATE": r"\b(?:\d{1,2}[/-]\d{1,2}[/-]\d{2,4}|(?:Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Oct|Nov|Dec)[a-z]*\.? \d{1,2},? \d{4}|\d{4}-\d{2}-\d{2})\b",
    "MONEY": r"(?:₹|\$|€|Rs\.?\s?)\s?\d[\d,]*(?:\.\d+)?(?:\s?(?:million|billion|lakh|crore|k|M|B))?",
    "EMAIL": r"\b[\w.+-]+@[\w-]+\.[\w.-]+\b",
    "PERCENT": r"\b\d+(?:\.\d+)?\s?%",
    "ORG": r"\b(?:[A-Z][a-zA-Z&]+\s){1,3}(?:Inc|Ltd|LLC|Corp|Corporation|Company|Pvt|Technologies|University)\b\.?",
}


def extract_entities(text: str) -> dict[str, list[str]]:
    found = {}
    for label, pat in ENTITY_PATTERNS.items():
        hits = sorted({m.group(0).strip() for m in re.finditer(pat, text)})
        if hits:
            found[label] = hits[:10]
    return found
