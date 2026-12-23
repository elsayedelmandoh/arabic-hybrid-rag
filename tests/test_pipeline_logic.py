"""Unit tests for the model-free logic: normalization, chunking, RRF, gate."""
from config import ABSTAIN_THRESHOLD, CHUNK_OVERLAP, CHUNK_WORDS
from generate import ABSTAIN_MSG, Generator
from ingest import chunk, normalize, tokenize
from retrieve import HybridRetriever


def test_normalize_unifies_alef_ya_ta_and_digits():
    assert normalize("إأآا") == "اااا"
    assert normalize("على المدرسة ٣٥") == "علي المدرسه 35"


def test_normalize_strips_diacritics_and_tatweel():
    assert normalize("العِلْمُ") == "العلم"
    assert normalize("كتـــاب") == "كتاب"


def test_tokenize_lowercases_and_splits():
    assert tokenize("BM25 و bge-m3!") == ["bm25", "و", "bge", "m3"]


def test_chunk_windows_overlap():
    words = [f"w{i}" for i in range(CHUNK_WORDS + 10)]
    chunks = chunk(" ".join(words))
    assert len(chunks) == 2
    assert chunks[0].split() == words[:CHUNK_WORDS]
    # second window starts CHUNK_OVERLAP words before the first one ends
    assert chunks[1].split()[0] == words[CHUNK_WORDS - CHUNK_OVERLAP]


def test_chunk_short_text_is_one_chunk():
    assert chunk("ثلاث كلمات فقط") == ["ثلاث كلمات فقط"]


def _retriever():
    return HybridRetriever.__new__(HybridRetriever)  # fuse needs no state


def test_fuse_rewards_agreement_between_rankings():
    fused = _retriever().fuse([1, 2, 3], [2, 1, 4])
    assert fused[:2] == [1, 2] or fused[:2] == [2, 1]
    assert set(fused) == {1, 2, 3, 4}


def test_fuse_single_ranking_preserves_order():
    assert _retriever().fuse([5, 3, 9]) == [5, 3, 9]


def _generator():
    return Generator.__new__(Generator)  # gate runs before any model use


def test_gate_abstains_below_threshold():
    hits = [({"id": "a#0", "text": "نص"}, ABSTAIN_THRESHOLD - 0.01)]
    result = _generator().answer("سؤال؟", hits)
    assert result == {"answer": ABSTAIN_MSG, "abstained": True, "sources": []}


def test_gate_abstains_with_no_hits_or_no_score():
    assert _generator().answer("سؤال؟", [])["abstained"] is True
    hits = [({"id": "a#0", "text": "نص"}, None)]
    assert _generator().answer("سؤال؟", hits)["abstained"] is True
