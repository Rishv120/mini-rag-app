import pytest
from app.chunking import chunk_text, approx_tokens
from app.mmr import mmr

def test_chunk_sizes_and_overlap():
    text = " ".join(f"w{i}" for i in range(5000))
    ch = chunk_text(text, 1000, 12)
    assert len(ch) > 1
    assert all(approx_tokens(c.text) <= 1010 for c in ch)
    a, b = ch[0].text.split(), ch[1].text.split()
    overlap = len(set(a[-100:]) & set(b[:100]))
    assert overlap > 50  # ~12% of ~769 words ≈ 92
    assert [c.position for c in ch] == list(range(len(ch)))

def test_all_words_covered():
    words = [f"w{i}" for i in range(2000)]
    ch = chunk_text(" ".join(words), 500, 10)
    seen = set(" ".join(c.text for c in ch).split())
    assert seen == set(words)

def test_section_metadata():
    ch = chunk_text("# Alpha\n" + "a " * 50 + "\n# Beta\n" + "b " * 50, 1000, 10)
    assert ch[0].section in ("Alpha", "Beta")

def test_bad_params():
    with pytest.raises(ValueError): chunk_text("x", 10, 10)
    with pytest.raises(ValueError): chunk_text("x " * 100, 500, 80)

def test_mmr_prefers_diverse():
    q = [1, 0]
    cands = [[1, 0], [0.99, 0.01], [0.7, 0.7]]
    picked = mmr(q, cands, 2, lam=0.4)
    assert picked[0] == 0 and picked[1] == 2  # skips the near-duplicate
