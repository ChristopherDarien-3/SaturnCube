import json
import random

import numpy as np
import pytest

import saturncube as sc
from saturncube.codegen import BPETokenizer
from saturncube.retrieval import BM25Index, VectorStore

CORPUS = ["def add(a, b):\n    return a + b\n"] * 6 + ["for i in range(10):\n    print(i)\n"] * 6 + ["class Stack:\n    pass\n"] * 4


@pytest.fixture(scope="module")
def tok():
    return BPETokenizer(80, special_tokens=["<pad>", "<bos>", "<eos>"]).train(CORPUS)


# ---------------------------------------------------------------------------------- tokenizer ---
def test_any_text_round_trips_exactly(tok):
    rng = random.Random(0)
    alphabet = "abcdefghij_ 0123456789\n\t(){}[]+-*/=:,.#\"'é✓日本語🙂"
    for _ in range(300):
        text = "".join(rng.choice(alphabet) for _ in range(rng.randint(0, 60)))
        assert tok.decode(tok.encode(text)) == text, repr(text)
    assert tok.decode(tok.encode("")) == ""


def test_vocab_size_counts_bytes_merges_and_special_tokens(tok):
    assert tok.vocab_size == 256 + len(tok.merges) + 3
    assert tok.special_ids == {"<pad>": 256 + len(tok.merges), "<bos>": 257 + len(tok.merges), "<eos>": 258 + len(tok.merges)}
    assert (tok.pad_id, tok.bos_id, tok.eos_id) == (tok.special_ids["<pad>"], tok.special_ids["<bos>"], tok.special_ids["<eos>"])
    assert BPETokenizer(10).vocab_size == 256 and BPETokenizer(10).pad_id is None


def test_special_ids_follow_the_merges_so_byte_and_merge_ids_never_move():
    t = BPETokenizer(40, special_tokens=["<eos>"])
    before = t.special_ids["<eos>"]
    t.train(CORPUS)
    assert before == 256 and t.special_ids["<eos>"] == 256 + len(t.merges) and t.encode("def add") == BPETokenizer(40).train(CORPUS).encode("def add")


def test_bos_and_eos_wrap_the_ids_and_need_to_be_configured(tok):
    ids = tok.encode("add", bos=True, eos=True)
    assert ids[0] == tok.bos_id and ids[-1] == tok.eos_id and ids[1:-1] == tok.encode("add")
    with pytest.raises(ValueError, match="no bos special token"):
        BPETokenizer(10).encode("x", bos=True)
    with pytest.raises(ValueError, match="no eos special token"):
        BPETokenizer(10, special_tokens=["<pad>"]).encode("x", eos=True)


def test_special_token_strings_in_text_are_plain_text_unless_allowed(tok):
    plain = tok.encode("a<eos>b")
    assert tok.eos_id not in plain and tok.decode(plain) == "a<eos>b"
    allowed = tok.encode("a<eos>b", allow_special=True)
    assert tok.eos_id in allowed and tok.decode(allowed) == "a<eos>b" and tok.decode(allowed, skip_special=True) == "ab"


def test_decode_skips_or_writes_special_tokens_and_rejects_unknown_ids(tok):
    ids = [tok.bos_id] + tok.encode("hi") + [tok.eos_id]
    assert tok.decode(ids) == "<bos>hi<eos>" and tok.decode(ids, skip_special=True) == "hi"
    with pytest.raises(ValueError, match="is not in this tokenizer's vocabulary"):
        tok.decode([tok.vocab_size])


def test_batch_encode_decode_and_padding(tok):
    batch = tok.encode_batch(["a", "def add", ""], eos=True)
    assert [b[-1] for b in batch] == [tok.eos_id] * 3 and tok.decode_batch(batch, skip_special=True) == ["a", "def add", ""]
    ids, mask = tok.pad(batch)
    assert ids.shape == mask.shape == (3, max(len(b) for b in batch)) and ids.dtype == np.int64
    assert (ids[mask == 0] == tok.pad_id).all() and [int(m.sum()) for m in mask] == [len(b) for b in batch]
    left, lmask = tok.pad([[5, 6, 7], [8]], length=4, side="left")
    assert left.tolist() == [[tok.pad_id, 5, 6, 7], [tok.pad_id] * 3 + [8]] and lmask.tolist() == [[0, 1, 1, 1], [0, 0, 0, 1]]
    cut, _ = tok.pad([[1, 2, 3, 4, 5]], length=3)
    assert cut.tolist() == [[1, 2, 3]] and tok.pad([[1, 2, 3, 4, 5]], length=3, side="left")[0].tolist() == [[3, 4, 5]]
    with pytest.raises(ValueError, match="no '<pad>' special token"):
        BPETokenizer(10).pad([[1]])
    with pytest.raises(ValueError, match="side must be"):
        tok.pad([[1]], side="middle")


def test_special_tokens_must_be_distinct_non_empty_strings():
    for bad in (["<a>", "<a>"], [""], [3]):
        with pytest.raises(ValueError, match="distinct non-empty strings"):
            BPETokenizer(10, special_tokens=bad)


def test_a_saved_tokenizer_loads_with_identical_ids_and_is_plain_json(tok, tmp_path):
    path = str(tmp_path / "tok.json")
    tok.save(path)
    data = json.load(open(path, encoding="utf-8"))
    assert data["format"] == "saturncube.bpe/1" and data["special_tokens"] == ["<pad>", "<bos>", "<eos>"] and len(data["merges"]) == len(tok.merges)
    loaded = BPETokenizer.load(path)
    assert loaded.vocab_size == tok.vocab_size and loaded.special_ids == tok.special_ids and loaded.merges == tok.merges
    for text in CORPUS + ["unseen café text ✓", ""]:
        assert loaded.encode(text, bos=True, eos=True) == tok.encode(text, bos=True, eos=True)
        assert loaded.decode(loaded.encode(text)) == text                     # the merged tokens' bytes were restored too


def test_loading_something_that_is_not_a_tokenizer_file_is_refused(tmp_path):
    path = tmp_path / "x.json"
    path.write_text(json.dumps({"format": "other/1"}))
    with pytest.raises(ValueError, match="not a SaturnCube BPE tokenizer file"):
        BPETokenizer.load(str(path))


# ------------------------------------------------------------------------------------- BM25 ---
def test_a_bm25_index_saves_and_loads_with_identical_rankings(tmp_path):
    index = BM25Index(k1=1.2, b=0.6).add(["the cat sat on the mat", "dogs bark loudly at night", "a cat and a dog play", "stock markets fell today"])
    path = str(tmp_path / "bm25.json")
    index.save(path)
    loaded = BM25Index.load(path)
    assert (loaded.k1, loaded.b) == (1.2, 0.6) and len(loaded.docs) == 4
    for q in ("cat", "dog night", "markets", "nothing here"):
        assert loaded.search(q, 4) == index.search(q, 4)
    loaded.add("another cat document")
    assert loaded.search("cat", 5)[0][0] in (0, 2, 4) and len(loaded.docs) == 5


def test_an_empty_bm25_index_round_trips_and_a_wrong_file_is_refused(tmp_path):
    path = str(tmp_path / "e.json")
    BM25Index().save(path)
    assert BM25Index.load(path).search("x") == []
    (tmp_path / "bad.json").write_text(json.dumps({"format": "nope"}))
    with pytest.raises(ValueError, match="not a SaturnCube BM25 index file"):
        BM25Index.load(str(tmp_path / "bad.json"))


# ---------------------------------------------------------------------------------- vectors ---
def test_a_vector_store_saves_and_loads_vectors_payloads_and_lsh_tables(tmp_path):
    r = np.random.default_rng(0)
    store = VectorStore(8, lsh_bits=4, n_tables=5, seed=3).add(r.normal(size=(40, 8)), [{"id": i, "name": "n%d" % i} for i in range(40)])
    path = str(tmp_path / "v.npz")
    store.save(path)
    loaded = VectorStore.load(path)
    assert np.array_equal(loaded.V, store.V) and np.array_equal(loaded.planes, store.planes) and loaded.payloads == store.payloads
    assert (loaded.dim, loaded.lsh_bits, loaded.n_tables, loaded.seed) == (8, 4, 5, 3)
    for _ in range(5):
        q = r.normal(size=8)
        assert loaded.search(q, 6) == store.search(q, 6) and loaded.search(q, 6, exact=False) == store.search(q, 6, exact=False)
    loaded.add(r.normal(size=(1, 8)), [{"id": 40}])
    assert len(loaded.V) == 41


def test_a_plain_and_an_empty_vector_store_round_trip(tmp_path):
    plain = VectorStore(4).add(np.eye(4), ["a", "b", "c", "d"])
    plain.save(str(tmp_path / "p.npz"))
    assert VectorStore.load(str(tmp_path / "p.npz")).search([1, 0, 0, 0], 1) == plain.search([1, 0, 0, 0], 1)
    VectorStore(3, lsh_bits=2).save(str(tmp_path / "e.npz"))
    assert len(VectorStore.load(str(tmp_path / "e.npz")).V) == 0


def test_the_vector_store_file_contains_no_pickles_and_unserialisable_payloads_are_refused(tmp_path):
    store = VectorStore(2).add(np.eye(2), [{"ok": 1}, [1, 2]])
    path = str(tmp_path / "v.npz")
    store.save(path)
    with np.load(path, allow_pickle=False) as data:                     # would raise if any array were pickled
        assert set(data.files) == {"V", "planes", "meta", "payloads"}
    with pytest.raises(ValueError, match="payloads must be JSON-serialisable"):
        VectorStore(2).add(np.eye(2), [object(), object()]).save(str(tmp_path / "bad.npz"))
    np.savez(str(tmp_path / "other.npz"), meta=np.array(json.dumps({"format": "x"})), V=np.zeros((0, 2)), planes=np.zeros(0), payloads=np.array("[]"))
    with pytest.raises(ValueError, match="not a SaturnCube vector store file"):
        VectorStore.load(str(tmp_path / "other.npz"))


def test_nothing_new_changes_the_package_level_names():
    assert sc.BPETokenizer is BPETokenizer and sc.BM25Index is BM25Index and sc.VectorStore is VectorStore
