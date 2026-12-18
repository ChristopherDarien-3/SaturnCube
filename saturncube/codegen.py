"""Code representation and generation. Grammar-based generation (random or guided),
template / sketch filling, and a byte-level BPE tokenizer for token-level models."""
from __future__ import annotations

import itertools
import json
import re
from collections import Counter

import numpy as np

from .base import register
from .pycode import ExecutionError, check_python, run_py
from .symbolic import ParseError, StepLimitExceeded

_NT = re.compile(r"<\w+>")


@register("grammar_generator", family="codegen")
class GrammarGenerator:
    """Generate programs by choosing grammar productions. A grammar maps '<nonterminal>' to productions;
    a production is a list of pieces (nonterminals like '<expr>' or literal text), optionally given as
    (weight, pieces). Because only valid productions are ever chosen, the output is syntactically valid
    by construction. Pass `chooser(nonterminal, productions, depth) -> index` to steer generation
    (neural-guided or search-guided generation)."""

    def __init__(self, grammar, start="<func>"):
        self.start, self.g = start, {}
        for nt, prods in grammar.items():
            norm = []
            for p in prods:
                w, pieces = p if isinstance(p, tuple) else (1, p)
                norm.append((w, [pieces] if isinstance(pieces, str) else list(pieces)))
            self.g[nt] = norm
        self.min_depth = {nt: float("inf") for nt in self.g}
        for _ in range(len(self.g) + 1):  # shortest derivation depth of each nonterminal
            for nt, prods in self.g.items():
                for _, pieces in prods:
                    d = 1 + max([self.min_depth[s] for s in pieces if _NT.fullmatch(s)] + [0])
                    self.min_depth[nt] = min(self.min_depth[nt], d)

    def _pd(self, pieces):
        return 1 + max([self.min_depth[s] for s in pieces if _NT.fullmatch(s)] + [0])

    def generate(self, rng=None, max_depth=6, chooser=None):
        rng = rng or np.random.default_rng()

        def expand(sym, depth):
            if not _NT.fullmatch(sym):
                return sym
            prods = self.g[sym]
            if depth >= max_depth:  # force the shortest derivations so generation terminates
                best = min(self._pd(p) for _, p in prods)
                prods = [(w, p) for w, p in prods if self._pd(p) == best]
            if chooser is not None:
                idx = chooser(sym, [p for _, p in prods], depth)
            else:
                w = np.array([x[0] for x in prods], dtype=float)
                idx = int(rng.choice(len(prods), p=w / w.sum()))
            return "".join(expand(s, depth + 1) for s in prods[idx][1])

        return expand(self.start, 0)


PY_GRAMMAR = {
    "<func>": [["def f(x, y):\n    t = ", "<init>", "\n", "<stmts>", "    return ", "<expr>", "\n"]],
    "<init>": [(2, ["<iatom>"]), ["(", "<iatom>", " + ", "<iatom>", ")"], ["(", "<iatom>", " * ", "<iatom>", ")"]],
    "<iatom>": [["x"], ["y"], ["0"], ["1"], ["2"], ["3"]],
    "<stmts>": [(1, [""]), (2, ["<stmt>", "<stmts>"])],
    "<stmt>": [["    t = ", "<expr>", "\n"],
               ["    if ", "<cond>", ":\n        t = ", "<expr>", "\n"],
               ["    if ", "<cond>", ":\n        t = ", "<expr>", "\n    else:\n        t = ", "<expr>", "\n"],
               ["    for i in range(", "<small>", "):\n        t = t + ", "<expr>", "\n"]],
    "<cond>": [["<expr>", " < ", "<expr>"], ["<expr>", " == ", "<expr>"], ["(", "<cond>", " and ", "<cond>", ")"]],
    "<expr>": [(3, ["<atom>"]), (2, ["(", "<expr>", " + ", "<expr>", ")"]), (1, ["(", "<expr>", " - ", "<expr>", ")"]),
               (1, ["(", "<expr>", " * ", "<expr>", ")"]), (1, ["(", "<expr>", " if ", "<cond>", " else ", "<expr>", ")"])],
    "<atom>": [["x"], ["y"], ["t"], ["0"], ["1"], ["2"], ["3"]],
    "<small>": [["2"], ["3"], ["4"]],
}


# ------------------------------------------------------------------ templates / sketches ---
TEMPLATES = {
    "loop_sum": "def f(n):\n    acc = {{init}}\n    for i in range(n):\n        acc = acc + {{term}}\n    return acc\n",
    "clamp": "def f(x):\n    if x < {{lo}}:\n        return {{lo}}\n    if x > {{hi}}:\n        return {{hi}}\n    return x\n",
    "select": "def f(x, y):\n    if {{cond}}:\n        return {{then}}\n    return {{other}}\n",
}
_SLOT = re.compile(r"\{\{(\w+)\}\}")


@register("template_filler", family="codegen")
class TemplateFiller:
    """Slot-based code construction: a template with {{slots}} is completed from candidate fragments.
    Every filled program is parsed, so structurally invalid fragments are rejected."""

    def __init__(self, template):
        self.template = TEMPLATES.get(template, template)
        self.slots = list(dict.fromkeys(_SLOT.findall(self.template)))

    def fill(self, **values):
        missing = set(self.slots) - set(values)
        if missing:
            raise KeyError(f"missing slots: {sorted(missing)}")
        src = _SLOT.sub(lambda m: str(values[m.group(1)]), self.template)
        check_python(src)
        return src

    def enumerate(self, candidates):
        """All valid completions from candidates: {slot: [fragment, ...]}."""
        for combo in itertools.product(*(candidates[s] for s in self.slots)):
            try:
                yield self.fill(**dict(zip(self.slots, combo)))
            except ParseError:
                continue

    def sketch_synthesize(self, candidates, examples, function="f", limit=100_000):
        """First completion that reproduces every (args, output) example (program sketching)."""
        for n, src in enumerate(self.enumerate(candidates)):
            if n >= limit:
                break
            try:
                if all(run_py(src, function, *a) == out for a, out in examples):
                    return src
            except (ExecutionError, StepLimitExceeded):
                continue
        return None


# ------------------------------------------------------------------------------- BPE ---
_PRE = re.compile(r"[A-Za-z_]\w*|\d+|\s+|[^\w\s]|\w+")


@register("bpe_tokenizer", family="codegen")
class BPETokenizer:
    """Byte-level byte-pair-encoding tokenizer with code-aware pre-splitting (identifiers, numbers,
    whitespace, punctuation). Any text round-trips exactly because every byte is in the base vocabulary.

    special_tokens (for example ["<pad>", "<bos>", "<eos>"]) get ids after all the merges: 256 + len(merges) + position, so train()
    before reading the ids. encode(..., bos=True, eos=True) adds them; the text itself is always encoded as plain text, so a "<eos>" typed
    in the text is NOT turned into the special token unless you pass allow_special=True. save()/load() use JSON (no pickle)."""

    FORMAT = "saturncube.bpe/1"

    def __init__(self, num_merges=200, special_tokens=()):
        special_tokens = list(special_tokens)
        if len(set(special_tokens)) != len(special_tokens) or any(not isinstance(t, str) or not t for t in special_tokens):
            raise ValueError("special_tokens must be distinct non-empty strings")
        self.num_merges, self.merges, self.ranks, self.special_tokens = num_merges, [], {}, special_tokens
        self.vocab = {i: bytes([i]) for i in range(256)}

    # ---- vocabulary ----------------------------------------------------------------
    @property
    def special_ids(self):
        """{token: id}; the ids follow the merges, so they change if the tokenizer is trained further."""
        return {t: 256 + len(self.merges) + i for i, t in enumerate(self.special_tokens)}

    @property
    def vocab_size(self):
        """Number of ids: 256 bytes + merges + special tokens (use this as the model's vocab_size)."""
        return 256 + len(self.merges) + len(self.special_tokens)

    def _special(self, *names):
        for name in names:
            if name in self.special_tokens:
                return self.special_ids[name]
        return None

    pad_id = property(lambda self: self._special("<pad>"), doc="id of '<pad>' if it is a special token, else None")
    bos_id = property(lambda self: self._special("<bos>", "<s>"), doc="id of '<bos>' (or '<s>') if configured, else None")
    eos_id = property(lambda self: self._special("<eos>", "</s>"), doc="id of '<eos>' (or '</eos>') if configured, else None")

    def train(self, corpus):
        words = Counter()
        for text in corpus:
            for w in _PRE.findall(text):
                words[tuple(w.encode())] += 1
        for _ in range(self.num_merges):
            pairs = Counter()
            for w, c in words.items():
                for a, b in zip(w, w[1:]):
                    pairs[(a, b)] += c
            if not pairs:
                break
            (a, b), cnt = pairs.most_common(1)[0]
            if cnt < 2:
                break
            new = 256 + len(self.merges)
            self.merges.append((a, b)); self.ranks[(a, b)] = new; self.vocab[new] = self.vocab[a] + self.vocab[b]
            merged = Counter()
            for w, c in words.items():
                out, i = [], 0
                while i < len(w):
                    if i + 1 < len(w) and (w[i], w[i + 1]) == (a, b):
                        out.append(new); i += 2
                    else:
                        out.append(w[i]); i += 1
                merged[tuple(out)] += c
            words = merged
        return self

    def _encode_word(self, w):
        ids = list(w.encode())
        while len(ids) > 1:
            cands = [(self.ranks[p], i) for i, p in enumerate(zip(ids, ids[1:])) if p in self.ranks]
            if not cands:
                break
            r, i = min(cands)
            ids[i:i + 2] = [r]
        return ids

    def _encode_plain(self, text):
        return [t for w in _PRE.findall(text) for t in self._encode_word(w)]

    def encode(self, text, bos=False, eos=False, allow_special=False):
        """Token ids for `text`. bos / eos add the beginning / end special token (they must be configured). With allow_special=True,
        special-token strings that appear in the text are encoded as their special ids."""
        for flag, name, ident in ((bos, "bos", self.bos_id), (eos, "eos", self.eos_id)):
            if flag and ident is None:
                raise ValueError("this tokenizer has no %s special token: create it with special_tokens=['<%s>', ...]" % (name, name))
        if allow_special and self.special_tokens:
            ids = []
            ours = self.special_ids
            for piece in re.split("(%s)" % "|".join(re.escape(t) for t in sorted(self.special_tokens, key=len, reverse=True)), text):
                ids += [ours[piece]] if piece in ours else self._encode_plain(piece)
        else:
            ids = self._encode_plain(text)
        return ([self.bos_id] if bos else []) + ids + ([self.eos_id] if eos else [])

    def decode(self, ids, skip_special=False):
        """Text for `ids`. Special tokens are written as their strings, or dropped with skip_special=True."""
        by_id = {i: t for t, i in self.special_ids.items()}
        out = bytearray()
        for i in ids:
            i = int(i)
            if i in by_id:
                if not skip_special:
                    out += by_id[i].encode("utf-8")
            elif i in self.vocab:
                out += self.vocab[i]
            else:
                raise ValueError("id %d is not in this tokenizer's vocabulary (vocab_size=%d)" % (i, self.vocab_size))
        return bytes(out).decode("utf-8", errors="replace")

    def encode_batch(self, texts, bos=False, eos=False, allow_special=False):
        """A list of id lists, one per text."""
        return [self.encode(t, bos=bos, eos=eos, allow_special=allow_special) for t in texts]

    def decode_batch(self, batch, skip_special=False):
        return [self.decode(ids, skip_special=skip_special) for ids in batch]

    def pad(self, batch, length=None, side="right"):
        """Pad id lists to one length with the '<pad>' token. Returns (ids, mask): int64 arrays (n, length) where mask is 1 on real tokens.
        length=None pads to the longest; longer sequences are cut (keeping the start when side='right', the end when side='left')."""
        if self.pad_id is None:
            raise ValueError("this tokenizer has no '<pad>' special token: create it with special_tokens=['<pad>', ...]")
        if side not in ("right", "left"):
            raise ValueError("side must be 'right' or 'left'")
        length = max((len(b) for b in batch), default=0) if length is None else length
        ids = np.full((len(batch), length), self.pad_id, dtype=np.int64)
        mask = np.zeros((len(batch), length), dtype=np.int64)
        for r, seq in enumerate(batch):
            seq = list(seq)[:length] if side == "right" else list(seq)[-length:] if length else []
            if side == "right":
                ids[r, :len(seq)], mask[r, :len(seq)] = seq, 1
            elif seq:
                ids[r, length - len(seq):], mask[r, length - len(seq):] = seq, 1
        return ids, mask

    # ---- persistence ---------------------------------------------------------------
    def to_dict(self):
        return {"format": self.FORMAT, "num_merges": self.num_merges, "merges": [list(m) for m in self.merges], "special_tokens": list(self.special_tokens)}

    @classmethod
    def from_dict(cls, data):
        if data.get("format") != cls.FORMAT:
            raise ValueError("not a SaturnCube BPE tokenizer file (format %r, expected %r)" % (data.get("format"), cls.FORMAT))
        tok = cls(num_merges=data["num_merges"], special_tokens=data.get("special_tokens", []))
        for a, b in data["merges"]:
            new = 256 + len(tok.merges)
            tok.merges.append((a, b))
            tok.ranks[(a, b)] = new
            tok.vocab[new] = tok.vocab[a] + tok.vocab[b]
        return tok

    def save(self, path):
        """Write the tokenizer as JSON (merges and special tokens). Loading it back gives identical encodings."""
        with open(path, "w", encoding="utf-8") as fh:
            json.dump(self.to_dict(), fh)

    @classmethod
    def load(cls, path):
        with open(path, encoding="utf-8") as fh:
            return cls.from_dict(json.load(fh))
