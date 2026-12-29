"""v5 vocabulary: one shared block (blank, specials, word boundary, punctuation) followed by one SentencePiece range
per language. Every language's tokenizer is trained with the punctuation as user-defined symbols, so punctuation
always comes out as its own piece and maps to the same shared id in every language. In ru/uk text, Latin-script
words take English pieces (code-switched names and terms: "ChatGPT", "YouTube").

v5.6 (2026-11-08): id 12 (the old '"') is <eou>, the end-of-utterance marker (labels end with '"' where the speaker
finished); quotes are two shared ids: 13 «, 14 » (opening / closing, any quote style in the labels); symbols no
SentencePiece model has (they were <unk>, so "20%" came out as "20"): 15 %, 16 $, 17 &, 18 +, 19 /, 20 №.

Global ids: 0 <blk>, 1 <sos/eos>, 2 <unk>, 3 "▁", then PUNCT, then reserved up to SHARED; language l (in LANGS order)
owns [SHARED + i*SIZE, SHARED + (i+1)*SIZE). Pieces of a language's model that are shared symbols are never used
from its range.
"""
import os, re

import sentencepiece as spm

PUNCT = [",", ".", "?", "!", ":", "…", "—", "-", '"']
SPECIAL = ["<blk>", "<sos/eos>", "<unk>", "▁"] + PUNCT
SHARED = 32
EOU, QOPEN, QCLOSE = 12, 13, 14
SYM = {"«": QOPEN, "»": QCLOSE, "%": 15, "$": 16, "&": 17, "+": 18, "/": 19, "№": 20, "€": 21, "£": 22}  # € £: v5.9
_RUNS = re.compile(r"[A-Za-z]+|[^A-Za-z]+")  # Latin runs vs the rest, inside one word
MIXED_SPLIT = os.environ.get("V5_MIXED_SPLIT", "1") == "1"  # 0: the old behaviour (mixed words -> <unk>)
_QMARK = re.compile('[«»"%$&+/№€£]')
SIZE = int(os.environ.get("V5_TOK_SIZE", 1024))  # per-language block; Chinese 7168 (2026-11-23)
LANGS = os.environ.get("V5_LANGS", "en,ru,uk").split(",")  # append new languages at the end; never reorder
ALIAS = dict(x.split(":") for x in os.environ.get("V5_TOK_ALIAS", "").split(",") if x)  # code -> code whose pieces it uses (2026-11-19)
BASE = lambda l: ALIAS.get(l, l)
TOKLANGS = list(dict.fromkeys(BASE(l) for l in LANGS))  # one token block per distinct base, in LANGS order
_FRENCH = re.compile(r"[àâçéèêëîïôûùüÿœæÀÂÇÉÈÊËÎÏÔÛÙÜŸŒÆ]")
OWN_PIECES = set(x for x in os.environ.get("V5_OWN_PIECES", "").split(",") if x)  # bases whose block covers Latin too (Arabic-only model, 2026-11-19)
LATIN_LANGS = {"en", "uz", "es", "it", "pt", "uz_mix"}  # their own pieces for every word (uz_mix: Uzbek mixed form, its pieces cover Latin and Cyrillic; 2026-11-16)
_LATIN, _NONLATIN = re.compile(r"[A-Za-z]"), re.compile(r"[^\W\dA-Za-z_]")
_SCRIPT_PUNCT = re.compile("[،؛؟٪٫]")  # Arabic-script punctuation (، ؛ ؟ ٪ ٫): glued to a Latin word (ChatGPT،) it needs the fa pieces (2026-11-16)


class Tokenizer:
    def __init__(self, d):
        base_sp = {b: spm.SentencePieceProcessor(model_file=f"{d}/{b}/tokenizer.model") for b in TOKLANGS}
        self.sp = {l: base_sp[BASE(l)] for l in LANGS}
        self.shared = {p: i for i, p in enumerate(SPECIAL)}
        self.vocab_size = SHARED + SIZE * len(TOKLANGS)
        self.pieces = list(SPECIAL) + [f"<reserved{i}>" for i in range(len(SPECIAL), SHARED)]
        for ch, gid in SYM.items():
            self.pieces[gid] = ch
        self.local = {}  # (lang, local id) -> global id
        for k, l in enumerate(TOKLANGS):
            sp = self.sp[l]
            assert sp.get_piece_size() == SIZE, (l, sp.get_piece_size())
            for i in range(SIZE):
                p = sp.id_to_piece(i)
                g = self.shared.get(p, SHARED + k * SIZE + i)
                if sp.is_unknown(i) or sp.is_control(i):
                    g = self.shared["<unk>"] if sp.is_unknown(i) else g
                self.local[(l, i)] = g
                self.pieces.append(p if p not in self.shared else f"<dup:{l}:{p}>")
        for l in LANGS:  # alias codes: the base's global ids
            if l != BASE(l):
                for i in range(SIZE):
                    self.local[(l, i)] = self.local[(BASE(l), i)]

        # extra merges on top of SentencePiece (tok_dir/extra.json, 2026-11-08): {"merges": [[lang, a, b, piece, id]]} turns the
        # pair of pieces a b into one reserved shared id (13..31); used for Ukrainian ґ, which the uk BPE has only as a lone,
        # very rare piece ("▁ ґ а нок" vs "▁га нок"). extra_lang: id -> the only language allowed to emit it.
        self.merges, self.extra_lang = {}, {}
        ex = f"{d}/extra.json"
        if os.path.exists(ex):
            import json
            for lang, a, b, piece, gid in json.load(open(ex))["merges"]:
                if lang not in LANGS:
                    continue
                k = LANGS.index(lang)
                gl = lambda q: self.shared[q] if q in self.shared else self.extra_ids[q] if q in getattr(self, "extra_ids", {}) else \
                    self.local[(lang, self.sp[lang].piece_to_id(q))]
                self.merges.setdefault(lang, []).append((gl(a), gl(b), gid))
                self.pieces[gid] = piece
                self.extra_lang[gid] = lang
                self.extra_ids = {**getattr(self, "extra_ids", {}), piece: gid}

    def range(self, lang):
        k = TOKLANGS.index(BASE(lang))
        return SHARED + k * SIZE, SHARED + (k + 1) * SIZE

    def _enc(self, text, lang):
        _drop = float(os.environ.get("V5_BPE_DROPOUT", "0"))
        _sp_ids = self.sp[lang].encode(text, enable_sampling=True, alpha=_drop, nbest_size=-1) if _drop > 0 else self.sp[lang].encode(text)
        ids = [self.local[(lang, i)] for i in _sp_ids]
        for x, y, gid in self.merges.get(lang, ()):  # in order: later merges build on earlier ones
            out, i = [], 0
            while i < len(ids):
                if i + 1 < len(ids) and ids[i] == x and ids[i + 1] == y:
                    out.append(gid); i += 2
                else:
                    out.append(ids[i]); i += 1
            ids = out
        return ids

    def encode(self, text, lang):
        # « » and the symbols are encoded as '"' (a user-defined symbol of every SentencePiece model, so spacing comes out
        # right), then each '"' id takes, in order, the mark it stands for: « -> 13, » -> 14, % -> 15 ..., '"' -> 12 (<eou>)
        marks = _QMARK.findall(text)
        if any(m != '"' for m in marks):
            ids = self._encode(_QMARK.sub('"', text), lang)
            if ids.count(SPECIAL.index('"')) == len(marks):
                it = iter(SYM.get(m, EOU) for m in marks)
                return [next(it) if i == SPECIAL.index('"') else i for i in ids]
            return [i for i in ids if i != SPECIAL.index('"')] + ([EOU] if text.rstrip().endswith('"') else [])
        return self._encode(text, lang)

    def _encode(self, text, lang):
        if lang in LATIN_LANGS or BASE(lang) in OWN_PIECES or not _LATIN.search(text):
            return self._enc(text, lang)
        ids, run, cur = [], [], None
        for w in text.split(" "):
            if MIXED_SPLIT and _LATIN.search(w) and (_NONLATIN.search(w) or _SCRIPT_PUNCT.search(w)):  # two scripts ("IT-отдел", "ChatGPT،")
                if run:
                    ids += self._enc(" ".join(run), cur); run = []
                ids += self._mixed(w, lang); cur = None
                continue
            l = ("fr" if "fr" in LANGS and _FRENCH.search(w) else "en") if _LATIN.search(w) and not _NONLATIN.search(w) else lang
            if run and l != cur:
                ids += self._enc(" ".join(run), cur)
                run = []
            cur = l
            run.append(w)
        return ids + (self._enc(" ".join(run), cur) if run else [])

    def _mixed(self, w, lang):
        """A word mixing Latin and the language's script (IT-отдел, Telegram-каналы, Dreamcast'а, testів): the language's
        SentencePiece has no Latin pieces, so the whole word was <unk>. Each script run is encoded by its own model (Latin by
        en) and every run after the first loses its word-start mark, so decoding gives the word back unchanged (2026-11-15)."""
        out = []
        for k, m in enumerate(_RUNS.finditer(w)):
            seg = m.group(0)
            l = "en" if _LATIN.search(seg) else lang
            sp = self.sp[l]
            ps = sp.encode(seg, out_type=str)
            if k > 0 and ps:
                if ps[0] == "\u2581":
                    ps = ps[1:]
                elif ps[0].startswith("\u2581"):
                    rest = ps[0][1:]
                    ps = ([rest] if sp.piece_to_id(rest) != sp.unk_id() else list(rest)) + ps[1:]
            for p in ps:
                out.append(self.shared[p] if p in self.shared else self.local[(l, sp.piece_to_id(p))])
        return out

    def decode(self, ids):
        return "".join(self.pieces[i] for i in ids if i >= 3 or i == 3).replace("▁", " ").strip()
