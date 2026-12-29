"""Export a Zipformer checkpoint with integer weights (TZF3) for tinyasr.

usage: [HEAD=eou_head.pt] export_tzf2.py CHECKPOINT TOK_DIR OUT.tzf SCHEME [CHUNK]   (SCHEME as fake_quant.py, e.g. all=4g64,join=8,dec=8,embed=8;
       CHUNK = streaming chunk in 50 Hz frames, default 32 = 640 ms; 16 = 320 ms)
QAT checkpoints (parametrized weights) are read directly: X.parametrizations.weight.original -> X.weight.

Layout (little endian): b"TZF3" (tinyasr 3, 2026-11-19: TZF2 + text settings), the integer config as TZF1
(export_tzf.py), then the text settings: u32 n, n x (u16 name_len, name, u16 len, utf-8 value); the token table as TZF1;
each tensor: u16 name_len, name, u8 kind
(0 f32, 1 integer), u8 ndim, ndim x u32 dims, then for kind 1: u8 bits, u32 group (weights per scale along the flattened
input dimension; = row length for one scale per row), u8 scale type (0 f32, 1 f16); pad to 4; data:
  kind 0: f32 values; kind 1: codes for rows x padded row (rows = dims[0], row = prod(dims[1:]) padded to a multiple of
  group; bits 8: one i8 each; bits 4: two per byte, low nibble first, code + 8), pad to 4, then rows x row/group scales.
"""
import json
import os
import struct
import sys

import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from export_tzf import SKIP, ints  # noqa: E402
from fake_quant import parse, part  # noqa: E402
from v5tok import LANGS, SHARED, SIZE, TOKLANGS, Tokenizer  # noqa: E402


# tinyasr 3 reads every language from the file (it knows none itself): a BCP 47 tag per training code (the client groups
# by the first subtag; a variant without a CLDR name is named by the server string Language<Subtags>, else its subtags, e.g.
# LanguageUzLatinRussian or "Latin, Russian"), and how it is written: the full stop a sentence gets when the model wrote none, what the model's
# « » are shown as, shared-block letters only that language may write, Khmer syllable timing. Unlisted: ".", « ».
TAGS = {"uz": "uz-Latn", "uz_mix": "uz-Latin-Russian", "uz_cyrillic": "uz-Cyrl",
        "ar": "ar", "ar_eg": "ar-EG", "ar_lev": "ar-Levantine", "ar_gulf": "ar-Gulf", "ar_iq": "ar-IQ", "ar_ma": "ar-MA",
        "ar_dz": "ar-DZ", "ar_tn": "ar-TN", "ar_ly": "ar-LY", "ar_sd": "ar-SD", "ar_ye": "ar-YE", "ar_mr": "ar-MR",
        "zh": "zh-Hans", "zh_tw": "zh-Hant",
        "hi": "hi", "hi_deva": "hi-Deva", "mr": "mr", "mr_deva": "mr-Deva", "ur": "ur",
        "pl": "pl", "cs": "cs", "sk": "sk"}
LANG_RULES = {
    "uk": {"own": "ґҐ"},
    "km": {"full_stop": "។", "quotes": "“”", "syllables": 1},
    # Chinese (2026-11-24): TZF6 writing rules (tinyasr 6): one timed unit per character, 。？！ end a sentence, ，、；： trimmed
    "zh": {"full_stop": "。", "quotes": "“”", "units": "char", "ends": "。？！", "trim": "，、；："},
    "zh_tw": {"full_stop": "。", "quotes": "「」", "units": "char", "ends": "。？！", "trim": "，、；："},
    # Hindi + Marathi + Urdu (2026-12-01): TZF6 writing rules: hi/mr use Latin "." & inline English;
    # hi_deva/mr_deva use pure Devanagari "।"; ur uses Perso-Arabic "۔ ؟ !" & inline English ("Urdish")
    "hi":      {"full_stop": ".", "ends": ".?!"},
    "hi_deva": {"full_stop": "।", "ends": "।?!"},
    "mr":      {"full_stop": ".", "ends": ".?!"},
    "mr_deva": {"full_stop": "।", "ends": "।?!"},
    "ur":      {"full_stop": "۔", "ends": "۔؟!"},
    # Polish + Czech + Slovak (2026-12-02): Central European quotes & Latin punctuation
    "pl":      {"full_stop": ".", "quotes": "„”", "ends": ".?!"},
    "cs":      {"full_stop": ".", "quotes": "„“", "ends": ".?!"},
    "sk":      {"full_stop": ".", "quotes": "„“", "ends": ".?!"},
}


def lang_settings(langs, cfg, tok_dir=None):
    """Text settings lang.K = tag (+ lang.K.full_stop / quotes / own); the integer lang.K.syllables goes into cfg.
    tok_dir/own.json {code: letters} adds lang.K.own (Chinese, 2026-11-24: the script-only characters, zh_own.py)."""
    text = {}
    own = json.load(open(f"{tok_dir}/own.json")) if tok_dir and os.path.exists(f"{tok_dir}/own.json") else {}
    for k, l in enumerate(langs):
        text[f"lang.{k}"] = TAGS.get(l, l)
        if l in own:
            text[f"lang.{k}.own"] = own[l]
        for key, v in LANG_RULES.get(l, {}).items():
            if isinstance(v, int):
                cfg[f"lang.{k}.{key}"] = v
            else:
                text[f"lang.{k}.{key}"] = v
    if langs and all(l == "ar" or l.startswith("ar_") for l in langs):
        text["vad_on"] = "0.10"
        text["vad_off"] = "0.06"
    return text


def quant(w, bits, group):
    """As fake_quant.fake_quant: codes and scales (f16 for groups, f32 for one scale per row) that it rounds to."""
    q = 2 ** (bits - 1) - 1
    x = w.reshape(w.shape[0], -1).float()
    n, k = x.shape
    if group:
        x = torch.nn.functional.pad(x, (0, (-k) % group)).reshape(n, -1, group)
        s = (x.abs().amax(-1, keepdim=True) / q).clamp_min(1e-12).half()
        c = (x / s.float()).round().clamp(-q, q).to(torch.int8).reshape(n, -1)
        return c, s.reshape(n, -1), group, 1
    s = (x.abs().amax(-1, keepdim=True) / q).clamp_min(1e-12)
    c = (x / s).round().clamp(-q, q).to(torch.int8)
    return c, s.reshape(n, 1), k, 0


def main(ckpt, tok_dir, out, scheme, chunk=32):
    c = torch.load(ckpt, map_location="cpu", weights_only=False)
    sd = {}
    for k, v in c["model"].items():
        k = k.removeprefix("module.")
        if ".parametrizations." in k:
            if not k.endswith(".parametrizations.weight.original"):
                continue
            k = k.replace(".parametrizations.weight.original", ".weight")
        sd[k] = v
    # DROP_LANGS=ru (2026-11-19): languages left out of the file (the Uzbek model's unused ru block): their output rows,
    # decoder embedding rows, tokens and lang_embed row go; the blocks after them move down
    import json, os
    langs, keep = list(LANGS), None
    drop = [l for l in os.environ.get("DROP_LANGS", "").split(",") if l]
    if drop:
        vocab = SHARED + SIZE * len(LANGS)
        keep = list(range(SHARED)) + [SHARED + k * SIZE + i for k, l in enumerate(LANGS) if l not in drop for i in range(SIZE)]
        rows = torch.tensor(keep)
        for k, v in list(sd.items()):
            if k == "lang_embed.weight":
                sd[k] = v[torch.tensor([i for i, l in enumerate(LANGS) if l not in drop])]
            elif v.dim() >= 1 and v.shape[0] == vocab:
                sd[k] = v[rows]
        langs = [l for l in LANGS if l not in drop]
    # ALIAS layout (2026-11-20, Arabic: 12 codes share one token block via V5_TOK_ALIAS): tinyasr 3 gives language k the
    # shared ids + block 0 + block k and needs shared + n x size ids. The one real block stays block 0 (every code gets it);
    # blocks 1..n-1 are DEAD: zero weights, joiner bias -1e4 (never emitted, no probability mass), '<unused>' pieces. So each
    # code decodes over shared + its block exactly as in training, no library change; zero rows cost ~nothing gzipped.
    dead = 0
    if keep is None and len(TOKLANGS) == 1 and len(langs) > 1:
        old, dead = SHARED + SIZE, SIZE * (len(langs) - 1)
        for k, v in list(sd.items()):
            if v.dim() >= 1 and v.shape[0] == old:
                pad = torch.zeros((dead,) + tuple(v.shape[1:]), dtype=v.dtype)
                if k == "joiner.output_linear.bias":
                    pad -= 1.0e4
                sd[k] = torch.cat([v, pad])
    cfg = {"shared": SHARED, "lang_size": SIZE, "n_langs": len(langs), "vocab": SHARED + SIZE * len(langs),
           "pos_dim": int(c["pos_dim"]), "decoder_dim": int(c["decoder_dim"]), "joiner_dim": int(c["joiner_dim"]),
           "context": int(c["context_size"]), "blank": int(c["blank_id"]), "left_context": 128, "chunk": int(chunk)}
    for k in ("num_encoder_layers", "downsampling_factor", "feedforward_dim", "num_heads", "encoder_dim",
              "query_head_dim", "value_head_dim", "pos_head_dim", "cnn_module_kernel"):
        v = ints(c[k])
        if len(v) == 1:
            v = v * len(ints(c["encoder_dim"]))
        for i, x in enumerate(v):
            cfg[f"{k}.{i}"] = x
    cfg["n_stacks"] = len(ints(c["encoder_dim"]))
    text = lang_settings(langs, cfg, tok_dir)
    sch = parse(scheme)
    tensors = {k: v.float().contiguous() for k, v in sd.items() if not k.startswith(SKIP) and v.is_floating_point()}
    if os.environ.get("HEAD"):  # end-of-turn head (eou_head.py), stored as eou_head.*; its "pos" table stays f32
        for k, v in torch.load(os.environ["HEAD"], map_location="cpu").items():
            tensors["eou_head." + k] = v.float().contiguous()
    tok = Tokenizer(tok_dir)
    nbytes = {"f32": 0, "codes": 0, "scales": 0}
    with open(out, "wb") as f:
        # TZF4 (tinyasr 4, 2026-11-20): per-language decoder vector; TZF6 (tinyasr 6, 2026-11-24): writing rules lang.K.units /
        # ends / trim (Chinese), which tinyasr 5 would ignore
        vad7 = "vad_on" in text or "vad_off" in text
        rules6 = any(k.split(".")[-1] in ("units", "ends", "trim") for k in text)
        f.write(b"TZF7" if vad7 else b"TZF6" if rules6 else b"TZF4" if "lang_dec.weight" in tensors else b"TZF3")
        f.write(struct.pack("<I", len(cfg)))
        for k, v in cfg.items():
            b = k.encode()
            f.write(struct.pack("<H", len(b)) + b + struct.pack("<i", v))
        f.write(struct.pack("<I", len(text)))
        for k, v in text.items():
            b, t = k.encode(), v.encode()
            f.write(struct.pack("<H", len(b)) + b + struct.pack("<H", len(t)) + t)
        f.write(struct.pack("<I", len(tensors)))
        for k, v in tensors.items():
            b = k.encode()
            integer = v.dim() >= 2 and not k.endswith(".pos")  # quantize every shipped 2-D+ parameter
            f.write(struct.pack("<H", len(b)) + b + struct.pack("<BB", int(integer), v.dim()))
            f.write(struct.pack(f"<{v.dim()}I", *v.shape))
            if not integer:
                f.write(b"\0" * (-f.tell() % 4))
                f.write(v.numpy().tobytes())
                nbytes["f32"] += 4 * v.numel()
                continue
            bits, group = sch.get(part(k), sch.get("rest", sch.get("all", (8, 0))))
            codes, scales, g, st = quant(v, bits, group)
            f.write(struct.pack("<BIB", bits, g, st))
            f.write(b"\0" * (-f.tell() % 4))
            cb = codes.numpy().ravel()
            if bits == 4:
                u = (cb.astype("int16") + 8).astype("uint8")
                if len(u) % 2:
                    u = __import__("numpy").append(u, 0)
                data = (u[0::2] | (u[1::2] << 4)).astype("uint8").tobytes()
            else:
                data = cb.astype("int8").tobytes()
            f.write(data)
            f.write(b"\0" * (-f.tell() % 4))
            sb = scales.numpy().astype("float16" if st else "float32").tobytes()
            f.write(sb)
            nbytes["codes"] += len(data); nbytes["scales"] += len(sb)
        pieces = (tok.pieces if keep is None else [tok.pieces[i] for i in keep]) + ["<unused>"] * dead
        f.write(struct.pack("<I", len(pieces)))
        for p in pieces:
            b = p.encode()
            f.write(struct.pack("<H", len(b)) + b)
    print(out, len(tensors), "tensors;", {k: f"{v / 2 ** 20:.1f} MiB" for k, v in nbytes.items()}, "chunk", chunk)


if __name__ == "__main__":
    main(*sys.argv[1:5], *(int(x) for x in sys.argv[5:6]))
