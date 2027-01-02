#!/usr/bin/env python3
"""Export a Zapformer v10 checkpoint (.pt or .safetensors) to TZF7 format."""
import argparse
import importlib
import json
import os
import struct
import sys
from pathlib import Path

import numpy as np

TRAIN_DIR = Path(__file__).resolve().parent
SUPPORT_DIR = TRAIN_DIR / "support"
for p in (str(TRAIN_DIR), str(SUPPORT_DIR)):
    if p not in sys.path:
        sys.path.insert(0, p)

from model_io import load_model_state  # noqa: E402


def load_pieces(tok_dir: str, langs: list[str], tok_size: int, own_pieces: str, tok_alias: str):
    os.environ["V5_LANGS"] = ",".join(langs)
    os.environ["V5_TOK_DIR"] = tok_dir
    os.environ["V5_OWN_PIECES"] = own_pieces
    os.environ["V5_TOK_ALIAS"] = tok_alias
    os.environ["V5_TOK_SIZE"] = str(tok_size)
    import v5tok
    importlib.reload(v5tok)
    return list(v5tok.Tokenizer(tok_dir).pieces)


def quant_row(arr: np.ndarray, bits: int, group: int):
    rows = arr.shape[0]
    k = arr.size // rows
    w = arr.reshape(rows, k).astype(np.float32)
    row_pad = ((k + group - 1) // group) * group
    if row_pad > k:
        w = np.pad(w, ((0, 0), (0, row_pad - k)))
    g = w.reshape(rows, row_pad // group, group)
    qmax = 7.0 if bits == 4 else 127.0
    mx = np.max(np.abs(g), axis=2, keepdims=True)
    sc = np.where(mx > 0, mx / qmax, 1.0).astype(np.float32)
    q = np.clip(np.rint(g / sc), -qmax, qmax).astype(np.int8)
    cb = q.reshape(-1)
    if bits == 4:
        u = (cb.astype(np.int16) + 8).astype(np.uint8)
        if len(u) % 2:
            u = np.append(u, np.uint8(8))
        q_bytes = (u[0::2] | (u[1::2] << 4)).astype(np.uint8).tobytes()
    else:
        q_bytes = cb.tobytes()
    return q_bytes, sc.reshape(-1).astype(np.float16).tobytes()


def write_str(buf: bytearray, s: str):
    b = s.encode("utf-8")
    buf += struct.pack("<H", len(b)) + b


def align4(buf: bytearray):
    rem = len(buf) & 3
    if rem:
        buf += b"\x00" * (4 - rem)


def export_zap(
    ckpt_path: str,
    tok_dir: str,
    out_path: str,
    langs: list[str],
    tok_size: int = 1024,
    own_pieces: str = "",
    tok_alias: str = "",
    use_int8: bool = True,
    use_int4: bool = False,
):
    sd = load_model_state(ckpt_path)
    pieces = load_pieces(tok_dir, langs, tok_size, own_pieces, tok_alias)

    ns = 0
    while f"encoder.encoders.{ns}.proj.weight" in sd:
        ns += 1
    assert ns > 0, "Not a Zapformer checkpoint"

    d0 = int(sd["encoder_embed.out.weight"].shape[0])
    enc_dim = int(sd["joiner.encoder_proj.weight"].shape[1])
    out_ds = enc_dim // d0

    cfg = {
        "arch": 1,
        "n_stacks": ns,
        "output_downsampling_factor": out_ds,
        "left_context": 128,
        "chunk": 16,
        "context": int(sd["decoder.conv.weight"].shape[-1]) + (
            int(sd["decoder.conv2_dw.weight"].shape[-1]) - 1 if "decoder.conv2_dw.weight" in sd else 0
        ),
        "dec_conv2_k": int(sd["decoder.conv2_dw.weight"].shape[-1]) if "decoder.conv2_dw.weight" in sd else 0,
        "n_langs": len(langs),
        "shared": 32,
        "lang_size": tok_size,
        "first_block_all": 0,
    }

    for s in range(ns):
        base = f"encoder.encoders.{s}"
        pw = sd[f"{base}.proj.weight"]
        dim, full_dim = int(pw.shape[0]), int(pw.shape[1])
        ds = full_dim // d0
        nl = int(sd[f"{base}.residual_scales"].shape[0]) - 1
        l0 = f"{base}.layers.0"
        rel_w = sd[f"{l0}.self_attn.rel_pos.weight"]
        heads, pd = int(rel_w.shape[0]), int(rel_w.shape[1])
        qkp_out = int(sd[f"{l0}.self_attn.qkp_in_proj.weight"].shape[0])
        qd = (qkp_out - heads * pd) // (2 * heads)
        vg_out = int(sd[f"{l0}.self_attn.vg_in_proj.weight"].shape[0])
        vd = vg_out // (3 * heads)
        ck_key = f"{l0}.conv_module.depthwise_conv.weight"
        kernel = int(sd[ck_key].shape[-1]) if ck_key in sd else 0
        cfg[f"encoder_dim.{s}"] = dim
        cfg[f"num_encoder_layers.{s}"] = nl
        cfg[f"downsampling_factor.{s}"] = ds
        cfg[f"num_heads.{s}"] = heads
        cfg[f"query_head_dim.{s}"] = qd
        cfg[f"value_head_dim.{s}"] = vd
        cfg[f"pos_head_dim.{s}"] = pd
        cfg[f"cnn_module_kernel.{s}"] = kernel

    text = {"arch": "zapformer"}
    for k, code in enumerate(langs):
        text[f"lang.{k}"] = code
    own_p = os.path.join(tok_dir, "own.json")
    if os.path.exists(own_p):
        own = json.load(open(own_p, encoding="utf-8"))
        for k, code in enumerate(langs):
            if own.get(code):
                text[f"lang.{k}.own"] = own[code]

    keep = {}
    for k, v in sd.items():
        if k.startswith(("simple_am_proj.", "simple_lm_proj.", "ctc_output.")):
            continue
        arr = v.detach().float().cpu().numpy()
        if arr.ndim == 0:
            arr = arr.reshape(1)
        if k.endswith(".proj.weight") and k.startswith("encoder.encoders."):
            arr = arr * ((arr.shape[1] ** -0.5) / 0.3)
        keep[k] = arr

    buf = bytearray(b"TZF7")
    buf += struct.pack("<I", len(cfg))
    for k, v in cfg.items():
        write_str(buf, k)
        buf += struct.pack("<i", int(v))

    buf += struct.pack("<I", len(text))
    for k, v in text.items():
        write_str(buf, k)
        write_str(buf, v)

    buf += struct.pack("<I", len(keep))
    for k, arr in keep.items():
        write_str(buf, k)
        quant = (
            (use_int8 or use_int4)
            and arr.ndim == 2
            and k.endswith(".weight")
            and ".proj.weight" not in k
            and "rel_pos.weight" not in k
            and arr.shape[1] % 16 == 0
            and arr.shape[0] >= 64
        )
        if not quant:
            buf += struct.pack("<BB", 0, arr.ndim)
            for d in arr.shape:
                buf += struct.pack("<I", d)
            align4(buf)
            buf += arr.astype("<f4").tobytes()
        else:
            is_hi = k.startswith(("decoder.", "joiner.", "encoder_embed.", "lang_"))
            bits = 8 if (not use_int4 or is_hi or arr.shape[1] % 64 != 0) else 4
            group = (
                arr.shape[1]
                if k in ("decoder.embedding.weight", "joiner.output_linear.weight", "encoder_embed.out.weight")
                else 64
            )
            if arr.shape[1] % group != 0:
                group = arr.shape[1]
            q_bytes, s_bytes = quant_row(arr, bits, group)
            buf += struct.pack("<BB", 1, arr.ndim)
            for d in arr.shape:
                buf += struct.pack("<I", d)
            buf += struct.pack("<BIB", bits, group, 1)
            align4(buf)
            buf += q_bytes
            align4(buf)
            buf += s_bytes

    buf += struct.pack("<I", len(pieces))
    for p in pieces:
        write_str(buf, p)

    os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
    with open(out_path, "wb") as f:
        f.write(buf)
    print(f"Exported {out_path}: {len(buf)/1e6:.2f} MB ({len(keep)} tensors, int4={use_int4}, int8={use_int8})", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("ckpt", help="Path to .pt or .safetensors checkpoint")
    ap.add_argument("tok_dir", help="Tokenizer directory")
    ap.add_argument("out", help="Output .tzf path")
    ap.add_argument("--langs", default=os.environ.get("V5_LANGS", os.environ.get("MODEL_LANGS", "")),
                    help="Comma-separated language codes in training order")
    ap.add_argument("--tok-size", type=int, default=int(os.environ.get("V5_TOK_SIZE", "1024")))
    ap.add_argument("--own-pieces", default=os.environ.get("V5_OWN_PIECES", ""))
    ap.add_argument("--tok-alias", default=os.environ.get("V5_TOK_ALIAS", ""))
    ap.add_argument("--int8", type=int, default=1)
    ap.add_argument("--int4", type=int, default=0)
    args = ap.parse_args()
    langs = [x.strip() for x in args.langs.split(",") if x.strip()]
    if not langs:
        ap.error("Specify --langs (or set V5_LANGS / MODEL_LANGS)")
    own = args.own_pieces or ",".join(langs)
    export_zap(args.ckpt, args.tok_dir, args.out, langs, args.tok_size, own, args.tok_alias, bool(args.int8), bool(args.int4))
