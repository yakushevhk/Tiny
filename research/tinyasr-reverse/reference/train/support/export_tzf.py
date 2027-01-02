"""Export a v5 checkpoint (raw weights) for tinyzipf: one file with the config and every inference tensor as f32.

usage: export_tzf.py CHECKPOINT TOK_DIR OUT.tzf

Layout (little endian): b"TZF1", u32 n_config, n_config x (u16 name_len, name, i32 value), u32 n_tensors,
n_tensors x (u16 name_len, name, u8 ndim, ndim x u32 dims, pad to 4, f32 data), then the token table:
u32 n_tokens, n_tokens x (u16 len, utf-8 piece). Config values that are lists are stored as name.0, name.1, ...
"""
import struct
import sys

import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from v5tok import LANGS, SHARED, SIZE, Tokenizer

SKIP = ("simple_am_proj", "simple_lm_proj", "ctc_output", "attention_decoder", ".bypass_scale_unused")


def ints(s):
    return [int(x) for x in str(s).split(",")]


def main(ckpt, tok_dir, out):
    c = torch.load(ckpt, map_location="cpu", weights_only=False)
    sd = c["model"]
    cfg = {"shared": SHARED, "lang_size": SIZE, "n_langs": len(LANGS), "vocab": SHARED + SIZE * len(LANGS),
           "pos_dim": int(c["pos_dim"]), "decoder_dim": int(c["decoder_dim"]), "joiner_dim": int(c["joiner_dim"]),
           "context": int(c["context_size"]), "blank": int(c["blank_id"]),
           "left_context": 128, "chunk": 32}  # streaming setup of the ONNX export (50 Hz frames)
    for k in ("num_encoder_layers", "downsampling_factor", "feedforward_dim", "num_heads", "encoder_dim",
              "query_head_dim", "value_head_dim", "pos_head_dim", "cnn_module_kernel"):
        v = ints(c[k])
        if len(v) == 1:
            v = v * len(ints(c["encoder_dim"]))
        for i, x in enumerate(v):
            cfg[f"{k}.{i}"] = x
    cfg["n_stacks"] = len(ints(c["encoder_dim"]))
    tensors = {k: v.float().contiguous() for k, v in sd.items() if not k.startswith(SKIP) and v.is_floating_point()}
    tok = Tokenizer(tok_dir)
    with open(out, "wb") as f:
        f.write(b"TZF1")
        f.write(struct.pack("<I", len(cfg)))
        for k, v in cfg.items():
            b = k.encode()
            f.write(struct.pack("<H", len(b)) + b + struct.pack("<i", v))
        f.write(struct.pack("<I", len(tensors)))
        for k, v in tensors.items():
            b = k.encode()
            f.write(struct.pack("<H", len(b)) + b + struct.pack("<B", v.dim()))
            f.write(struct.pack(f"<{v.dim()}I", *v.shape))
            f.write(b"\0" * (-f.tell() % 4))
            f.write(v.numpy().tobytes())
        f.write(struct.pack("<I", len(tok.pieces)))
        for p in tok.pieces:
            b = p.encode()
            f.write(struct.pack("<H", len(b)) + b)
    print(out, len(tensors), "tensors", cfg)


if __name__ == "__main__":
    main(*sys.argv[1:4])
