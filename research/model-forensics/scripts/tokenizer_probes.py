#!/usr/bin/env python3
"""Curated tokenizer probes for the exact en-ru-uk training/runtime vocabulary.

The probes measure segmentation only; they do not run ASR or modify any model.
"""
import json
import os
import sys
import unicodedata
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
REV = ROOT / "research/tinyasr-reverse"
os.environ.setdefault("V5_LANGS", "en,ru,uk")
os.environ.setdefault("V5_TOK_SIZE", "1024")
os.environ.setdefault("V5_MIXED_SPLIT", "1")
sys.path.insert(0, str(REV / "reference/train/support"))
import v5tok  # noqa: E402

OUT = ROOT / "research/model-forensics/results/tokenizer-probes.json"

CASES = [
    ("normal", "Обычная русская фраза с короткими паузами и простой пунктуацией."),
    ("yo_ye", "Ёлка стоит у ели, а Егор съел ещё один мёдовый пряник."),
    ("digits_money", "Двадцать пять миллионов четыреста тысяч рублей и восемьдесят девять копеек."),
    ("digits_compact", "Сумма 25900000 рублей 89 копеек поступит 12.05.2027 в 18:45."),
    ("phone_like", "Плюс семь девятьсот двенадцать триста сорок пять шестьдесят семь восемьдесят девять."),
    ("decimal_percent", "Ставка семнадцать целых двадцать пять сотых процента, скидка 3,5%."),
    ("proper_names", "Александра Царёва и Владимир Ёлкин обсуждали Челябинск, Ржев и Новороссийск."),
    ("foreign_names", "Шарлотта Бронте, Жорж Бизе и Лев Толстой в одном предложении."),
    ("latin_brand", "В Telegram написали про ChatGPT, WiFi и GitHub без перевода."),
    ("code_switch", "Срочно сделай deploy в staging, потом ping меня в Slack и update ticket."),
    ("mixed_words", "IT-отдел проверил iPhone-уведомления и Telegram-каналы."),
    ("jargon", "Короче, ну типа это вообще имба, но надо засквошить коммиты и выкатить фикс."),
    ("acronyms", "ФСБ, США, USB, JSON и HTTP API внутри русской речи."),
    ("unicode", "Кавычки «ёлки», апостроф D’Artagnan, тире – и многоточие…"),
    ("control_chars", "Неразрывный\u00a0пробел, мягкий перенос\u00ad, эмодзи 🙂 и комбинирующее ударение е\u0301."),
    ("uppercase", "ВНИМАНИЕ: ЭТО ТЕСТ ЗАГЛАВНЫХ БУКВ И ЁЛКА."),
    ("fast_connected", "сколькотамзавтракакбыстронадоуспетьеслиничегонеизменится"),
]

RANGES = {
    "shared": (0, 31),
    "en": (32, 1055),
    "ru": (1056, 2079),
    "uk": (2080, 3103),
}


def bucket(i):
    for k, (lo, hi) in RANGES.items():
        if lo <= i <= hi:
            return k
    return "outside"


def main():
    tok = v5tok.Tokenizer(str(REV / "reference/tokenizer"))
    rows = []
    for category, text in CASES:
        ids = tok.encode(text, "ru")
        pieces = [tok.pieces[i] for i in ids]
        counts = {k: 0 for k in RANGES}
        for i in ids:
            counts[bucket(i)] += 1
        nontriv = [p for p in pieces if p not in ("▁",)]
        cyr = sum(1 for c in text if "CYRILLIC" in unicodedata.name(c, ""))
        latin = sum(1 for c in text if c.isascii() and c.isalpha())
        rows.append({
            "category": category,
            "text": text,
            "ids": ids,
            "pieces": pieces,
            "decoded": tok.decode(ids),
            "token_count": len(ids),
            "nontrivial_piece_count": len(nontriv),
            "chars_per_piece": len(text) / max(1, len(nontriv)),
            "cyrillic_chars": cyr,
            "latin_ascii_chars": latin,
            "block_counts": counts,
            "contains_unknown_id": 2 in ids,
            "unknown_positions": [i for i, x in enumerate(ids) if x == 2],
            "max_piece_chars": max((len(x) for x in pieces), default=0),
            "one_char_piece_fraction": sum(len(x.strip("▁")) == 1 for x in pieces) / max(1, len(pieces)),
        })
    inventory = json.load(open(ROOT / "research/model-forensics/inventory/tzf-manifest.json"))
    out = {
        "generated_by": "research/model-forensics/scripts/tokenizer_probes.py",
        "tokenizer_sources": {
            "wrapper": "research/tinyasr-reverse/reference/train/support/v5tok.py",
            "models": "research/tinyasr-reverse/reference/tokenizer/{en,ru,uk}/tokenizer.model",
            "environment": {"V5_LANGS": "en,ru,uk", "V5_TOK_SIZE": "1024", "V5_MIXED_SPLIT": "1"},
        },
        "ranges": RANGES,
        "tzf_tokenizer_stats": inventory["tokenizer_stats"],
        "selected_ru_term_piece_matches": inventory["selected_ru_term_piece_matches"],
        "cases": rows,
    }
    OUT.write_text(json.dumps(out, ensure_ascii=False, indent=2))
    print(json.dumps({"ok": True, "out": str(OUT), "cases": len(rows)}, ensure_ascii=False))


if __name__ == "__main__":
    main()
