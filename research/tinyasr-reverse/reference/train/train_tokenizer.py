#!/usr/bin/env python3
"""Train one SentencePiece block for a NEW language/model, never an existing pack."""
import argparse
from pathlib import Path


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--text', type=Path, required=True, help='Training-only UTF-8 text, one transcript per line')
    p.add_argument('--output-dir', type=Path, required=True, help='Use TOK_DIR/LANGUAGE')
    p.add_argument('--size', type=int, default=1024)
    a = p.parse_args()
    import sentencepiece as spm
    if (a.output_dir/'tokenizer.model').exists():
        p.error('Tokenizer already exists; replacing it would change token IDs')
    a.output_dir.mkdir(parents=True, exist_ok=True)
    spm.SentencePieceTrainer.train(input=str(a.text), model_prefix=str(a.output_dir/'tokenizer'),
        vocab_size=a.size, model_type='bpe', character_coverage=1.0,
        user_defined_symbols=[',', '.', '?', '!', ':', '…', '—', '-', '"'],
        normalization_rule_name='identity', byte_fallback=False, split_digits=True,
        unk_id=0, bos_id=-1, eos_id=-1, pad_id=-1, max_sentence_length=4096)
    model = spm.SentencePieceProcessor(model_file=str(a.output_dir/'tokenizer.model'))
    unknown = total = 0
    with a.text.open() as f:
        for line in f:
            ids = model.encode(line.strip())
            unknown += ids.count(model.unk_id())
            total += len(ids)
    if unknown:
        p.error(f'{unknown}/{total} unknown tokens; fix coverage before training')
    print(f'{total} tokens checked; no unknowns')


if __name__ == '__main__':
    main()
