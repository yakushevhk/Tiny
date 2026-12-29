#!/usr/bin/env python3
"""Make Lhotse cuts from JSONL {audio, text, optional id/start/duration} rows."""
import argparse
import json
import math
from pathlib import Path


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--input', type=Path, required=True)
    p.add_argument('--lang', required=True)
    p.add_argument('--out-cuts', type=Path, required=True)
    p.add_argument('--out-mix', type=Path)
    p.add_argument('--min-duration', type=float, default=0.5)
    p.add_argument('--max-duration', type=float, default=30.0)
    a = p.parse_args()
    import soundfile as sf
    from lhotse import CutSet, Recording, SupervisionSegment
    if a.out_cuts.exists() or (a.out_mix and a.out_mix.exists()):
        p.error('Output already exists')
    cuts, seen = [], set()
    for line_number, line in enumerate(a.input.read_text().splitlines(), 1):
        if not line.strip():
            continue
        row = json.loads(line)
        audio = (a.input.resolve().parent/row['audio']).resolve()
        info = sf.info(audio)
        if info.samplerate != 16000 or info.channels != 1:
            p.error(f'Line {line_number}: expected 16 kHz mono audio: {audio}')
        start = float(row.get('start', 0))
        duration = float(row.get('duration', info.duration-start))
        text = row['text'].strip()
        if not text or not math.isfinite(start+duration) or start < 0 or start+duration > info.duration+1/16000:
            p.error(f'Line {line_number}: invalid transcript or segment bounds')
        if not a.min_duration <= duration <= a.max_duration:
            p.error(f'Line {line_number}: duration outside requested limits')
        cid = str(row.get('id', f'{a.lang}-{line_number:08d}'))
        if cid in seen:
            p.error(f'Duplicate cut ID: {cid}')
        seen.add(cid)
        recording = Recording.from_file(audio, recording_id=cid)
        cut = recording.to_cut().truncate(offset=start, duration=duration)
        cut.id = cid
        cut.supervisions = [SupervisionSegment(id=cid, recording_id=cid, start=0,
            duration=cut.duration, channel=0, text=text, language=a.lang)]
        cuts.append(cut)
    if not cuts:
        p.error('No input cuts')
    a.out_cuts.parent.mkdir(parents=True, exist_ok=True)
    CutSet.from_cuts(cuts).to_file(a.out_cuts)
    if a.out_mix:
        a.out_mix.parent.mkdir(parents=True, exist_ok=True)
        a.out_mix.write_text(json.dumps({str(a.out_cuts.resolve()): 1.0}, indent=2)+'\n')
    print(f'{len(cuts)} cuts, {sum(c.duration for c in cuts)/3600:.2f} hours')


if __name__ == '__main__':
    main()
