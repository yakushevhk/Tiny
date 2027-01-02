# Download licensed upstream FLEURS Russian metadata/audio for offline research extraction.
# License: CC-BY-4.0, attribution Google FLEURS. This script does not redistribute audio.
from huggingface_hub import hf_hub_download
FILES=[
 'data/ru_ru/train.tsv','data/ru_ru/dev.tsv','data/ru_ru/test.tsv',
 'data/ru_ru/audio/train.tar.gz','data/ru_ru/audio/test.tar.gz',
]
for p in FILES:
 print(hf_hub_download('google/fleurs',p,repo_type='dataset',local_dir='/tmp/fleurs-hf'))
