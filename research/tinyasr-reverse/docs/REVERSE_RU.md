# Полный reverse-engineering tinyasr `en-ru-uk.tzf` с фокусом на русский язык

Дата анализа: 2026-12-29. Источники:

- runtime: https://github.com/dkaraush/tinyasr
- модели и обучение: https://huggingface.co/TelegramMessenger/TinyASR
- файл модели: `en-ru-uk.tzf`, SHA256 `78ab8bfdf294829dcc804ec9403283bb9ce4e69483ea59812c49ea5934b7ee69`
- формат: `TZF3`, архитектура Zipformer + TDT + LSTM decoder

Этот документ описывает не только «что лежит в файле», но и как это используется в инференсе, где русская модель слабая, что уже проверено экспериментально и что можно улучшать.

---

## 0. Главные выводы

1. `.tzf` полностью разобран. Python-парсер `scripts/tzf.py` читает все тензоры, а `scripts/tzf_repack.py` пересобирает оригинальный файл **byte-identical**: SHA256 после репака совпадает с оригиналом.
2. Русский язык — не отдельная модель, а один из трёх языковых блоков единого multilingual Zipformer/TDT. Язык задаётся маленьким вектором `lang_embed.weight[1]`, добавляемым к входу encoder'а, и выбором разрешённого диапазона токенов.
3. Русский BPE-блок: id `1056..2079`, 1024 piece. В нём почти нет целых числительных и денежных слов: нет pieces для `миллион`, `миллиард`, `рубл`, `процент`, `двадцать`, `четыреста`; цифры в основном одиночные и стоят в конце словаря. Поэтому числа/даты/суммы сильно фрагментируются.
4. Латинские слова внутри русского текста кодируются английским SentencePiece-блоком. `ChatGPT` превращается в `▁Ch/at/G/P/T`, `Telegram` в `▁T/e/le/gr/am`. Это объясняет часть ошибок на brand names и code-switching.
5. TDT duration head реально прыгает по времени: durations `0,1,2,3,4`; один шаг — до 4 encoder-фреймов, то есть 160 мс. На проверенных русских примерах duration 4 выбирался примерно в 37–46% шагов даже после emitted token, duration 0 почти не выбирался. Поэтому короткие токены и начала слов уязвимы; beam search частично компенсирует.
6. Найден конкретный runtime pipeline-баг/особенность: после срабатывания end-of-turn head следующий кусок начинался почти на границе следующей речи, без акустического leading context. В примере FLEURS `1609` пропадала фраза «набрал рекордное количество очков». Минимальный экспериментальный патч `reference/file-eou-pause-start.patch` восстанавливает её.
7. Context biasing работает и даёт быстрый практический выигрыш без переобучения: `Wi-Fi` → `WiFi`, `Фиг-Вест` → `FIC West`. Но он не всесилен: сильное акустическое произношение типа `Удхаппа` не исправилось на reference `Утхаппа` даже при большом hotword score.
8. На первых 100 клипах FLEURS Russian validation локальный baseline WER = **5.33%**, близко к официальным **5.1%**. Клипы с цифрами в reference: **12.3% WER**, без цифр: **3.6%**; часть это форматting/ITN-эффект, но всё равно это главный практический класс проблем.
9. Более точное квантование group32/group16 не доказало улучшение: отличия на 100 клипах в пределах bootstrap CI. INT4 group64 — не главный bottleneck качества.
10. Самые перспективные улучшения: не «просто точнее квантовать», а long-form segmentation fix, context biasing, специальный eval на числах/именах/code-switching, augmentation и точечный fine-tune/QAT.

---

## 1. Состав reverse-pack

```text
scripts/
  tzf.py                     чистый Python reader/writer/quantizer TZF
  tzf_dump.py                dump manifest/tensors/pieces в JSON+CSV
  tzf_extract.py             деquantization тензоров в NPZ
  tzf_repack.py              checkpoint -> .tzf через оригинальный skeleton
  quant_error.py             ошибка квантования по тензорам/модулям
  analyze_tokenizer.py       статистика и примеры токенизации
  analyze_weights.py         embeddings/output rows/bias/language vectors
  summarize_architecture.py  инвентарь архитектуры и размеров
  analyze_trace.py           статистика TDT trace
  tokenize_ru.py             точная CLI-токенизация training tokenizer'ом
  fleurs_eval.py             скачивание FLEURS ru и WER eval
  compare_eval.py            paired bootstrap сравнение eval
  eval_errors.py             агрегация substitutions/deletions/insertions
  concat_eval.py             synthetic long-form eval двух transcribe binaries

rust-examples/
  transcribe.rs              файловая транскрипция
  vadprobe.rs                Silero VAD probability/RMS trace
  tokenprobe.rs              token id/frame/logprob/piece dump
  traceprobe.rs              greedy TDT per-frame trace
  contextprobe.rs            сравнение без/с context biasing

reference/
  train/                     полный training tree с HuggingFace
  tokenizer/                 en/ru/uk SentencePiece tokenizer files
  hf-README.md               официальная model card
  hf-manifest.json           manifest checkpoints
  config.json                runtime config архитектуры
  tinyasr-debug-api.patch    патч для token/trace diagnostic API
  file-eou-pause-start.patch экспериментальный fix long-form segmentation

data/
  dump-en-ru-uk/             manifest, tensors.csv, pieces.csv
  key-tensors.npz            ключевые деquantized tensors
  tokenizer-analysis/        tokenizer-report.json
  weight-analysis/           weight-report.json, token-weight-rows.csv
  architecture/              architecture-summary.json
  quantization-report.json
  mtedx-trace.tsv/.json      пример TDT trace
  fleurs100-fixed/           corrected 100-clip eval
```

---

## 2. Бинарный формат `.tzf` / TZF3

Формат little-endian. Для `en-ru-uk.tzf` trailing bytes нет: конец последнего token piece совпадает с концом файла.

### 2.1 Общий layout

```text
u8[4]   magic: "TZF1".."TZF7"; здесь "TZF3"
u32     number of integer config entries
repeat:
  u16   key byte length
  utf8  key
  i32   value

если TZF3+:
u32     number of text config entries
repeat:
  u16   key byte length
  utf8  key
  u16   value byte length
  utf8  value

u32     number of tensors
repeat tensor record:
  u16   name byte length
  utf8  tensor name
  u8    integer flag: 0=f32, 1=integer quantized
  u8    ndim
  u32   dims[ndim]

  если f32:
    pad to 4 bytes
    f32 values, row-major, count = prod(dims)

  если integer:
    u8    bits: 4 или 8
    u32   group: весов на scale вдоль flattened input dimension;
                group == row length означает один scale на строку
    u8    scale type: 0=f32, 1=f16
    pad to 4 bytes
    packed codes для rows x padded_row
    pad to 4 bytes
    scales, rows x padded_row/group

u32     number of tokenizer pieces
repeat:
  u16   piece byte length
  utf8  piece
```

### 2.2 Квантованное хранение

Для матрицы `[rows, ...]` вторая и последующие размерности flatten'ятся в строку длины `k`.

```text
padded_row = ceil(k / group) * group
total values stored = rows * padded_row
```

- INT8: один `i8` на value.
- INT4: два значения в byte, **low nibble first**; хранится `code + 8` в nibble.
- Диапазон codes: `-7..7` для INT4, `-127..127` для INT8.
- scale positive: `max(abs(group)) / qmax`.
- grouped scales хранятся как f16; per-row scales как f32.
- деquantization: `weight = code * scale[group_index]`.

Точная реализация: `scripts/tzf.py`, функции `Tzf.tensor()` и `quantize()`.

### 2.3 Какие tensors float/integer

Exporter `train/support/export_tzf2.py` использует правило:

```python
integer = v.dim() >= 2 and not k.endswith(".pos")
```

Поэтому:

- почти все 2-D+ weights quantized;
- biases, norm scales и scalars остаются f32;
- `eou_head.pos` остаётся f32, хотя оно 2-D;
- runtime-only `eou_head.*` не существует в основном float32 checkpoint и при репаке копируется из оригинального runtime бит-в-бит.

---

## 3. Размер и инвентарь модели

`en-ru-uk.tzf`:

```text
file size          38,257,705 bytes
gzip size          33,400,922 bytes
tensors            805
pieces             3104
parameter values   ~63.26 million
INT4 values        ~56.39 million
INT8 values        ~6.68 million
f32 values         ~0.19 million
```

Размер по крупным частям:

| часть | values | stored bytes | комментарий |
|---|---:|---:|---|
| encoder stack 3 | 22.88M | 12.55MB | самый большой, dim 512 |
| encoder stack 2 | 11.75M | 6.54MB | dim 384 |
| encoder stack 4 | 11.75M | 6.54MB | dim 384 |
| encoder stack 1 | 3.91M | 2.19MB | dim 256 |
| encoder stack 5 | 3.91M | 2.19MB | dim 256 |
| encoder stack 0 | 2.12M | 1.22MB | dim 192 |
| decoder | 3.96M | 4.00MB | INT8 |
| joiner | 2.12M | 2.15MB | INT8 |
| encoder_embed | 0.61M | 0.62MB | INT8 |
| eou_head | 0.25M | 0.17MB | в основном INT4 |
| lang_embed | 3072 | 1632 | INT4 |

Полная таблица: `data/dump-en-ru-uk/tensors.csv`, агрегаты: `data/architecture/architecture-summary.json`.

---

## 4. Архитектура

### 4.1 Runtime config

```text
shared=32
lang_size=1024
n_langs=3
vocab=3104
decoder_dim=512
joiner_dim=512
context=2
blank=0
left_context=128
chunk=16          # 16 input frames at 50 Hz = 320 ms streaming chunk

encoder layers:       2,2,3,3,3,2
encoder dims:         192,256,384,512,384,256
downsampling factors: 1,2,4,8,4,2
feedforward dims:     512,768,1024,1536,1024,768
attention heads:      4,4,4,8,4,4
query head dim:       32
value head dim:       12
pos head dim:         4
cnn kernel:           31,31,15,15,15,31
```

`reference/train/recipes/zipformer_tdt.json` подтверждает training recipe:

```json
{
  "causal": 1,
  "use-transducer": 1,
  "tdt-durations": "0,1,2,3,4",
  "tdt-sigma": 0.05,
  "chunk-size": "16,32,64,-1",
  "left-context-frames": "64,128,256,-1",
  "num-encoder-layers": "2,2,3,3,3,2",
  "context-size": 2,
  "lstm-hidden": 512,
  "lstm-lr-scale": 5,
  "lstm-gate-lr-scale": 5
}
```

### 4.2 Входные признаки

`src/fbank.rs` реализует Kaldi-style log-mel:

- вход: mono 16 kHz float32;
- окно 25 ms, шаг 10 ms;
- 512-point FFT;
- 80 mel bins, примерно 20 Hz..7600 Hz;
- pre-emphasis 0.97;
- DC offset removed;
- без dither;
- `snip_edges=false`.

Затем convolutional subsampling в `encoder_embed` снижает частоту к encoder output 25 Hz, то есть 1 output frame = 40 ms.

`encoder_embed` содержит conv stack:

```text
conv.0.weight   [8,1,3,3]
conv.4.weight   [32,8,3,3]
conv.7.weight   [128,32,3,3]
convnext depthwise/pointwise
out.weight      [192,2432]
```

### 4.3 Zipformer encoder layer

Каждый encoder layer содержит характерные модули:

- `self_attn1`, `self_attn2`
- `self_attn_weights`
- `feed_forward1`, `feed_forward2`, `feed_forward3`
- `nonlin_attention`
- `conv_module1`, `conv_module2`
- `norm`
- bypass scales

В runtime реализованы integer kernels и chunked causal/streaming execution. Архитектура обучения — в `reference/train/zipformer_v9a/zipformer.py`.

### 4.4 Decoder

`reference/train/zipformer_v9a/decoder.py` и runtime tensors:

- token embedding `decoder.embedding.weight [3104,512]`, INT8;
- context size 2;
- grouped Conv1d `decoder.conv.weight`;
- optional LSTM over full token history;
- projection `decoder.lstm.proj`;
- scalar gate `decoder.lstm_gate_m.g`.

Измеренное значение gate:

```text
decoder.lstm_gate_m.g = 0.15478265
```

То есть LSTM реально используется, но как относительно слабая additive correction к convolutional decoder output.

### 4.5 Joiner

`reference/train/zipformer_v9a/joiner.py`:

```text
encoder projection + decoder projection
tanh
output_linear -> vocabulary logits
duration_linear -> TDT durations
```

Runtime shapes:

```text
joiner.output_linear.weight [3104,512]
joiner.output_linear.bias   [3104]
joiner.duration_linear.weight [5,512]
joiner.duration_linear.bias   [5]
```

### 4.6 TDT durations

Durations: `0,1,2,3,4` encoder frames. Один encoder frame = 40 ms.

Bias duration head:

```text
[1.2370, 0.8253, 0.6647, -3.7972, -5.2847]
```

На первый взгляд bias против длинных прыжков. Но hidden-state contribution часто перевешивает: в реальных traces duration 4 выбирается очень часто.

Пример агрегированной статистики на нескольких русских клипах:

| состояние | duration 0 | 1 | 2 | 3 | 4 |
|---|---:|---:|---:|---:|---:|
| после blank | 0% | 5.7% | 10.5% | 17.1% | 66.7% |
| после token | 0.4% | 3.9% | 35.6% | 23.2% | 36.9% |

Важно: duration 0 нужен, чтобы выпустить несколько tokens на одном frame. Он почти не выбирается, поэтому модель плохо представляет очень быстрые/короткие последовательности subword units. Это особенно важно для фрагментированных слов, числительных и латинских вставок.

### 4.7 End-of-turn head

Runtime-only tensors:

```text
eou_head.pos          [50,192]  f32
eou_head.e.0.weight   [192,512]
eou_head.att.weight   [1,192]
eou_head.d.0.weight   [96,512]
eou_head.out.0.weight [192,480]
eou_head.out.2.weight [1,192]
```

Логика:

1. Берутся последние до 50 encoder frames.
2. Encoder frames проецируются 512→192.
3. Есть positional table/attention pooling.
4. Decoder output после текстовых tokens проецируется 512→96.
5. concat даёт 480 features.
6. MLP 480→192→1 выдаёт вероятность конца реплики.

`head_on()` сначала greedy-decodит текст, потом убирает EOU token id 12 и строит decoder state по текстовым tokens.

---

## 5. Мультиязычность и русский блок

### 5.1 Токенные диапазоны

```text
0..31        shared
32..1055     English, 1024 pieces
1056..2079   Russian, 1024 pieces
2080..3103   Ukrainian, 1024 pieces
```

При русском inference vocabulary ограничивается shared + English + Russian. Английский блок остаётся разрешённым специально: это механизм code-switching и Latin words.

В модели нет `lang_dec.weight` (это TZF3, не TZF4). Прямого per-language vector в decoder нет.

### 5.2 Language embedding

`lang_embed.weight` shape `[16,192]`; используются только rows 0..2:

```text
row 0 en norm 0.480
row 1 ru norm 0.453
row 2 uk norm 0.636
rows 3..15 all zero
```

Cosines:

```text
cos(en,ru) =  0.099
cos(en,uk) = -0.064
cos(ru,uk) =  0.282
```

Этот вектор добавляется к входным encoder frames. Он маленький, но достаточный как language conditioning. Поскольку decoder прямого language vector не имеет, язык влияет также через выбор token ids и разные embedding/output rows.

### 5.3 Русский/украинский overlap

Между русским и украинским blocks 453 текстуально одинаковых pieces, включая 194 word-start pieces. Но это разные ids и разные weights. В weight space виден смысловой cross-lingual effect:

- Russian output row `▁что` близка к Ukrainian `▁що`;
- `▁как` близка к `▁як`;
- `▁тыся` близка к `▁тися`.

Это говорит, что multilingual training реально выучил частично общее представление, несмотря на раздельные output rows.

---

## 6. Токенизатор русского языка

### 6.1 Shared layout

```text
0   <blk>
1   <sos/eos>
2   <unk>
3   ▁
4   ,
5   .
6   ?
7   !
8   :
9   …
10  —
11  -
12  legacy piece text `"`, но семантически <eou>
13  «
14  »
15  %
16  $
17  &
18  +
19  /
20  №
21  €
22  £
23..31 reserved
```

Важно: piece table по-прежнему показывает id 12 как `"`, потому что это старый label. Runtime `src/text.rs` жёстко трактует `EOU_TOKEN=12` и не выводит его как текст. Поэтому в trace/tokenprobe id 12 печатается как `"`, но это конец utterance.

### 6.2 Структура русского блока

Из `data/tokenizer-analysis/tokenizer-report.json`:

```text
count              1024
cyrillic pieces    1002
digit pieces       10
duplicate/control  11
word-start pieces  464
uppercase pieces   103
single-char pieces 124
```

Первые элементы блока показывают duplicate punctuation/control:

```text
1056 <dup:ru:<unk>>
1057 <dup:ru:,>
1058 <dup:ru:.>
...
1065 <dup:ru:">
1066 то
1067 ▁п
1068 ▁в
...
```

Цифры стоят ближе к концу блока и в основном одиночные:

```text
2048 0
2051 1
2056 2
2060 5
2062 3
2064 4
2066 9
2067 6
2068 8
2069 7
```

Это не строгий frequency ranking, но как BPE vocabulary order он показывает, что multi-digit pieces почти не были выучены.

### 6.3 Проблема числительных

Поиск по Russian pieces:

```text
тыся       только '▁тыся'
миллион    нет piece
миллиард   нет piece
рубл       нет piece
доллар     нет piece
процент    нет piece
двадцать   нет piece
тридцать   нет piece
сорок      нет piece
четыреста  нет piece
триста     нет piece
двести     нет piece
```

Точная токенизация:

```text
Стоимость четыреста двадцать пять тысяч рублей.
▁С то и мо сть ▁ч ет ы ре ста ▁д в а д ц а ть ▁п я ть ▁тыся ч ▁ру б лей .
```

CLI:

```bash
python3 scripts/tokenize_ru.py ru 'Стоимость четыреста тысяч рублей, ChatGPT.'
```

Output даёт ids `[1160,1066,...]` и pieces:

```text
▁С то и мо сть ▁ч ет ы ре ста ▁тыся ч ▁ру б лей , ▁Ch at G P T .
```

Практический смысл:

- acoustic/decoder должен правильно выпустить много коротких tokens подряд;
- TDT duration 0/1 нужен чаще, но почти не используется;
- вероятность пропуска/слияния/замены короткого куска выше;
- цифры и слова-числительные конкурируют как разные surface forms;
- WER eval штрафует даже семантически эквивалентное `восемь` vs `8`.

### 6.4 Latin внутри русского

`v5tok.Tokenizer` специально маршрутизирует Latin runs в English tokenizer для ru/uk:

```text
Я использую ChatGPT и Telegram каждый день.
ChatGPT  -> ▁Ch at G P T
Telegram -> ▁T e le gr am
```

Смешанные слова разбиваются по script runs:

```text
IT-отдел
YouTube-клиента
Dreamcast'а
```

Первый run сохраняет word-start `▁`; следующие runs теряют word-start mark, чтобы decode склеил слово.

Это архитектурно правильное решение для code-switching, но у него есть цена: редкие brands именно фрагментируются и становятся зависимыми от акустики. Context biasing частично решает это.

### 6.5 Duplicate/unused rows

11 duplicate punctuation/control pieces в Russian block почти не обучены как inputs:

```text
embedding norm mean ~= 0.0119  # почти ноль
output norm mean   ~= 4.22
bias mean          ~= -0.337   # подавлены как outputs
```

Они существуют для сохранения alignment между SentencePiece local ids и global ids, но не должны использоваться.

---

## 7. Веса русского блока

Из `data/weight-analysis/weight-report.json` по 1013 regular Russian tokens:

```text
embedding norm mean   24.74
output row norm mean   7.06
bias mean             -0.023
mean output-vs-embedding cosine ~0.0012
```

То есть input embedding и output row для одного token почти ортогональны: нельзя интерпретировать их как одну и ту же semantic vector. Это нормально для transducer output layer.

### 7.1 Uppercase/lowercase

Найдено 46 uppercase/lowercase Russian piece pairs:

```text
embedding cosine mean 0.434
output cosine mean    0.518
uppercase-lowercase bias diff mean -0.057
```

Капитализация не является отдельной постобработкой: модель реально выбирает uppercase/lowercase tokens в beam search.

### 7.2 Blank и punctuation

Blank id 0 имеет большой embedding norm и используется как initial LSTM input. Punctuation tokens имеют активные embeddings и output rows. Rare symbols `%`, `$`, `№`, `€` etc. обычно имеют negative bias, потому что редки.

### 7.3 Что есть и чего нет в checkpoint/runtime

Основной float32 checkpoint содержит training-only tensors, которых нет в runtime:

```text
simple_am_proj.weight/bias
simple_lm_proj.weight/bias
```

Runtime `.tzf` содержит 11 tensors, которых нет в основном checkpoint:

```text
eou_head.*
```

Поэтому для точного репака нельзя просто реquantizировать всё из checkpoint: runtime-only EOU head нужно копировать бит-в-бит из оригинала или экспортировать через `HEAD=eou_head.pt`.

---

## 8. Квантование

### 8.1 Ошибка квантования

Типичная relative L2 error INT4 group64 encoder tensors: **11–13%** по весам. Примеры по стекам:

```text
encoder stack 3  0.1124
encoder stack 2  0.1152
encoder stack 4  0.1193
encoder stack 1  0.1202
encoder stack 5  0.1214
encoder stack 0  0.1281
```

INT8 decoder/joiner: около **0.008–0.015** relative L2.

Важные точные значения:

```text
joiner.output_linear.weight  INT8 relative_l2 0.00785
decoder.embedding.weight     INT8 relative_l2 0.00964
lang_embed.weight            INT4 relative_l2 ~0.16, но интерпретировать осторожно из-за tiny values/zero rows
```

### 8.2 Эксперименты group32/group16

Были собраны варианты:

- `en-ru-uk-g32.tzf` — encoder INT4 group32;
- `en-ru-uk-g16.tzf` — encoder INT4 group16;
- `en-ru-uk-g32-lang8.tzf` — group32 + `lang_embed` INT8.

Corrected eval на первых 100 FLEURS Russian validation clips:

| model | WER | errors | substitutions | deletions | insertions |
|---|---:|---:|---:|---:|---:|
| baseline group64 | 5.327% | 97 | 71 | 20 | 6 |
| group32 | 5.217% | 95 | 73 | 17 | 5 |
| group16 | 5.491% | 100 | 77 | 17 | 6 |
| group32+lang8 | 5.382% | 98 | 72 | 20 | 6 |

Paired bootstrap против baseline:

```text
group32       delta WER -0.110 pp, CI95 [-0.549, +0.329] pp
group16       delta WER +0.165 pp, CI95 [-0.329, +0.714] pp
group32+lang8 delta WER +0.055 pp, CI95 [-0.329, +0.494] pp
```

Вывод: отличия статистически не доказаны. Меньшая численная ошибка весов не превращается автоматически в лучший WER. Нужны большие evals и/или sensitivity analysis по конкретным tensors.

### 8.3 Byte-identical repack

Проверка:

```bash
python3 scripts/tzf_repack.py \
  /tmp/tinyasr-models/en-ru-uk.tzf \
  /path/to/model.safetensors \
  /tmp/repacked.tzf
sha256sum /tmp/tinyasr-models/en-ru-uk.tzf /tmp/repacked.tzf
cmp /tmp/tinyasr-models/en-ru-uk.tzf /tmp/repacked.tzf
```

Результат: SHA256 совпадает, `cmp` без отличий. Это доказывает, что parser/writer/quantization bit-exact соответствуют exporter'у.

---

## 9. Inference pipeline

### 9.1 Файл vs live

Есть два разных пути:

1. `src/file.rs` — finished recording, full-context pass piece by piece, постоянная память для длинных файлов.
2. `src/session.rs` — live streaming, partial re-decode каждые ~0.32 s, commit/finalize по VAD/EOU.

Это важно: `Model::full()` на целом файле и `Transcription` через file pipeline могут дать разный текст даже при одинаковой акустической модели.

### 9.2 File pipeline

Упрощённо:

1. PCM16 16 kHz mono подаётся в `Transcription::push`.
2. Silero VAD incremental считает speech flags на 40 ms frames.
3. Кусок начинается с первой речи после `open0`.
4. Кусок заканчивается:
   - EOU head probability > 0.5 после 0.24 s pause;
   - 3 s silence;
   - 20 s cap.
5. `compress()` убирает/сжимает тишину:
   - leading silence до 1 s;
   - паузы >1.6 s до примерно 0.8+0.8 s;
   - trailing 0.8 s silence.
6. Zipformer encoder full-context прогоняет compressed audio.
7. TDT beam search выдаёт tokens.
8. tokens map'ятся обратно в original frame times.
9. words до `open0` отбрасываются как left context.
10. tinypar optionally переставляет/форматирует абзацы.

### 9.3 Live session constants

```text
SR=16000
FR=640 samples = 40 ms
left context ~4 s
pause threshold 8 frames = 0.32 s
EOU asked after 6 frames silence = 0.24 s
periodic redecode ~0.32 s
max piece 20 s
```

### 9.4 Найденная проблема file segmentation после EOU

Пример FLEURS `1609`:

Reference:

```text
Робин Утхаппа набрал рекордное количество очков в иннинге: 70 ранов ...
```

Baseline file pipeline:

```text
Робин Удхаппа. В иннинге. 70 ранов ...
```

Пропали:

```text
набрал рекордное количество очков
```

`Model::full()` на том же аудио видит эту фразу, значит проблема не только в акустике, а в segmentation/full-context pipeline.

Debug scan baseline показал:

```text
piece 1 open0=0   first=27  b=63   text=Робин Удхаппа.
piece 2 open0=63  first=63  b=136  text=В иннинге.
piece 3 open0=136 first=138 b=285  text=70 ранов...
```

`open0=first=63` означает, что второй кусок стартует почти точно на onset следующей речи. У модели нет leading silence/acoustic context. Начальные tokens либо не выходят, либо заменяются поздними.

#### Экспериментальный minimal patch

`reference/file-eou-pause-start.patch`:

```diff
- (ws.len(), b, 0)
+ (ws.len(), if eou { b.saturating_sub(12) } else { b }, 0)
```

Идея: следующий кусок начинается не через 0.48 s внутри паузы, а примерно у её начала. Повторного speech overlap нет, потому что это чистая тишина, а words до `open0` всё равно фильтруются.

Результат на том же примере:

```text
Робин Удхаппа. Набрал рекордное количество очков в иннинге. 70 ранов ...
```

Это не полностью исправляет имя (`Удхаппа` vs reference `Утхаппа`), но восстанавливает четыре пропавших content words.

Corrected FLEURS 100:

```text
baseline errors 97, WER 5.327%
patched  errors 93, WER 5.107%
```

Synthetic concatenation smoke-eval: 12 пар FLEURS clips склеены с дополнительной паузой 300 ms. Это ближе к multi-sentence dictation:

```text
baseline errors 29 / 431 words, WER 6.729%
patched  errors 25 / 431 words, WER 5.800%
```

Вся разница в этом маленьком smoke-eval пришла из клипа `1609`: baseline потерял 4 content words, patched восстановил их. Поэтому это сильный proof-of-concept конкретного failure mode, но не доказательство общего улучшения. Нужен большой long-form/multi-sentence eval. Патч пока экспериментальный и не отправлен upstream.

---

## 10. Greedy/beam TDT trace

Diagnostic patch `reference/tinyasr-debug-api.patch` добавляет:

- `pub mod model`;
- `TraceStep`;
- `Model::greedy_trace()`;
- examples `tokenprobe.rs` и `traceprobe.rs`.

### 10.1 Пример потери начального «Так»

На mTEDx sample:

- beam1/2: `Что же я там искала?`
- beam4: `Так, что же я там искала?`

Greedy trace показывает:

```text
frame 12 blank -0.279   ▁Так -1.420
frame 16 blank -0.535   ▁Так -0.885
frame 20 blank -0.025   ▁Так -3.699
frame 24 blank -0.006   ▁Так -5.683
```

То есть greedy никогда не выбирает `▁Так`, потому что blank всегда выше. Beam4 сохраняет альтернативную ветку и позже выигрывает. Это конкретный механизм потери коротких начальных междометий.

Важно: quantization variants не исправляют это. Например group32 на frame16 увеличил разрыв против `Так`.

### 10.2 Как пользоваться

После применения patch в repo:

```bash
cargo build --release --example traceprobe --example tokenprobe
target/release/examples/traceprobe MODEL WAV ru 8 > trace.tsv
python3 scripts/analyze_trace.py trace.tsv --out trace-summary.json
```

`traceprobe` columns:

```text
frame time_s duration duration_logp top_tokens(id:piece:logp)
```

---

## 11. Context biasing / hotwords

Runtime context biasing реализован в `src/context.rs`:

- shallow fusion поверх beam scores;
- Aho-Corasick graph over BPE ids;
- default score 1.3;
- до 32 phrases;
- exact refund of partial matches on failure/finalize;
- common single-token words фильтруются, rare/OOV/proper nouns остаются.

### 11.1 Проверенные примеры

Без context:

```text
Он сказал, что создал дверной звонок, работающий от Wi-Fi.
```

С hotword `WiFi`:

```text
Он сказал, что создал дверной звонок, работающий от WiFi.
```

Без context:

```text
... напротив магазина Фиг-Вест.
```

С hotwords `FIC West`, `Порт-Стэнли`:

```text
... напротив магазина FIC West.
```

Это очень сильный практический механизм для Telegram:

- имена контактов;
- названия чатов;
- ники;
- caption/описание видео;
- термины проекта;
- branded vocabulary.

### 11.2 Ограничение

Hotword `Робин Утхаппа` не исправил output `Робин Удхаппа`, даже при большом score. Причина: акустическое произношение реально ближе к `Удхаппа`; context biasing — additive score, а не forced replacement.

---

## 12. Evaluation

### 12.1 Methodology

`scripts/fleurs_eval.py`:

1. скачивает rows через HuggingFace datasets-server;
2. конвертирует аудио через ffmpeg в mono 16 kHz PCM s16;
3. запускает compiled `transcribe`;
4. нормализует lowercase, `ё→е`, убирает punctuation;
5. считает Levenshtein WER.

Важно: исходные FLEURS wav часто IEEE float, а не PCM16. Если читать их как PCM16, получается тишина и WER=1.0. Поэтому ffmpeg conversion обязателен.

Также `id` в FLEURS — id предложения, который повторяется у разных дикторов. В первой версии harness это давало overwrite файлов. Исправлено: filenames теперь `row_index-id.wav`.

### 12.2 Baseline

Первые 100 validation clips:

```text
audio duration      ~1097 s
reference words     1821
baseline errors     97
WER                 5.327%
```

Официальный model card: Russian FLEURS WER/CER **5.1/1.4**. Локальное число согласуется.

### 12.3 Error profile

Наиболее частые/характерные классы:

1. **Numbers / digits / units**
   - `7000` ↔ `семь тысяч`
   - `7-м` ↔ `седьмым`
   - `восьми` ↔ `8`
   - `80 процентов` ↔ `80%`
   - `4892 м` ↔ `4892 метра`

   Subset stats:
   - clips with digits in reference: WER **12.29%**
   - clips without digits: WER **3.62%**

   Часть разницы — не акустическая ошибка, а inverse text normalization/formatting mismatch. Но для UX это всё равно проблема: output нестабилен.

2. **Latin/code-switching**
   - `WiFi` → `Wi-Fi` / фрагментация `wi fi`
   - `FIC West` → `Фиг-Вест`
   - `YouTube`, `ChatGPT`-подобные слова фрагментируются по английскому block.

   Subset with Latin in reference: WER **15.04%** на 5 clips, выборка маленькая.

3. **Rare proper nouns**
   - `Оцелоты` → `Ацеллоты/Ацелоты`
   - `Хонсю` → `Хонтю/Хуньцю`
   - `Сентинел` → `Сантинял`
   - `Тимбукту` → `Тимбухту`
   - `Аристарх` → `Рестарх`

   Это естественная слабость маленькой multilingual модели; здесь context biasing особенно полезен.

4. **Грамматические окончания/согласование**
   - `выросло` → `выросла`
   - `находятся` ↔ `находится`
   - `трение` → `трения`
   - adjective/noun ending substitutions

   Часть — акустическая неразличимость в быстрой речи, часть — слабая language modeling по длинному контексту.

5. **Ё/е, punctuation, capitalization**
   - eval нормализует `ё` и punctuation, поэтому они не входят в WER;
   - но для пользовательского качества они важны отдельно.

Полная таблица: `data/fleurs100-fixed/error-summary.tsv`.

---

## 13. Почему `Model::full()` и file pipeline различаются

Это ключ к отладке.

`tokenprobe` использует `Model::full()` напрямую:

```text
fbank целого audio -> encoder -> search -> tokens
```

`transcribe` использует production-like `Transcription`:

```text
VAD -> sentence pieces -> compress silence -> sliding windows -> repeated encoder/search
```

Поэтому возможны ситуации:

- `Model::full()` видит фразу, но file pipeline её теряет;
- live partial output отличается от final file output;
- beam4 помогает там, где greedy теряет короткие tokens;
- контекстные границы и silence compression меняют результат.

При отладке ошибки всегда надо понимать, какой путь воспроизводится.

---

## 14. Training / fine-tuning / export

Полный training tree лежит в `reference/train/`.

### 14.1 Data format

Audio mono 16 kHz, transcripts сохраняют capitalization/punctuation:

```json
{"audio": "audio/001.wav", "text": "Привет, мир!", "id": "001"}
```

Prepare:

```bash
python3 train/prepare_cuts.py --input train.jsonl --lang ru \
  --out-cuts data/train.jsonl.gz --out-mix data/mix.json
python3 train/prepare_cuts.py --input valid.jsonl --lang ru \
  --out-cuts data/valid.jsonl.gz
```

### 14.2 Fine-tune

Для существующего pack tokenizer и language order нельзя менять:

```bash
EXP_DIR="$PWD/exp/finetune" \
INIT_CKPT="$PWD/checkpoints/float32/en-ru-uk/model.safetensors" \
TOK_DIR="$PWD/checkpoints/float32/en-ru-uk/tokenizer" \
MIX_JSON="$PWD/data/mix.json" \
DEV_CUTS="$PWD/data/valid.jsonl.gz" \
MODEL_LANGS=ru GPUS=0 \
bash train/finetune.sh --dry-run
```

Для multilanguage preservation лучше не только `ru`, а исходные `en,ru,uk`, иначе английский/украинский блоки могут деградировать. Если цель только русская, всё равно нужен replay general-domain Russian, чтобы не сломать общую речь.

### 14.3 Checkpoint averaging

```bash
python3 train/checkpoint.py exp/float/checkpoint-{4500,5000,5500,6000}.pt \
  --output exp/float/avg.pt --step 6000
```

Averaging последних cooldown checkpoints — фактически model soup, снижает variance перед QAT.

### 14.4 QAT/export Zipformer

```bash
V5_LANGS=en,ru,uk python3 train/support/export_tzf2.py \
  exp/qat/checkpoint-6000.pt checkpoints/float32/en-ru-uk/tokenizer \
  exports/en-ru-uk.tzf all=4g64,join=8,dec=8,embed=8 16
gzip -9 -n exports/en-ru-uk.tzf
```

Важно:

- `16` здесь streaming chunk 320ms, как в текущей модели;
- `rest` в scheme overrides `all` для unspecified encoder parts — это не очевидно;
- `eou_head` надо экспортировать через `HEAD=...` или копировать из старого runtime;
- после export обязательно проверять и streaming, и full-file recognition.

---

## 15. Конкретный roadmap улучшений русского

### 15.1 Быстро, без обучения

1. **Применить/довести long-form EOU segmentation fix.** Это самый конкретный найденный runtime bug. Нужен отдельный eval на multi-sentence dictation.
2. **Context biasing в продукте.** Подавать имена контактов, название чата, caption, описание, пользовательский словарь.
3. **Postprocessing/ITN policy.** Решить, что продукт хочет: цифры или слова. Нормализовать `8 процентов`/`8%`, даты, суммы, единицы. Это не исправляет acoustics, но сильно улучшает consistency.
4. **Debug confidence UI.** Использовать token logprobs как первый приблизительный confidence, но отдельно калибровать; они не являются готовой вероятностью слова.

### 15.2 Eval первым

Сделать русский benchmark из категорий:

- числа, суммы, проценты, даты, время, телефоны;
- редкие имена/фамилии/география;
- Latin вставки и brand names;
- короткие начальные междометия `так/ну/вообще/короче`;
- multi-sentence диктовка с паузами 0.3/0.6/1/2 s;
- Telegram-like Opus compression, noise, reverb, microphone distance;
- обрывы начала записи.

Без этого fine-tune будет гаданием.

### 15.3 Данные для fine-tune

Приоритет augmentation:

1. Russian numeric expressions:
   - `восемь процентов` vs `8%`;
   - `семь тысяч` vs `7000`;
   - даты/падежи/порядковые числительные.
2. Code-switching:
   - `я использую ChatGPT`;
   - `пришли fix в Telegram`;
   - brand names in Russian inflections.
3. Proper nouns:
   - geographic names;
   - personal names;
   - transliteration variants.
4. Short phrase starts:
   - начальные `так`, `ну`, `э`, `короче`, `вообще`.
5. Telegram channel noise:
   - Opus artifacts;
   - phone mic noise;
   - pause/turn-taking patterns.

### 15.4 Model-level experiments

1. **Selective quantization sensitivity.** Не повышать bits везде, а измерить sensitivity per tensor/module. Кандидаты: `self_attn_weights`, `nonlin_attention`, `lang_embed`, duration head, EOU head.
2. **Duration head / TDT training.** Почти нулевой duration 0 и частые duration 4 — подозрительная динамика для фрагментированного Russian BPE. Возможно, надо менять data/duration loss weighting, а не только quantization.
3. **Tokenizer изменение нельзя делать для текущего checkpoint.** Но для next model имеет смысл добавить pieces для числительных, денежных слов и frequent brands. Это требует нового training/export и меняет ids.
4. **EOU head training на естественных паузах внутри предложения.** Сейчас он иногда закрывает реплику на паузе после имени/фразы, хотя синтаксически предложение продолжается. Это может быть правильно для turn-taking, но для dictation не всегда желательно.
5. **LM/decoder improvement.** Грамматические ending substitutions могут уменьшиться при более сильном decoder или shallow-fusion external LM, но это увеличит RAM/CPU.

---

## 16. Воспроизведение основных экспериментов

### 16.1 Dump модели

```bash
python3 scripts/tzf_dump.py /tmp/tinyasr-models/en-ru-uk.tzf data/dump-en-ru-uk
```

### 16.2 Extract ключевых tensors

```bash
python3 scripts/tzf_extract.py /tmp/tinyasr-models/en-ru-uk.tzf data/key-tensors.npz   --names joiner.output_linear.weight joiner.output_linear.bias     decoder.embedding.weight lang_embed.weight joiner.duration_linear.weight     joiner.duration_linear.bias
```

### 16.3 Tokenizer analysis

```bash
python3 scripts/analyze_tokenizer.py   --model-manifest data/dump-en-ru-uk/manifest.json   --tokenizer-dir reference/tokenizer   --outdir data/tokenizer-analysis
```

### 16.4 Weight analysis

Нужен внешний float32 checkpoint, он не включён в pack из-за размера (~265MB):

```bash
hf download TelegramMessenger/TinyASR   checkpoints/float32/en-ru-uk/model.safetensors --local-dir /tmp/en-ru-uk-hf

python3 scripts/analyze_weights.py   --model /tmp/tinyasr-models/en-ru-uk.tzf   --float32 /tmp/en-ru-uk-hf/checkpoints/float32/en-ru-uk/model.safetensors   --pieces-csv data/tokenizer-analysis/pieces-classified.csv   --outdir data/weight-analysis
```

### 16.5 Quantization error/repack

```bash
python3 scripts/quant_error.py   /tmp/tinyasr-models/en-ru-uk.tzf   /tmp/en-ru-uk-hf/checkpoints/float32/en-ru-uk/model.safetensors   data/quantization-report.json --all

python3 scripts/tzf_repack.py   --input /tmp/tinyasr-models/en-ru-uk.tzf   --float32 /tmp/en-ru-uk-hf/checkpoints/float32/en-ru-uk/model.safetensors   --output /tmp/repacked.tzf
```

### 16.6 Eval

```bash
python3 scripts/fleurs_eval.py   --models /tmp/tinyasr-models/en-ru-uk.tzf   --count 100 --offset 0 --jobs 4   --workdir data/fleurs100-fixed   --out data/fleurs100-fixed/results.json

python3 scripts/compare_eval.py data/fleurs100-fixed/results.json
python3 scripts/eval_errors.py data/fleurs100-fixed/results.json --top 60
```

### 16.7 Synthetic concatenation eval

```bash
python3 scripts/concat_eval.py   --items data/fleurs100-fixed/items.json   --baseline /tmp/transcribe-baseline   --patched /tmp/transcribe-eoupause   --pairs 12 --pause-ms 300   --out data/concat-eval
```

### 16.8 Context probe

```bash
cargo build --release --example contextprobe
target/release/examples/contextprobe   /tmp/tinyasr-models/en-ru-uk.tzf input.wav ru 4 WiFi 'FIC West'
```

---

## 17. Известные caveats

1. FLEURS validation — чистая read speech, не Telegram voice messages. Он нужен для sanity check, но не отвечает на вопрос реального UX.
2. 100 clips мало для различий 0.1–0.2 pp WER.
3. Number formatting errors частично являются eval artifact: `8` и `восемь` семантически эквивалентны, но WER считает их разными.
4. `tokenprobe` trace — diagnostic hack, не официальный stable API.
5. `file-eou-pause-start.patch` — экспериментальный patch, не upstream. Его надо проверить на длинных реальных голосовых и live/file parity.
6. Репак runtime-only EOU head корректен только потому, что копирует оригинальные binary records. Для нового fine-tune нужен настоящий `eou_head.pt` или retraining/export path.
7. Полный float32 checkpoint не является «учебным ответом» для quantized runtime: после QAT/quantization поведение может меняться.

---

## 18. Самое важное, что делать дальше

Если цель — практически улучшить русские голосовые/субтитры, порядок такой:

1. сделать Russian domain eval-suite;
2. проверить `file-eou-pause-start.patch` на multi-sentence голосовых;
3. интегрировать context biasing;
4. решить formatting policy для чисел;
5. собрать fine-tune dataset по слабым классам;
6. прогнать QAT/export;
7. сравнить не только WER, но и деletions первых слов, numbers accuracy, proper noun accuracy, latency/RAM.

Главное: модель полностью открыта для анализа и модификации. Это уже не black box.
