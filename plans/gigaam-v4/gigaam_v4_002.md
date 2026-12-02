# GigaAM-v4: воспроизводимая проверка CPU F32 против PyTorch

`gigaam_v4_002.py` запускает независимый PyTorch reference и native Rust example
на двух WAV из опубликованного контракта upstream: `ru.wav` и `fleurs-en.wav`.
Проверяются точное совпадение текста, token IDs и emission frames, а также
численные допуски выходов mel frontend и encoder. Ограничения читаются из
закреплённого upstream `tests/tolerances/gigaam-v4.json` и не расширяются.

## Закреплённые исходники

- Runtime/reference checkout: `nikita-ashihmin/transcribe.cpp`, commit
  `e84a6071ff36230bcf8f9de380cb0cf60b4c950e`.
- Официальный checkpoint: `ai-sage/GigaAM-v4`, revision
  `180301a192bb45bc2b2ca122e0d4aab24ffe7a96`.
- Вариант: `gigaam-v4-e2e-rnnt`, **F32**.
- SHA256 GGUF: `6cd32ae7ded4ec470075ac7acb79c248b64818f118c6913a96c4a81ae11cd745`.

Валидатор требует точный `git HEAD` reference checkout и отсутствие изменений
в используемых helper, manifest, tolerance file и WAV. Он проверяет отдельные
SHA256 пяти файлов официального checkpoint, F32 GGUF и каждого WAV. Это
проверка содержимого файлов, а не только названия локального каталога.
Для native executable вычисляется и записывается SHA256; его заранее
известного hash нет, поскольку сборки разных платформ различаются.

Reference импортируется непосредственно из
`scripts/lib/gigaam_v4_hf.py` закреплённого checkout. Используется его
`load_model(checkpoint, device="cpu")`; реализация модели и загрузки весов
не копируется в валидатор. Ни модель, ни WAV скрипт автоматически не скачивает.

## Необходимые локальные файлы

`--reference-root` — локальный checkout указанного commit, включая
`samples/ru.wav`, `samples/fleurs-en.wav` и upstream scripts/tests.

`--checkpoint` содержит:

```text
config.json
model.safetensors
modeling_gigaam.py
e2e_tokenizer.model
raw_tokenizer.model
```

`--model` — проверяемый F32 GGUF. Q8_0 намеренно не проходит проверку hash:
точное равенство frames и допуски F32 нельзя автоматически переносить на
квантованную модель.

`--executable` — собранный пример crate `gigaam-rs`:

```bash
cd server
cargo build --release -p gigaam-rs --example transcribe
```

Путь к нему обычно `server/target/release/examples/transcribe`, а в Windows —
`server/target/release/examples/transcribe.exe`. При изменённом Cargo target dir
нужно передать фактический путь. Этот валидатор не запускает Cargo.

`--output` должен быть новым или пустым каталогом. Это исключает незаметное
использование tensor dumps от предыдущего запуска после ошибки процесса.
Отсутствующий файл или неподходящий hash завершают проверку с ошибкой.

## Запуск

PEP 723 metadata скрипта задаёт проверенные прямые зависимости. Для Linux и
Windows Torch/Torchaudio берутся из CPU index PyTorch; для macOS используется
обычный index. Версии фактически загруженных пакетов записываются в report.

```bash
uv run plans/gigaam-v4/gigaam_v4_002.py \
  --reference-root /path/to/transcribe-gigaam \
  --checkpoint /path/to/GigaAM-v4-snapshot \
  --model /path/to/gigaam-v4-e2e-rnnt-F32.gguf \
  --executable /path/to/vibe/server/target/release/examples/transcribe \
  --output /path/to/parity-run
```

Если reference environment уже подготовлено, можно использовать его без
создания другого uv script environment и повторной установки Torch:

```bash
uv run --no-project --python /path/to/reference-venv/bin/python \
  python plans/gigaam-v4/gigaam_v4_002.py \
  --reference-root /path/to/transcribe-gigaam \
  --checkpoint /path/to/GigaAM-v4-snapshot \
  --model /path/to/gigaam-v4-e2e-rnnt-F32.gguf \
  --executable /path/to/vibe/server/target/release/examples/transcribe \
  --output /path/to/parity-run
```

Здесь дополнительное слово `python` существенно: uv выполняет уже выбранный
интерпретатор с файлом как аргументом. В Windows путь к нему имеет вид
`reference-venv\Scripts\python.exe`.

PyTorch работает на CPU в F32 с одним intra-op и одним inter-op потоком.
Native example также вызывается с `--cpu --threads 1 --tokens`.
Tensor dumps включаются переменной `GIGAAM_DUMP_DIR` только для этого процесса.

## Строгие критерии

Для **каждого** из двух основных WAV обязательны:

1. Полное равенство текста с reference, включая регистр и пунктуацию.
2. Полное равенство списков token IDs и emission frames.
3. Совпадение tensor shapes и отсутствие NaN/Inf.
4. `frontend.mel.out`: `max_abs <= 2.5e-4`, `mean_abs <= 1.6e-6`.
5. `enc.out`: `max_abs <= 2.0e-5`, `mean_abs <= 1.7e-6`.

Эти числа приведены для удобства чтения; источником при выполнении служит
закреплённый tolerance file. Encoder reference транспонируется из `[D,T]`
в `[T,D]`, чтобы сравнить одинаковые координаты с native dump. Значения,
длины и frame IDs не округляются и не обрезаются ради совпадения.

Область этой проверки — CPU F32 и две указанные границы модели. Промежуточные
Zapformer stages, GPU backends, квантование, VAD и поведение длинных записей
требуют своих проверок. Этот набор не является измерением WER на датасете.

## Дополнительный диагностический WAV

```bash
# Добавить к одному из вызовов выше:
--extra-case ru-short
```

`ru-short.wav` — отдельный upstream sample, а не обещанный prefix `ru.wav`.
На него применяются те же опубликованные численные ограничения, но результат
помечается как **exploratory**: upstream определял пределы по двум основным
WAV. Превышение записывается явно, даже если итоговый текст, IDs, frames и
выход encoder совпадают. Допуски автоматически не пересчитываются.

При успехе строгих случаев и отклонении дополнительного случая общий статус
`PASS_WITH_EXPLORATORY_DEVIATIONS`, код завершения **3**. Это не общий `PASS`.

## Выходные файлы и коды завершения

`report.json` содержит:

- commits, SHA256 входов и executable, версии Python и зависимостей;
- строгий и exploratory статусы отдельно;
- для каждого случая эталонный и native текст, IDs, frames и время выполнения;
- shapes, `max_abs`, `mean_abs`, `p99_abs`, применённые пределы;
- координаты максимальной ошибки и значения reference/native в этой точке.

Каждый каталог случая содержит reference `.npy`, native `.bin` и shape JSON,
stdout/stderr процесса и отдельный `result.json`.

| Код | Значение |
|---|---|
| `0` | Все запрошенные проверки прошли |
| `1` | Хотя бы один строгий случай нарушил критерий |
| `2` | Ошибка входов, окружения, native процесса или отсутствующий dump |
| `3` | Строгие случаи прошли, дополнительный случай имеет отклонение |

Скрипт никогда не считает отсутствие модели, WAV или executable пропуском
успешной проверки. Логи процесса сохраняются рядом с результатом ошибки.
