# Проверка GigaAM-v4

Дата: 2 декабря 2026 года. База форка: `0a957b082d862e9e3b53285423bdc7fdf95d9df6`.

Ниже приведены результаты реально выполненных локальных проверок на Linux x86_64 CPU. Они не подтверждают запуск desktop на Windows/macOS или вычисления на Vulkan/Metal. Для этих платформ добавлен отдельный CPU workflow; результаты его запуска нужно проверять в Actions.

## Зафиксированные входные данные

- Native port: `nikita-ashihmin/transcribe.cpp@e84a6071ff36230bcf8f9de380cb0cf60b4c950e`.
- PyTorch reference: `ai-sage/GigaAM-v4@180301a192bb45bc2b2ca122e0d4aab24ffe7a96`, head `e2e`, F32, CPU, один поток.
- Native GGML: существующий пакет Vibe `libraries-ggml-v0.22.0-r9`. Второй экземпляр GGML не добавлен.
- Q8_0, F32 и Silero VAD: SHA-256 проверены; суммы указаны в [GIGAAM.md](GIGAAM.md) и validation helper.
- Rust 1.100.1, GCC 14. PyTorch 2.15.0+cpu, torchaudio 2.11.1+cpu, transformers 4.57.6, NumPy 2.5.5.

## Тесты интеграции

| Проверка | Результат |
| --- | --- |
| `gigaam-rs` unit tests | 15 passed |
| `vibe-server` unit tests | 70 passed; 3 asset-dependent tests ignored в обычном прогоне |
| Реальная Q8-модель через server adapter и Silero VAD | отдельный ignored test явно выполнен и прошёл на RU, EN и 35-секундном аудио |
| Проверки внутри реального server test | callbacks совпадают с итоговыми сегментами; progress доходит до 100; времена ограничены записью; немедленный запрос отмены возвращает типизированную ошибку |
| Frontend catalog/source/compat/model tests | 41 passed в четырёх файлах |
| TypeScript | `pnpm exec tsc --noEmit` прошёл |
| Формат патча | `git diff --check` прошёл |
| Native example, Q8 + VAD, тишина 8,01 с | пустой текст и пустой список токенов |
| Native example, Q8 + VAD, речь 35,33 с | несколько окон; непустой текст до конца записи; монотонные frames в границах аудио |
| HTTP API | metadata → load → `verbose_json` → NDJSON stream → unload → reload прошли на реальной Q8-модели |
| Готовый CI helper | `prepare` и `smoke` выполнены локально; exact RU/EN native и server CLI, оба explicit server tests прошли |

HTTP metadata сообщает `engine=gigaam`, языки RU/EN, VAD required, timestamps supported; translation/text prompts/language detection/stateful streaming отключены. NDJSON при обработке файла выдаёт `stage`, `progress`, `segment`, `result`, с тем же итоговым текстом, что и обычный запрос.

Два остальных ignored tests в сервере требуют сторонние модели/видеофайл и не относятся к этой интеграции. Не следует считать их выполненными.

## Совпадение с официальным PyTorch

Все три короткие записи сравнивались целиком, без VAD, с одним CPU-потоком. F32 GGUF содержит ту же модель, что и официальный checkpoint; Q8_0 проверялась отдельным запуском.

| Запись | Длительность | F32: текст / token IDs / frames | Q8_0: текст / token IDs | Q8_0: отличие frames от PyTorch |
| --- | ---: | --- | --- | --- |
| `ru.wav` | 4,50 с | точное совпадение | точное совпадение | нет |
| `fleurs-en.wav` | 10,56 с | точное совпадение | точное совпадение | 4 из 45 токенов, на 40 мс |
| `ru-short.wav` | 10,98 с | точное совпадение | точное совпадение | 1 из 68 токенов, на 40 мс |

Эти результаты проверяют корректность переноса на конкретных примерах. Они не являются измерением общей WER, сравнением качества с Whisper или гарантией качества на часовых встречах.

### Численные выходы F32

Использованы исходные допуски из `tests/tolerances/gigaam-v4.json` зафиксированного native port. Они были рассчитаны автором порта для `ru.wav` и `fleurs-en.wav`:

- log-mel: `max_abs ≤ 2.5e-4`, `mean_abs ≤ 1.6e-6`;
- encoder output: `max_abs ≤ 2.0e-5`, `mean_abs ≤ 1.7e-6`.

| Запись | Mel max / mean abs | Encoder max / mean abs | Результат |
| --- | --- | --- | --- |
| `ru.wav` | `1.7929e-4` / `1.2198e-6` | `3.3379e-6` / `4.7486e-7` | оба допуска соблюдены |
| `fleurs-en.wav` | `1.4782e-4` / `1.2407e-6` | `5.4240e-6` / `5.6912e-7` | оба допуска соблюдены |
| `ru-short.wav`, дополнительная запись | `3.9577e-4` / `2.4895e-6` | `3.8743e-6` / `4.7362e-7` | mel выходит за допуск двух исходных записей; encoder проходит |

Для дополнительной записи порог по максимальной ошибке mel превышен в 7 из 70 208 элементов. Наихудшее отличие log-mel соответствует примерно 0,040% относительной разнице линейной энергии. Это согласуется с различиями округления frontend, но такая причина является интерпретацией измерений. Пороги не расширялись, а дополнительная запись не объявляется прошедшей все численные проверки. Её итоговый текст, token IDs и frames F32 совпадают точно.

Готовый `gigaam_v4_002.py` дополнительно выполнен целиком: два строгих случая получили `PASS`, дополнительный — `EXPLORATORY_DEVIATION`. Итоговый `PASS_WITH_EXPLORATORY_DEVIATIONS` и exit code 3 намеренно сохраняют это различие.

## Воспроизведение

- [Q8 CPU smoke на native example, CLI сервера и server adapter](../plans/gigaam-v4/gigaam_native_001.md).
- [Строгое сравнение F32 с PyTorch](../plans/gigaam-v4/gigaam_v4_002.md).
- [Workflow для Linux, Windows MSVC и macOS ARM64](../.github/workflows/gigaam-native.yml).

Для повторной проверки используйте указанные commit и SHA-256, а не произвольную последнюю версию модели или конвертера. Missing assets и нулевое число запущенных real-model tests должны считаться ошибкой.
