# GigaAM-v4 в Vibe

Эта ветка добавляет в `vibe-server` нативный движок для **GigaAM-v4 E2E RNN-T**: русский и английский языки, регистр и пунктуация, обработка записей через VAD, обычные сегменты Vibe и временные отметки слов.

## Связь с предложением #1700

[Issue #1700](https://github.com/thewh1teagle/vibe/issues/1700) предлагает добавить GigaAM через новый crate и общий GGML Vibe, по образцу Parakeet. Сам issue посвящён v3 и не содержит готовой реализации. В этой ветке сохранён предложенный способ интеграции, но реализована v4 E2E RNN-T.

Основа вычислений — MIT-реализация из [transcribe.cpp PR #285](https://github.com/handy-computer/transcribe.cpp/pull/285), зафиксированная на `nikita-ashihmin/transcribe.cpp@e84a6071ff36230bcf8f9de380cb0cf60b4c950e`. Из неё выделены только frontend, Zapformer и RNN-T decoder. Происхождение и лицензия находятся в [PROVENANCE.md](../server/crates/gigaam-rs/native/PROVENANCE.md) и [LICENSE.transcribe](../server/crates/gigaam-rs/native/LICENSE.transcribe).

## Устройство

| Участок | Реализация |
| --- | --- |
| Определение модели | `general.architecture=gigaam`, проверка variant/head/encoder и геометрии GGUF |
| Вычисления | C++17 внутри `gigaam-rs`, общий `ggml-rs-sys` Vibe |
| Rust API | владение моделью, tokenizer, отмена, обработка VAD-регионов |
| Сервер | ветка `Engine::Gigaam`, общий формат сегментов, words, progress и callbacks |
| Каталог | Q8-модель в bundled catalog; запись сохраняется при получении upstream-каталога без GigaAM |
| Суммаризация | существующий AI pipeline Vibe получает обычную готовую транскрипцию |

На компьютере пользователя для распознавания не нужны Python, PyTorch, ONNX Runtime или отдельный HTTP-сервис. Python используется только в проверке совпадения с официальной моделью. Во время сборки C++-исходники компилирует Cargo через `cc`; GGML берётся из существующего пакета библиотек Vibe.

## Модель

В каталоге приложения появится **GigaAM v4 E2E RNN-T**. Файл предоставлен сторонним GGUF-конвертером; это не оригинальный `model.safetensors` Hugging Face. Исходная модель для конвертации: [`ai-sage/GigaAM-v4@180301a192bb45bc2b2ca122e0d4aab24ffe7a96`](https://huggingface.co/ai-sage/GigaAM-v4/tree/180301a192bb45bc2b2ca122e0d4aab24ffe7a96).

| Формат | Размер | Назначение |
| --- | ---: | --- |
| Q8_0 | 255 076 352 байта, около 244 MiB | загрузка из каталога, обычное использование |
| F32 | 956 411 456 байт, около 912 MiB | сравнение с PyTorch и диагностика |

[Скачать Q8_0](https://huggingface.co/70sh1/gigaam-v4-e2e-rnnt-gguf/resolve/main/gigaam-v4-e2e-rnnt-Q8_0.gguf)

```text
SHA-256 Q8_0
debd6179b9948beba5c60c0944285e577f732610dd50dee1233884e4b46e3e29

SHA-256 F32
6cd32ae7ded4ec470075ac7acb79c248b64818f118c6913a96c4a81ae11cd745
```

Обе суммы проверены по скачанным файлам. Модель использует существующий Silero VAD Vibe; приложение получает его через обычный механизм helper models.

## Сборка приложения

### Получение подготовленной ветки

Если ветка ещё не опубликована в форке, её можно импортировать из переданного `vibe-gigaam-v4.bundle`. Bundle содержит готовый commit поверх базы `0a957b082d862e9e3b53285423bdc7fdf95d9df6`; ваш clone должен содержать эту базу. В существующей рабочей копии с сохранёнными локальными изменениями:

```powershell
git fetch origin
git bundle verify C:/path/to/vibe-gigaam-v4.bundle
git fetch C:/path/to/vibe-gigaam-v4.bundle refs/heads/feat/gigaam-v4:refs/heads/feat/gigaam-v4
git switch feat/gigaam-v4
```

Замените `C:/path/to/` фактическим каталогом скачанного файла. Эти команды не используют force и не заменяют существующую ветку. После импорта можно сразу собирать приложение; публикация в ваш форк выполняется обычной командой:

```powershell
git push -u origin feat/gigaam-v4
```

Если ветка уже опубликована, её можно клонировать командой из следующего раздела.

### Подготовка Windows

Нужны Git, Rust со стандартной целью `x86_64-pc-windows-msvc`, Visual Studio Build Tools с компонентом Desktop development with C++ и Windows SDK, LLVM/libclang для bindgen, Node.js, pnpm, uv и chore. WebView2 нужен для запуска приложения. Используйте терминал, в котором доступны MSVC и Cargo; после установки инструментов откройте его заново.

Основная инструкция проекта: [BUILDING.md](BUILDING.md). Для этой ветки требуется именно локальная сборка сервера.

Для нового clone опубликованной ветки:

```powershell
git clone --branch feat/gigaam-v4 https://github.com/Supercili0usMe/vibe.git
cd vibe
```

В корне рабочей копии после переключения на ветку:

```powershell
chore setup
chore server-build
cd desktop
pnpm install --frozen-lockfile
pnpm exec tauri dev
```

Если репозиторий уже скачан, вместо повторного клонирования:

```powershell
git fetch origin
git switch --track origin/feat/gigaam-v4
```

`chore setup` подготавливает sidecars, в том числе ffmpeg. Затем `chore server-build` собирает новый `vibe-server` и кладёт его в `desktop/src-tauri/binaries/` под именем нужной платформы. Запуск Tauri после этого использует локальный сервер. Одного обновления frontend или каталога недостаточно.

Для установщика Windows из каталога `desktop`:

```powershell
pnpm exec tauri build --bundles nsis --config ../plans/gigaam-v4/tauri-local.json
```

Конфигурация `tauri-local.json` отключает создание подписанных updater artifacts, для которых нужны ключи проекта. Она не подписывает установщик и не меняет настройки сервиса обновлений. Установка обычного upstream-обновления Vibe заменит эту сборку; для сохранения GigaAM обновляйте и пересобирайте ветку форка.

### Подготовка macOS

Нужны Xcode/Command Line Tools с macOS SDK, Rust, Git, Node.js, pnpm, uv и chore. На Apple Silicon используйте нативный ARM64 toolchain. Порядок `chore setup` → `chore server-build` → `pnpm exec tauri dev` такой же, как на Windows.

Для локального приложения и DMG из каталога `desktop`:

```bash
pnpm exec tauri build --bundles app,dmg --config ../plans/gigaam-v4/tauri-local.json
```

Наличие Metal backend в общей библиотеке не означает, что GigaAM уже проверена на вашем GPU. Сначала выполните CPU smoke ниже; отдельно сравните режим с GPU на своей машине.

## Запуск

1. Откройте настройки моделей в собранном Vibe.
2. Загрузите и выберите **GigaAM v4 E2E RNN-T**.
3. Загрузите запись или остановите запись разговора в Vibe.
4. Дождитесь транскрипции. Длинное аудио делится по VAD на регионы до 25 секунд с перекрытием; 25 секунд — предел одного графа, а не всего файла.
5. Для итогов включите существующую задачу Summary и выберите подключение к LLM в настройках AI. Либо экспортируйте/скопируйте готовый текст.

Эта ветка не добавляет отдельное подключение ChatGPT и не требует его для ASR. Настройки LLM и автоматического запуска summary работают независимо от выбранного движка распознавания.

### Сервер без desktop

Из корня репозитория:

```bash
cd server
chore fetch-libs
cargo build --locked --release -p vibe-server
```

Пример CPU-запуска; замените пути своими. В PowerShell используйте `./target/release/vibe-server.exe` и одну строку команды:

```bash
./target/release/vibe-server transcribe /path/model.gguf /path/meeting.wav \
  --vad-model /path/ggml-silero-v6.2.0.bin --language ru --no-gpu --threads 1
```

CLI принимает обычные аудиофайлы через общий audio pipeline Vibe. Низкоуровневый пример `gigaam-rs/examples/transcribe.rs` принимает только mono WAV 16 kHz и нужен прежде всего для проверки численного совпадения.

## Проверки

Обычные тесты без больших моделей:

```bash
cd server
cargo test --locked --release -p gigaam-rs -p vibe-server
```

Реальный CPU smoke на Q8, русской и английской записи, включая VAD и серверные callbacks, выполняет [gigaam_native_001.py](../plans/gigaam-v4/gigaam_native_001.py). Он проверяет SHA-256 скачанных файлов и падает при отсутствующих или повреждённых данных. Workflow [gigaam-native.yml](../.github/workflows/gigaam-native.yml) запускает эти проверки на Linux, Windows MSVC и macOS ARM64. Добавленный workflow сам по себе не является подтверждением успешного запуска на каждой платформе: смотрите результаты Actions для конкретного commit.

Из корня репозитория после сборки сервера и примера:

```bash
cargo build --manifest-path server/Cargo.toml --locked --release -p gigaam-rs --example transcribe
uv run plans/gigaam-v4/gigaam_native_001.py prepare --assets server/target/gigaam-assets
uv run plans/gigaam-v4/gigaam_native_001.py smoke --assets server/target/gigaam-assets
```

Сравнение CPU F32 с официальным PyTorch выполняет [gigaam_v4_002.py](../plans/gigaam-v4/gigaam_v4_002.py); параметры и воспроизводимый порядок приведены в [gigaam_v4_002.md](../plans/gigaam-v4/gigaam_v4_002.md). Оно проверяет текст, токены, emission frames, log-mel и выход энкодера. В [GIGAAM_VALIDATION.md](GIGAAM_VALIDATION.md) записаны фактически выполненные проверки и их ограничения.

## Границы поддержки

- Поддерживается только **v4 E2E RNN-T** с указанной GGUF-схемой. v3, CTC и raw-head намеренно отклоняются с ошибкой.
- Режим — обработка записанного аудио. Непрерывное распознавание поступающих PCM-фреймов в реальном времени не реализовано. Выдача готовых сегментов во время обработки файла остаётся доступной.
- Выбор `ru`, `en` или `auto` проверяет допустимость запроса, но не принуждает bilingual-модель выдавать конкретный язык и не возвращает отдельный результат language detection.
- Перевод и текстовый prompt этой ASR-моделью не поддерживаются.
- Отметки слов получены из RNN-T emission frames с шагом 40 мс. Это не forced alignment. Конец последнего интервала ограничивается длительностью записи.
- В местах разделения длинного аудио возможны повторы или пропуски слов из-за изменения контекста. Удаление перекрывающихся временных кадров не гарантирует идеального текстового стыка.
- Отмена ожидает завершения текущего прохода VAD либо текущего графа энкодера, после чего прекращает работу. Во время RNN-T decoding отмена проверяется регулярно.
- GPU использует общий механизм GGML и CPU fallback. Скорость, потребление памяти и корректность на конкретных Vulkan/Metal устройствах требуют отдельной проверки. Локальные CPU smoke не являются GPU-тестами.
