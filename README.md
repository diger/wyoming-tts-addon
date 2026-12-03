# Wyoming TTS add-on для Home Assistant

Add-on (приложение) в стиле [app-whisper](https://github.com/home-assistant/app-whisper),
который запускает собственный Wyoming-сервер TTS `wyoming_tts` и даёт выбирать
модель синтеза в настройках: **Vosk** (ONNX) или **OmniVoice** (PyTorch,
клонирование голосов `voices/*.pt`).

## Структура репозитория

```
wyoming-tts-addon/
├── repository.yaml          ← манифест репозитория add-on'ов
└── wyoming_tts/             ← сам add-on
    ├── config.yaml          ← имя, версии, НАСТРОЙКИ (model: vosk|omnivoice) и schema
    ├── build.yaml           ← базовые образы HA для amd64/aarch64
    ├── Dockerfile           ← окружение: python venv, wyoming, torch (CPU), vosk
    ├── requirements.txt     ← зависимости (сверьте с вашим libs/)
    ├── DOCS.md              ← документация add-on (видна в HA)
    ├── src/
    │   ├── wyoming_tts.py   ← СЕРВЕР: выбор движка через CLI-флаг --model
    │   └── libs/            ← сюда копируется ваш проект (см. README.txt внутри)
    └── rootfs/etc/s6-overlay/
        └── s6-rc.d/wyoming-tts/run   ← стартовый скрипт (bashio → флаги CLI)
```

## Что сделать перед сборкой

1. **Скопировать свой код** в `wyoming_tts/src/libs/` (раскладка — в
   `wyoming_tts/src/libs/README.txt`): `russian.py`, `tts_preprocessor.py`,
   `utils.py`, `tts/vosk_backend.py`, `tts/omnivoice/` (ваш загруженный
   `__init__.py` с `OmniVoiceModel` + его `utils/`).
2. **Сверить `requirements.txt`** с фактическими зависимостями вашего
   `vosk_backend.py` (vosk / onnxruntime / …) и `omnivoice/` (librosa и т.п.).
3. **Указать путь к моделям**: в `libs/utils.py` поставить
   `models_path = Path("/share/wyoming_tts")` — `/share` проброшен в контейнер
   и переживает пересборку (подробности в `wyoming_tts/DOCS.md`).
4. При необходимости поправить теги базовых образов в `build.yaml`
   (`ghcr.io/home-assistant/{amd64|aarch64}-base-debian`) под актуальные
   версии и заменить `name/maintainer` в `repository.yaml`.

## Установка в Home Assistant

- Через магазин дополнений: *Settings → Add-ons → Add-on Store → ⋮ →
  Repositories* → добавить URL вашего git-репозитория с этой папкой.
- Или для разработки: скопировать `wyoming_tts/` в `/addons` на хосте HA OS.

После установки: выбрать **Модель** (`vosk` / `omnivoice`), при желании —
голос по умолчанию и скорость, запустить. Подключение: интеграция
**Wyoming** (обычно находится автоматически) → в пайплайне помощника выбрать
TTS-движок. Порт сервера — `10200/tcp` (проброшен на хост).

## Как это работает

- `config.yaml` объявляет опцию `model` со схемой `list(vosk|omnivoice)` — в UI
  add-on появляется выпадающий список моделей.
- `rootfs/.../s6-rc.d/wyoming-tts/run` читает опции через `bashio::config` и
  формирует аргументы: `--model`, `--voice`, `--speed`, `--device`,
  `--vosk-model-ver`, `--log-level`.
- `src/wyoming_tts.py` создаёт выбранный движок (`VoskBackend` /
  `OmniVoiceBackend`, у обоих единый интерфейс `TtsBackend`), отвечает на
  Wyoming `describe` (список голосов) и на `synthesize` (стриминг PCM чанками).
- `HEALTHCHECK` в Dockerfile проверяет живость сервера командой `describe`.
