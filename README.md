# Wyoming TTS add-on для Home Assistant

Add-on (приложение) в стиле [app-whisper](https://github.com/home-assistant/app-whisper),
который запускает собственный Wyoming-сервер TTS `wyoming_tts` и даёт выбирать
модель синтеза в настройках. Загрузка моделей идёт через класс `TTSModel`
из `libs/tts/__init__.py` (реестр `TTS_REGISTRY`):

| Ключ | Модель | Голоса |
| --- | --- | --- |
| `vosk_09` | Vosk 0.9 (ONNX) | 5 |
| `vosk_10` | Vosk 0.10 dev | 56 |
| `silero5` | Silero v5 | 5 |
| `silero5_kis` | Silero v5_cis | 60 |
| `teratts` | TeraTTSv2 | 10 |
| `pocket_tts` | PocketTTS | `voices/*.safetensors` |

## Структура репозитория

```
wyoming-tts-addon/
├── repository.yaml          ← манифест репозитория add-on'ов
└── wyoming_tts/             ← сам add-on
    ├── config.yaml          ← имя, версия, НАСТРОЙКИ (model: список из 6 моделей)
    ├── build.yaml           ← базовые образы HA для amd64/aarch64
    ├── Dockerfile           ← окружение: python venv, wyoming, torch (CPU), onnxruntime
    ├── requirements.txt     ← зависимости (сверьте с вашим libs/)
    ├── DOCS.md              ← документация add-on (видна в HA)
    ├── src/
    │   ├── wyoming_tts.py   ← СЕРВЕР: выбор модели через CLI-флаг --model
    │   └── libs/            ← ваш проект: utils.py + tts/ (TTSModel и бэкенды)
    └── rootfs/etc/s6-overlay/
        └── s6-rc.d/wyoming-tts/run   ← стартовый скрипт (bashio → флаги CLI)
```

## Перед сборкой

1. **Сверьте `requirements.txt`** с фактическими зависимостями бэкендов
   (onnxruntime, tokenizers — vosk/teratts; huggingface_hub, pyyaml —
   pocket_tts; requests, librosa — libs/utils.py).
2. **Путь к моделям**: `models_path = Path("/share/wyoming_tts")` в
   `libs/utils.py` — `/share` проброшен в контейнер и переживает пересборку.
   Модели скачиваются автоматически при первом запуске выбранной модели.
3. При необходимости поправьте теги базовых образов в `build.yaml`
   (`ghcr.io/home-assistant/{amd64|aarch64}-base-debian`) и
   `name/maintainer` в `repository.yaml`.

## Установка в Home Assistant

- Через магазин дополнений: *Settings → Add-ons → Add-on Store → ⋮ →
  Repositories* → добавить URL репозитория `diger/wyoming-tts-addon`.
- Или для разработки: скопировать `wyoming_tts/` в `/addons` на хосте HA OS.

После установки: выбрать **Модель** (выпадающий список из 6 моделей), при
желании — голос по умолчанию и скорость, запустить. Подключение: интеграция
**Wyoming** (обычно находится автоматически) → в пайплайне помощника выбрать
TTS-движок. Порт сервера — `10200/tcp` (проброшен на хост).

## Как это работает

- `config.yaml` объявляет опцию `model` со схемой
  `list(vosk_09|vosk_10|silero5|silero5_kis|teratts|pocket_tts)` — в UI add-on
  появляется выпадающий список моделей.
- `rootfs/.../s6-rc.d/wyoming-tts/run` читает опции через `bashio::config` и
  формирует аргументы: `--model`, `--voice`, `--speed`, `--log-level`.
- `src/wyoming_tts.py` через `TTSModel.load(ver)` загружает модель,
  соответствующую выбранному ключу (номер в `TTS_REGISTRY`), приводит голоса
  разных бэкендов к общему виду (vosk — speaker_id, остальные — имя голоса),
  отвечает на Wyoming `describe` (список голосов) и `synthesize` (стриминг
  PCM чанками).
- `HEALTHCHECK` в Dockerfile проверяет живость сервера командой `describe`.
