"""Пользовательские словари предобработки текста: YAML вместо SQLite.

Раньше словари хранились в SQLite (libs/sql_db.py, файл tts.db в рабочем
каталоге контейнера — данные терялись при пересборке). Теперь это один
YAML-файл в каталоге конфигурации Home Assistant: /config на хосте
монтируется в add-on как /homeassistant (map: config:rw в config.yaml),
поэтому файл виден и редактируется штатными средствами HA — File Editor,
Studio Code Server, Samba или git-репозиторий конфигурации:

  /config/wyoming_tts.yaml

Структура файла:

  exc_abrs:   список аббревиатур-исключений — НЕ читаются по буквам
              (иначе каждое слово из 2–5 заглавных букв произносится
              буквами через pronunciation_map);
  cust_dict:  слово/аббревиатура из текста -> как произносить.

Файл создаётся с закомментированными примерами при первом запуске.
Значения читаются при старте сервера — изменения применяются после
перезапуска add-on. Путь переопределяется переменной окружения
TTS_DICT_FILE (используется в тестах).
"""

import logging
import os
from pathlib import Path
from libs.utils import models_path

import yaml

logger = logging.getLogger(__name__)

# /homeassistant в контейнере — это /config Home Assistant
#DICT_FILE = Path(os.environ.get("TTS_DICT_FILE", "/homeassistant/wyoming_tts.yaml"))
DICT_FILE = models_path / "wyoming_tts.yaml"

_TEMPLATE = """\
# =====================================================================
# Словари предобработки текста для Wyoming TTS.
# Изменения вступают в силу после перезапуска add-on.
# =====================================================================

# Аббревиатуры-исключения: слова из 2-5 ЗАГЛАВНЫХ букв, которые НЕ нужно
# читать по буквам (они произносятся как написаны, строчными буквами).
# Пример:
#   exc_abrs:
#     - ЗПТ
#     - ТПТ
exc_abrs: []

# Пользовательские слова: точная замена текста перед синтезом.
# Ключ — как слово встречается в тексте, значение — как произносить.
# (Для слов из 2-5 заглавных букв используйте exc_abrs — их обработка
# идёт раньше.) Пример:
#   cust_dict:
#     снт: "эс эн тэ"
#     "X5": "икс пять"
cust_dict: {}
"""


def _create_template(path: Path) -> bool:
    """Создать файл словарей с примерами (если каталог доступен)."""
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(_TEMPLATE, encoding="utf-8")
        logger.info(
            "Создан файл словарей %s (заполните при желании; "
            "изменения применяются после перезапуска)",
            path,
        )
        return True
    except OSError as e:
        logger.warning("Не удалось создать файл словарей %s: %s", path, e)
        return False


def _load() -> tuple[set[str], dict[str, str]]:
    """Прочитать exc_abrs и cust_dict; при проблемах — пустые словари."""
    path = Path(DICT_FILE)
    try:
        if not path.exists():
            _create_template(path)
            return set(), {}
        data = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
        if not isinstance(data, dict):
            raise ValueError("ожидается YAML-отображение с ключами exc_abrs и cust_dict")
    except Exception as e:  # noqa: BLE001 — не роняем сервер из-за словарей
        logger.warning(
            "Словари %s не прочитаны (%s) — предобработка идёт без них", path, e
        )
        return set(), {}

    raw_abrs = data.get("exc_abrs") or []
    raw_dict = data.get("cust_dict") or {}
    if not isinstance(raw_abrs, list) or not isinstance(raw_dict, dict):
        logger.warning(
            "Неверный формат %s: exc_abrs должен быть списком, cust_dict — "
            "отображением; словари проигнорированы", path
        )
        return set(), {}

    # Аббревиатуры сравниваются в верхнем регистре (см. replace_abbreviations);
    # None/пустые пункты YAML отбрасываются
    exc_abrs = {str(w).strip().upper() for w in raw_abrs if w and str(w).strip()}
    cust_dict = {str(k): str(v) for k, v in raw_dict.items() if k and str(k).strip()}
    logger.info(
        "Словари предобработки: exc_abrs=%d, cust_dict=%d (%s)",
        len(exc_abrs),
        len(cust_dict),
        path,
    )
    return exc_abrs, cust_dict


exc_abrs, cust_dict = _load()
