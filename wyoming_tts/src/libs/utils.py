"""Общие утилиты: каталог моделей и загрузка файлов по HTTP.

Каталог моделей — /data, постоянное хранилище самого add-on
(«пользовательское пространство»): Supervisor сохраняет его между
перезапусками и обновлениями, отдельный проброс /share больше не нужен.
Каталог models исключён из бэкапов HA через backup_exclude в config.yaml
(модели весят гигабайты и перекачиваются автоматически).
"""

import logging
from pathlib import Path

import requests

logger = logging.getLogger(__name__)

models_path = Path("/data/models")


def download_model(model_url, target_path):
    # Преобразуем target_path в Path если это еще не Path
    if not isinstance(target_path, Path):
        target_path = Path(target_path)
    # Проверяем, существует ли файл
    if target_path.exists():
        return True, False

    try:
        # (connect, read): read считается между чанками, поэтому большим
        # моделям (сотни МБ) хватает и медленного соединения
        response = requests.get(model_url, stream=True, timeout=(10, 60))
        response.raise_for_status()
        expected_size = int(response.headers.get('content-length', 0))

        # Создаем родительские директории если их нет
        target_path.parent.mkdir(parents=True, exist_ok=True)

        with open(target_path, 'wb') as f:
            for chunk in response.iter_content(chunk_size=8192):
                f.write(chunk)

        actual_size = target_path.stat().st_size
        if actual_size > 0 and (expected_size == 0 or actual_size == expected_size):
            return True, True
        else:
            if target_path.exists():
                target_path.unlink()
            return None, 'Error: Размер неверный!'

    except Exception as e:
        if target_path.exists():
            target_path.unlink()
        logger.error("Ошибка загрузки %s: %s", model_url, e)
        return None, f'Error: {e}'
