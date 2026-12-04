"""Wyoming TTS сервер для Home Assistant add-on.

Синтез выполняется одной из моделей, перечисленных в TTS_REGISTRY
(libs/tts/__init__.py); выбор модели передаётся через аргументы командной
строки (задаются в настройках add-on, см. run-скрипт):

  --model vosk_09|vosk_10|silero5|silero5_kis|teratts|pocket_tts

Загрузка модели и синтез идут через класс TTSModel из libs.tts,
который инкапсулирует бэкенды VoskTTS / SileroTTS / TerraTTS / PocketTTS.
"""

import argparse
import asyncio
import logging

import numpy as np
from wyoming.audio import AudioChunk, AudioStart, AudioStop
from wyoming.event import Event
from wyoming.info import Attribution, Describe, Info, TtsProgram, TtsVoice
from wyoming.server import AsyncEventHandler, AsyncServer
from wyoming.tts import Synthesize

from libs.tts import TTSModel, TTS_REGISTRY
from libs.text import normalize_russian

_LOGGER = logging.getLogger(__name__)

SAMPLE_WIDTH = 2  # int16
CHANNELS = 1

# Ключ модели из настроек add-on -> номер в TTS_REGISTRY
MODEL_IDS = {
    "vosk_09": 1,      # Vosk 0.9 (5 голосов)
    "vosk_10": 2,      # Vosk 0.10 (dev. 56 голосов)
    "silero5": 3,      # Silero v5 (5 голосов)
    "silero5_kis": 4,  # Silero v5_cis (60 голосов)
    "teratts": 5,      # TeraTTSv2 (10 голосов)
    "pocket_tts": 6,   # PocketTTS
}

# Атрибуция по источникам загрузки моделей (см. код бэкендов)
ATTRIBUTIONS = {
    "vosk_09": Attribution(name="Vosk", url="https://alphacephei.com/vosk/"),
    "vosk_10": Attribution(name="Vosk", url="https://alphacephei.com/vosk/"),
    "silero5": Attribution(name="Silero", url="https://models.silero.ai"),
    "silero5_kis": Attribution(name="Silero", url="https://models.silero.ai"),
    "teratts": Attribution(name="TeraTTS", url="https://myfreenet.ru"),
    "pocket_tts": Attribution(
        name="PocketTTS", url="https://huggingface.co/genvoice/xVibePocketTTS"
    ),
}


class TtsBackend:
    """Обёртка над TTSModel для Wyoming-обработчика.

    Приводит голоса всех бэкендов к единому виду «имя голоса ->
    значение для synth_audio»: у vosk это speaker_id (int, speakers =
    [(имя, id), ...]), у silero/teratts/pocket_tts — имя голоса (str,
    speakers = [имена]).
    """

    program_name = "wyoming-tts"
    version = "1.0"
    languages = ["ru-RU"]

    def __init__(
        self,
        model_key: str,
        default_voice: str | None = None,
        speed: float = 1.0,
    ) -> None:
        if model_key not in MODEL_IDS:
            raise ValueError(
                f"Неизвестная модель {model_key!r}; доступно: {sorted(MODEL_IDS)}"
            )

        self.model_key = model_key
        self._ver = MODEL_IDS[model_key]
        self.attribution = ATTRIBUTIONS[model_key]
        self.display_name = TTS_REGISTRY[self._ver].display_name
        self._speed = speed

        # Загрузка выбранной модели (может скачивать модель при первом
        # запуске — вызывать через asyncio.to_thread, см. run_server)
        self.tts = TTSModel()
        loaded_ver, message = self.tts.load(self._ver)
        if loaded_ver is None:
            raise RuntimeError(f"Модель {model_key!r}: {message}")

        # Карта голосов из атрибута .speakers бэкенда (по нему же работает
        # TTSModel.speakers_list(), так что это часть контракта бэкендов)
        self._voices: dict[str, object] = {}
        for item in self.tts.model.speakers or []:
            if isinstance(item, (tuple, list)) and len(item) == 2:
                first, second = item
                if isinstance(first, int) or (
                    isinstance(first, str) and first.isdigit()
                ):
                    # формат (id, имя)
                    name, value = str(second), int(first)
                else:
                    # формат (имя, id) — vosk speaker_id_map
                    name, value = str(first), second
                self._voices[name] = value
            else:
                name = str(item)
                self._voices[name] = name
        self._voices = dict(sorted(self._voices.items()))

        # Голос по умолчанию: --voice, иначе первый из списка
        # (для teratts/pocket_tts имя голоса обязательно)
        self._default_voice: str | None = None
        if default_voice:
            if default_voice in self._voices:
                self._default_voice = default_voice
            else:
                _LOGGER.warning(
                    "Голос по умолчанию %r не найден, доступно: %r",
                    default_voice,
                    self.voice_names(),
                )
        if self._default_voice is None and self._voices:
            self._default_voice = self.voice_names()[0]

        _LOGGER.info(
            "Модель %s загружена: %s. Голоса (%d): %r",
            model_key,
            self.display_name,
            len(self._voices),
            self.voice_names() or "нет (голос движка по умолчанию)",
        )

    def voice_names(self) -> list[str]:
        return list(self._voices)

    def resolve_voice(self, voice_name: str | None) -> object | None:
        """Имя голоса из запроса -> значение для synth_audio."""
        name = voice_name or self._default_voice
        if not name:
            return None
        if name not in self._voices:
            _LOGGER.warning(
                "Голос %r не найден в списке %r, использую %r",
                name,
                self.voice_names(),
                self._default_voice,
            )
            name = self._default_voice
            if not name:
                return None
        return self._voices[name]

    def synth(
        self, text: str, voice: str | None, language: str | None = None
    ) -> tuple[np.ndarray, int]:
        """Синтез. Возвращает (int16 PCM, частота дискретизации).
        language пока не используется — все модели русскоязычные.
        """
        speaker = self.resolve_voice(voice)
        kwargs: dict[str, float] = {}
        if self._speed and self._speed != 1.0:
            # vosk и pocket_tts принимают speed; silero и teratts
            # игнорируют **kwargs
            kwargs["speed"] = self._speed
        text = normalize_russian(text)
        audio, rate = self.tts.synth_audio(text, speaker, **kwargs)
        return np.asarray(audio, dtype=np.int16), int(rate)


def create_backend(args: argparse.Namespace) -> TtsBackend:
    """Загрузить модель, выбранную в настройках add-on."""
    return TtsBackend(
        args.model,
        default_voice=args.voice or None,
        speed=args.speed,
    )


async def stream_audio(handler: AsyncEventHandler, audio: np.ndarray, rate: int) -> None:
    """Выдать int16 PCM в Wyoming-поток чанками ~0.5 сек."""
    audio = np.ascontiguousarray(audio, dtype=np.int16).reshape(-1)
    audio_bytes = audio.tobytes()
    chunk_bytes = rate * SAMPLE_WIDTH * CHANNELS // 2

    await handler.write_event(
        AudioStart(rate=rate, width=SAMPLE_WIDTH, channels=CHANNELS).event()
    )
    for offset in range(0, len(audio_bytes), chunk_bytes):
        await handler.write_event(
            AudioChunk(
                audio=audio_bytes[offset : offset + chunk_bytes],
                rate=rate,
                width=SAMPLE_WIDTH,
                channels=CHANNELS,
            ).event()
        )
    await handler.write_event(AudioStop().event())


class TtsEventHandler(AsyncEventHandler):
    """Обработчик Wyoming-протокола (Describe / Synthesize)."""

    def __init__(self, reader, writer, backend: TtsBackend) -> None:
        super().__init__(reader, writer)
        self.backend = backend

    async def handle_event(self, event: Event) -> bool:
        if Describe.is_type(event.type):
            voices = [
                TtsVoice(
                    name=name,
                    description=name,
                    languages=self.backend.languages,
                    attribution=self.backend.attribution,
                    installed=True,
                    version=self.backend.version,
                )
                for name in self.backend.voice_names()
            ]

            info = Info(
                tts=[
                    TtsProgram(
                        name=self.backend.program_name,
                        description=self.backend.display_name,
                        attribution=self.backend.attribution,
                        installed=True,
                        version=self.backend.version,
                        voices=voices,
                    )
                ]
            )
            await self.write_event(info.event())
            return True

        if Synthesize.is_type(event.type):
            synth_req = Synthesize.from_event(event)

            voice = getattr(synth_req, "voice", None)
            voice_name = voice.name if (voice and voice.name) else None

            try:
                audio, rate = await asyncio.to_thread(
                    self.backend.synth,
                    synth_req.text,
                    voice_name,
                )
                await stream_audio(self, audio, rate)
            except Exception:
                _LOGGER.exception("[SYNTHESIZE] Ошибка синтеза")

            return True

        _LOGGER.warning(
            "[EVENT] Неизвестный тип события: %r (data=%r)",
            event.type,
            event.data,
        )
        return True


async def run_server(args: argparse.Namespace) -> None:
    # Загрузка модели может занимать минуты (при первом запуске —
    # скачивание) — выносим из event loop
    backend = await asyncio.to_thread(create_backend, args)

    _LOGGER.info("[START] URI: %s", args.uri)
    server = AsyncServer.from_uri(args.uri)
    await server.run(lambda reader, writer: TtsEventHandler(reader, writer, backend))


def get_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Wyoming TTS server (Vosk / Silero / TeraTTS / PocketTTS)"
    )
    parser.add_argument(
        "--uri",
        default="tcp://0.0.0.0:10200",
        help="Адрес Wyoming-сервера (tcp://host:port)",
    )
    parser.add_argument(
        "--model",
        choices=tuple(MODEL_IDS),
        default="silero5",
        help="Модель синтеза из TTS_REGISTRY (выбор в настройках add-on)",
    )
    parser.add_argument(
        "--voice",
        default="",
        help="Голос по умолчанию, если клиент не указал голос в Synthesize",
    )
    parser.add_argument(
        "--speed",
        type=float,
        default=1.0,
        help="Скорость речи (vosk и pocket_tts; >1 быстрее, <1 медленнее)",
    )
    parser.add_argument(
        "--log-level",
        choices=("trace", "debug", "info", "warning", "error"),
        default="info",
        help="Уровень логирования",
    )
    return parser.parse_args()


def main() -> None:
    args = get_args()

    level = logging.DEBUG if args.log_level == "trace" else getattr(
        logging, args.log_level.upper()
    )
    logging.basicConfig(
        level=level,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )

    asyncio.run(run_server(args))


if __name__ == "__main__":
    main()
