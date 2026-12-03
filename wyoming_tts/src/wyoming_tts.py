"""Wyoming TTS сервер для Home Assistant add-on.

Запускает Wyoming-сервер синтеза речи и позволяет выбрать движок через
аргументы командной строки (задаются в настройках add-on, см. run-скрипт):

  --model vosk       — VoskTTS из libs.tts.vosk_backend (исходное поведение);
  --model omnivoice  — OmniVoice из libs.tts.omnivoice (голоса voices/*.pt).

Оба движка реализуют единый интерфейс TtsBackend (speakers + synth),
поэтому обработчик протокола общий. Оригинальная логика Vosk-версии
(нормализация текста, карта голосов, потоковая выдача чанками) сохранена.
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

from libs.russian import normalize_russian
from libs.tts.vosk_backend import VoskTTS
from libs.tts_preprocessor import TextParse

# Лениво: from libs.tts.omnivoice import OmniVoiceModel — внутри OmniVoiceBackend,
# чтобы режим Vosk не требовал torch/transformers.

_LOGGER = logging.getLogger(__name__)

SAMPLE_WIDTH = 2  # int16
CHANNELS = 1

# Как в исходной версии: один препроцессор на весь процесс
_PARSER = TextParse(None, None)


def _prepare_text(text: str) -> str:
    """Нормализация русского текста и препроцессинг (как в исходной версии).

    ВАЖНО: normalize_russian разворачивает числа/сокращения словами —
    это нужно обоим движкам. Если для OmniVoice она не нужна, отключите
    здесь.
    """
    text = normalize_russian(text)
    return _PARSER.preprocess(text)


class TtsBackend:
    """Единый интерфейс движка синтеза для Wyoming-обработчика."""

    program_name: str = ""
    program_description: str = ""
    version: str = "1.0"
    languages: list[str] = ["ru-RU"]
    attribution: Attribution = Attribution(name="", url="")

    def __init__(self, default_voice: str | None = None) -> None:
        # имя голоса -> значение, передаваемое в synth движка
        self._voices: dict[str, object] = {}
        self._default_voice = default_voice
        # проверка default_voice выполняется в конструкторах наследников
        # через validate_default_voice() после загрузки списка голосов

    def validate_default_voice(self) -> None:
        """Проверить --voice после загрузки списка голосов."""
        if self._default_voice and self._default_voice not in self._voices:
            _LOGGER.warning(
                "Голос по умолчанию %r не найден, доступно: %r",
                self._default_voice,
                self.voice_names(),
            )
            self._default_voice = None

    def voice_names(self) -> list[str]:
        return list(self._voices)

    def resolve_voice(self, voice_name: str | None) -> object | None:
        """Имя голоса -> внутренний идентификатор; None — голос по умолчанию."""
        name = voice_name or self._default_voice
        if not name:
            return None
        if name not in self._voices:
            _LOGGER.warning(
                "Голос %r не найден в списке %r, использую голос по умолчанию",
                name,
                self.voice_names(),
            )
            return None
        return self._voices[name]

    def synth(
        self, text: str, voice: str | None, language: str | None = None
    ) -> tuple[np.ndarray, int]:
        """Синтез. Возвращает (int16 PCM, частота дискретизации)."""
        raise NotImplementedError


class VoskBackend(TtsBackend):
    """VoskTTS из libs.tts.vosk_backend — логика исходной версии."""

    program_name = "vosk-tts"
    program_description = "Local Vosk TTS (ONNX)"
    version = "0.10"
    languages = ["ru-RU"]
    attribution = Attribution(name="Vosk", url="https://alphacephei.com/vosk/")

    def __init__(self, model_ver: int, default_voice: str | None = None) -> None:
        super().__init__(default_voice)
        self._tts = VoskTTS(model_ver=model_ver)
        self._sample_rate = 22050

        # Карта "имя голоса -> speaker_id" (логика исходной версии)
        for key, value in self._tts.speakers_list():
            if isinstance(key, int) or (isinstance(key, str) and key.isdigit()):
                sid, name = int(key), str(value)
            else:
                sid, name = int(value), str(key)
            self._voices[name] = sid

        if not self._voices:
            self._voices["vosk-ru"] = 0

        self.validate_default_voice()

    def synth(self, text, voice, language=None):
        speaker_id = self.resolve_voice(voice)
        if speaker_id is None:
            speaker_id = 0

        prepared = _prepare_text(text)
        audio = self._tts.synth_audio(prepared, speaker_id=speaker_id)
        return audio, self._sample_rate


class OmniVoiceBackend(TtsBackend):
    """OmniVoice (PyTorch): голоса — файлы models_path/OmniVoice/voices/*.pt."""

    program_name = "omnivoice-tts"
    program_description = "Local OmniVoice TTS (PyTorch)"
    version = "0.2.1"
    languages = ["ru-RU", "en-US"]
    attribution = Attribution(
        name="OmniVoice", url="https://github.com/k2-fsa/OmniVoice"
    )

    def __init__(
        self,
        device: str = "auto",
        speed: float = 1.0,
        default_voice: str | None = None,
    ) -> None:
        super().__init__(default_voice)

        # Ленивый импорт: torch/transformers тяжёлые и нужны только здесь.
        # Если ваш OmniVoice лежит в другом модуле — поправьте путь импорта.
        from libs.tts.omnivoice import OmniVoiceModel

        kwargs: dict[str, str] = {}
        if device in ("cpu", "cuda"):
            # from_pretrained принимает device -> device_map
            kwargs["device_map"] = device
        # device="auto": библиотека сама выберет cuda/mps/cpu

        self._tts = OmniVoiceModel.from_pretrained(**kwargs)
        self._speed = speed
        self._sample_rate = int(self._tts.sampling_rate)

        # Имена голосов — это имена файлов voices/<имя>.pt
        for name in self._tts.speakers_list():
            self._voices[str(name)] = str(name)

        if not self._voices:
            _LOGGER.warning(
                "Не найдено ни одного голоса в voices/ — синтез пойдёт "
                "с авто-выбором голоса моделью"
            )

        self.validate_default_voice()

    def synth(self, text, voice, language=None):
        speaker = self.resolve_voice(voice)
        lang = (language or "ru").split("-")[0]

        prepared = _prepare_text(text)
        audio, rate = self._tts.synth_audio(
            prepared,
            speaker=speaker,
            language=lang,
            speed=self._speed,
        )
        return np.asarray(audio, dtype=np.int16), int(rate)


def create_backend(args: argparse.Namespace) -> TtsBackend:
    """Создать движок по CLI-аргументам (выбор модели из настроек add-on)."""
    if args.model == "vosk":
        backend: TtsBackend = VoskBackend(
            model_ver=args.vosk_model_ver, default_voice=args.voice or None
        )
    elif args.model == "omnivoice":
        backend = OmniVoiceBackend(
            device=args.device,
            speed=args.speed,
            default_voice=args.voice or None,
        )
    else:
        raise ValueError(f"Неизвестный движок TTS: {args.model}")

    _LOGGER.info(
        "Движок %s загружен. Голоса: %r",
        args.model,
        backend.voice_names() or "нет (авто)",
    )
    return backend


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
                        description=self.backend.program_description,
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
            language = getattr(voice, "language", None) if voice else None

            try:
                audio, rate = await asyncio.to_thread(
                    self.backend.synth,
                    synth_req.text,
                    voice_name,
                    language,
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
    # Загрузка модели может занимать минуты — выносим из event loop
    backend = await asyncio.to_thread(create_backend, args)

    _LOGGER.info("[START] URI: %s", args.uri)
    server = AsyncServer.from_uri(args.uri)
    await server.run(lambda reader, writer: TtsEventHandler(reader, writer, backend))


def get_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Wyoming TTS server (Vosk / OmniVoice)")
    parser.add_argument(
        "--uri",
        default="tcp://0.0.0.0:10200",
        help="Адрес Wyoming-сервера (tcp://host:port)",
    )
    parser.add_argument(
        "--model",
        choices=("vosk", "omnivoice"),
        default="vosk",
        help="Движок синтеза (выбор модели в настройках add-on)",
    )
    parser.add_argument(
        "--vosk-model-ver",
        type=int,
        default=2,
        help="Версия модели VoskTTS (model_ver, как в libs.tts.vosk_backend)",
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
        help="Скорость речи OmniVoice (>1 быстрее, <1 медленнее)",
    )
    parser.add_argument(
        "--device",
        choices=("auto", "cpu", "cuda"),
        default="auto",
        help="Устройство для OmniVoice",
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
