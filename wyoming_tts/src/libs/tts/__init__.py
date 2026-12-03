import gc

import numpy as np
import torch
from dataclasses import dataclass
from typing import Optional, Type

from libs.utils import models_path

device = "cuda" if torch.cuda.is_available() else "cpu"

# Маппинг версий на модули и классы бэкендов
BACKEND_MAP = {
    (1, 2): ("libs.tts.vosk_backend", "VoskTTS", {"ver": None}),
    (3, 4): ("libs.tts.silero_backend", "SileroTTS", {"ver": None}),
    7:      ("libs.tts.teratts_backend", "TerraTTS", {"device": device}),
    8:      ("libs.tts.voxcpm_backend", "VoxCPM_TTS", {}),
    9:      ("libs.tts.omnivoice_backend", "OmniVoiceTTS", {}),
    10:     ("libs.tts.pocket_tts_backend", "PocketTTS", {}),
}

@dataclass(frozen=True)
class TTSModelName:
    display_name: str
    module_path: str
    class_name: str
    _cls: Optional[Type] = None  # кэш импортированного класса

    @property
    def cls(self) -> Type:
        if self._cls is None:
            import importlib
            module = importlib.import_module(self.module_path)
            object.__setattr__(self, "_cls", getattr(module, self.class_name))
        return self._cls

TTS_REGISTRY: dict[int, TTSModelName] = {
    1:  TTSModelName("Vosk 0.9 (5 голосов)",              "libs.tts.vosk_backend",      "VoskTTS"),
    2:  TTSModelName("Vosk 0.10 (dev. 56 голосов)",       "libs.tts.vosk_backend",      "VoskTTS"),
    3:  TTSModelName("Silero v5 (5 голосов)",             "libs.tts.silero_backend",    "SileroTTS"),
    4:  TTSModelName("Silero v5_cis (60 голосов)",        "libs.tts.silero_backend",    "SileroTTS"),
    5:  TTSModelName("Misha24-10 (F5-TTS)",               "libs.tts.f5_backend",        "F5_TTS"),
    6:  TTSModelName("ESpeech-TTS (F5-TTS)",              "libs.tts.f5_backend",        "F5_TTS"),
    7:  TTSModelName("TeraTTSv2 (10 голосов)",            "libs.tts.teratts_backend",   "TerraTTS"),
    8:  TTSModelName("VoxCPM",                            "libs.tts.voxcpm_backend",    "VoxCPM_TTS"),
    9:  TTSModelName("OmniVoice",                         "libs.tts.omnivoice_backend", "OmniVoiceTTS"),
    10: TTSModelName("PocketTTS",                         "libs.tts.pocket_tts_backend","PocketTTS"),
}


class TTSModel:
    def __init__(self):
        self.model = None
        self.ver = None
        self.device = torch.device(device)

    def load(self, ver):
        if self.model is not None:
            del self.model
            self.model = None
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            gc.collect()

        self.ver = ver

        try:
            self.model = TTS_REGISTRY[ver].cls(ver)
            return ver, "Модель успешно загружена!"
        except Exception as e:
            return None, f"Ошибка инициализации: {e}"

    def synth_audio(self, text, speaker_id=1, **kwargs):
        
        return self.model.synth_audio( text, speaker_id, **kwargs )

    def speakers_list(self):
        if self.model.speakers is not None:
            return sorted(self.model.speakers)
        return []


synth = TTSModel()
