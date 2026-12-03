import logging
from pathlib import Path
from typing import Optional, Union

import numpy as np
import torch
import yaml
from huggingface_hub import snapshot_download
from .models.tts_model import TTSModel

from libs.utils import models_path

logger = logging.getLogger(__name__)


class PocketTTS:
    def __init__(self, ver=None):
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.model_ver = "xVibePocketTTS"
        self.model = self.load()
        self.speakers_list_cache = []
        self._load_speakers()
    
    def _load_speakers(self) -> None:
        voices_dir = models_path / self.model_ver / "voices"
        self.speakers_list_cache = []
        
        logger.info(f"voices_dir: {voices_dir}")
        logger.info(f"voices_dir exists: {voices_dir.exists()}")
        
        if voices_dir.exists() and voices_dir.is_dir():
            files = list(voices_dir.glob("*.safetensors"))
            logger.info(f"found .safetensors files: {files}")
            for i, file_path in enumerate(sorted(files)):
                speaker_name = file_path.stem
                self.speakers_list_cache.append([speaker_name, i])
        
        # Если нет файлов, добавляем дефолтный
        if not self.speakers_list_cache:
            self.speakers_list_cache = [["default", 0]]

    def load(self) -> tuple[bool, str]:
        model_path = models_path / self.model_ver
        try:
            if not model_path.exists():
                logger.info(f"Модель не найдена, скачивание с HuggingFace: {self.model_ver}")
                model_path.mkdir(parents=True, exist_ok=True)
                snapshot_download(
                    repo_id="genvoice/xVibePocketTTS",
                    local_dir=str(model_path),
                    local_dir_use_symlinks=False,
                )
                logger.info(f"Модель успешно скачана в {model_path}")

            config_path = model_path / "config.yaml"
            with open(config_path, "r") as f:
                config = yaml.safe_load(f)

            config["weights_path"] = "model/model.safetensors"
            config["flow_lm"]["lookup_table"]["tokenizer_path"] = "model/tokenizer.model"

            with open(config_path, "w") as f:
                yaml.safe_dump(config, f, allow_unicode=True, sort_keys=False)

            model = TTSModel.load_model(
                config=str(config_path),
                temp=0.7,
                sampler_decode_steps=1,
            )
            model.to(self.device)

            return model

        except Exception as e:
            logger.error(f"Ошибка загрузки Pocket TTS: {e}", exc_info=True)
            return f"Ошибка загрузки модели: {e}"

    def get_voice_state(
        self,
        voice: Union[str, Path],
        export_path: Optional[Union[str, Path]] = None,
    ) -> torch.Tensor:

        voice_str = str(voice)
        voices_dir = models_path / self.model_ver / "voices"

        safetensors_file = voices_dir / f"{Path(voice_str).stem}.safetensors"
        if safetensors_file.exists():
            logger.info(f"Загружаем voice state из safetensors: {safetensors_file}")
            state = self.model.get_state_for_audio_prompt(str(safetensors_file))
            if isinstance(state, dict):
                for module_name, module_state in state.items():
                    if isinstance(module_state, dict):
                        for k, v in module_state.items():
                            if torch.is_tensor(v):
                                module_state[k] = v.to(self.device)
            return state

        if Path(voice_str).exists():
            logger.info(f"Получаем voice state из аудио: {voice_str}")
            return self.model.get_state_for_audio_prompt(voice_str)

        logger.warning(f"Голос '{voice_str}' не найден, используем default")
        default_safetensors = voices_dir / "default.safetensors"
        if default_safetensors.exists():
            return self.model.get_state_for_audio_prompt(str(default_safetensors))
        raise FileNotFoundError(f"Не найден голос '{voice_str}' и default")

    def synth_audio(
        self,
        text: str,
        speaker: str,
        speed: float = 1.0,
        noise = None,
        ref_audio: Optional[Union[str, Path]] = None,
        ref_text: str = None,
        **kwargs,
    ) -> tuple[np.ndarray, int]:
        """
        Args:
            text: Текст для синтеза.
            speaker: Имя голоса или индекс из speakers_list()
                     или путь к wav файлу для клонирования.
            speed: Коэффициент скорости.
            ref_audio: Путь к референсному аудио для клонирования голоса.
            ref_text: Текст референсного аудио.
            
        Returns:
            (audio_int16, sample_rate)
        """
        # Определяем путь к voice state
        voices_dir = models_path / self.model_ver / "voices"
        voice_str = str(speaker)
        
        # Если speaker — строка, проверяем что такой голос существует
        if isinstance(speaker, str) and not str(ref_audio or "").strip():
            available = [item[0] for item in self.speakers_list_cache]
            if voice_str not in available:
                voice_str = self.speakers_list_cache[0][0]
                logger.warning(
                    f"Голос '{speaker}' не найден в списке доступных. "
                    f"Используем '{voice_str}'. Доступные: {available}"
                )

        # Определяем путь к сохранённому voice state
        voice_safe_name = Path(voice_str).stem.replace("/", "_").replace("\\", "_")
        safetensors_path = voices_dir / f"{voice_safe_name}.safetensors"

        # Если указан ref_audio, используем его для клонирования
        ref_audio_str = str(ref_audio).strip() if ref_audio is not None else ""
        if ref_audio_str:
            voice_str = ref_audio_str
            voice_safe_name = f"cloned_{Path(ref_audio_str).stem}"
            safetensors_path = voices_dir / f"{voice_safe_name}.safetensors"

        # Получаем voice state (с кэшированием в safetensors)
        voice_state = self.get_voice_state(voice_str, export_path=str(safetensors_path))
        
        gen_kwargs = {}
        gen_kwargs["max_tokens"] = 150
        #gen_kwargs["frames_after_eos"] = None

        audio_tensor = self.model.generate_audio(voice_state, text, **gen_kwargs).squeeze()
        if audio_tensor.is_cuda:
            audio_tensor = audio_tensor.cpu()
        audio_numpy = audio_tensor.numpy()

        audio_int16 = (audio_numpy * 32767).astype(np.int16)

        return audio_int16, self.model.sample_rate

    @property
    def speakers(self) -> list[str]:
        """Возвращает список доступных голосов (только имена)."""
        return [item[0] for item in self.speakers_list_cache]

    def speakers_list(self) -> list[list]:
        """Возвращает список списков [имя_голоса, индекс]."""
        return [list(item) for item in self.speakers_list_cache]
