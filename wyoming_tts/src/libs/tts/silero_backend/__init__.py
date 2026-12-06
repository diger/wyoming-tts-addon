from pathlib import Path

import numpy as np
import torch

from libs.utils import download_model, models_path


class SileroTTS:
    def __init__(self, ver):
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        self.model = self.load_model(ver)
        if isinstance(self.model, str):
            raise RuntimeError(self.model)
        self.speakers = self.model.speakers

    def load_model(self, ver=None):
        model_path, status = self.get_model_by_name(ver)
        if model_path is None:
            return f"Ошибка загрузки модели: {status}"
        try:
            package = torch.package.PackageImporter(str(model_path))
            self.model = package.load_pickle("tts_models", "model")
            self.model.to(self.device)
            return self.model
        except Exception as e:
            return f"Ошибка загрузки модели: {e}"

    def get_model_by_name(self, ver=None):
        model_name = 'v5_ru.pt' if ver == 3 else 'v5_cis_base_nostress.pt'
        model_dir =  models_path / "silero"
        model_path = model_dir / model_name
        if not model_path.is_file():
            # parents=True — на случай отсутствия /data/models (первый запуск)
            model_dir.mkdir(parents=True, exist_ok=True)
            print('Загрузка Silero TTS...')
            model_url = f"https://models.silero.ai/models/tts/ru/{model_name}"
            m, status = download_model(model_url, model_path)
            if m is None:
                return m, status

        return model_path, None

    def synth_audio(self, text, speaker_id, **kwargs):
        np_audio = self.model.apply_tts(text, speaker=speaker_id, sample_rate=48000)
        np_audio = np_audio.detach().cpu().numpy()
        np_audio = (np_audio * 32767).astype(np.int16)
        return np_audio, 48000
