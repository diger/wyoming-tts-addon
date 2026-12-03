import json
import math
import os
import unicodedata
from functools import lru_cache
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import onnxruntime as ort

from libs.utils import download_model, models_path

SAMPLE_RATE = 44_100
SAMPLES_PER_COMPRESSED_FRAME = 3_072
SPEED = 1.05
SEED = 1234

class UnicodeIndexer:
    def __init__(self, indexer_path: Path):
        self.table = json.loads(indexer_path.read_text())
        if len(self.table) != 65_536:
            raise ValueError("unicode_indexer.json must have 65,536 entries")

    def batch(self, text: str) -> tuple[np.ndarray, np.ndarray]:
        ids = []
        for character in text:
            token = self.table[ord(character)] if ord(character) < 65_536 else -1
            if token < 0:
                raise ValueError(
                    f"unsupported character {character!r} (U+{ord(character):04X})"
                )
            ids.append(token)
        if not ids:
            raise ValueError("text produced no tokens")
        values = np.asarray(ids, dtype=np.int64)[None, :]
        return values, np.ones((1, 1, values.shape[1]), dtype=np.float32)

def _cpu_thread_count(
    execution_providers: tuple[str, ...], threads: int | None
) -> int | None:
    """Choose CPU inference parallelism, defaulting to physical-core scale."""
    if execution_providers != ("CPUExecutionProvider",):
        return None
    if threads is not None:
        if threads < 1:
            raise ValueError("threads must be positive")
        return threads

    available = os.cpu_count() or 1
    return max(1, available // 2)


@lru_cache(maxsize=12)
def _cached_session(
    model_path: str,
    execution_providers: tuple[str, ...],
    cpu_threads: int | None,
    revision: tuple[int, int],
) -> ort.InferenceSession:
    del revision  # It is part of the cache key so replaced model files reload.
    options = ort.SessionOptions()
    if cpu_threads is not None:
        options.intra_op_num_threads = cpu_threads
        options.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
    return ort.InferenceSession(model_path, sess_options=options, providers=list(execution_providers))


def session(
    models: Path,
    name: str,
    execution_providers: list[str],
    *,
    threads: int | None = None,
) -> ort.InferenceSession:
    """Load a reusable session, reloading automatically after a file swap."""
    model_path = (models / name).resolve()
    stamp = model_path.stat()
    providers = tuple(execution_providers)
    return _cached_session(
        str(model_path),
        providers,
        _cpu_thread_count(providers, threads),
        (stamp.st_mtime_ns, stamp.st_size),
    )

class TerraTTS:
    def __init__(self, ver=None, device: str = 'cpu', threads: int | None = None,):
        self.release = self.get_model()
        config_path = self.release / "config.json"
        self.config = json.loads(config_path.read_text(encoding='utf-8'))
        models = self.release / "models"
        provider = "CUDAExecutionProvider" if device == "cuda" else "CPUExecutionProvider"
        providers = [provider]
        self.text_encoder = session(models, "text_encoder.onnx", providers, threads=threads)
        self.duration_predictor=session(models, "duration_predictor.onnx", providers, threads=threads)
        self.sampler = session(models, "sampler_teacher_8step.onnx", providers, threads=threads)
        self.vocoder = session(models, "vocoder.onnx", providers, threads=threads)
        self.indexer = UnicodeIndexer(self.release / "unicode_indexer.json")
        self.speakers = self.config["voices"]

    def get_model(self):
        model_path = models_path / "TeraTTSv2"
        if not model_path.exists():
            print('Загрузка TerraTTSv2')
            url = "https://myfreenet.ru/models/TeraTTSv2.zip"
            zip_path = models_path / model_path.with_suffix('.zip')
            m, _status = download_model(url, zip_path)
            if m is not None:
                with ZipFile(zip_path, "r") as model_ref:
                    model_ref.extractall(str(models_path))
            zip_path.unlink(missing_ok=True)

        return model_path
    
    def synth_audio(
        self,
        text: str,
        speaker_id: int,
        **kwargs        
    ) -> np.ndarray:
        """Generate and fully decode one utterance, trimmed to audible duration."""
        duration_scale = 1.0
        guidance = 3.0
        seed = SEED
        vocoder, latent, maximum_samples = self._generate_latent(
            text,
            speaker_id,
            duration_scale,
            guidance=guidance,
            seed=seed,
        )
        waveform = vocoder.run(None, {"latent": latent})[0]
        if waveform.ndim != 2 or waveform.shape[0] != 1:
            raise ValueError("vocoder returned an unexpected waveform shape")
        samples = waveform[0, :maximum_samples]
        pcm16 = np.clip(samples, -1.0, 1.0)
        pcm16 = np.rint(pcm16 * 32767.0).astype(np.int16)
        return pcm16, 44100

    def synthesize(
        self,
        text: str,
        voice: str,
        model: str,
        duration_scale: float,
        provider: str,
        *,
        guidance: float = 3.0,
        seed: int = SEED,
        threads: int | None = None,
    ) -> np.ndarray:

        return self.generate_speech(
            text,
            voice,
            duration_scale=duration_scale,
            guidance=guidance,
            seed=seed,
        )
    
    def _generate_latent(
        self,
        text: str,
        voice: int,
        duration_scale: float,
        *,
        guidance: float,
        seed: int,
    ) -> tuple[ort.InferenceSession, np.ndarray, int]:
        if not math.isfinite(guidance) or guidance < 0:
            raise ValueError("guidance must be finite and non-negative")
        if not math.isfinite(duration_scale) or duration_scale <= 0:
            raise ValueError("duration_scale must be finite and positive")
        voice_dir = self.release / "styles" / voice
        style_ttl = np.load(voice_dir / "style_ttl.npy").astype(np.float32, copy=False)
        style_dp = np.load(voice_dir / "style_dp.npy").astype(np.float32, copy=False)
        if style_ttl.shape != (1, 50, 256) or style_dp.shape != (1, 8, 16):
            raise ValueError("style assets have unexpected shapes")

        text = f"<ru>{text}</ru>"
        model_text = unicodedata.normalize("NFKD", text)
        duration_text = model_text.replace("+", "")
        text_ids, text_mask = self.indexer.batch(model_text)
        duration_ids, duration_mask = self.indexer.batch(duration_text)
        text_emb = self.text_encoder.run(
            None,
            {
                "text_ids": text_ids,
                "style_ttl": style_ttl,
                "text_mask": text_mask,
            },
        )[0]
        raw_duration = self.duration_predictor.run(
            None,
            {
                "text_ids": duration_ids,
                "style_dp": style_dp,
                "text_mask": duration_mask,
            },
        )[0]
        duration_seconds = float(raw_duration[0]) / (duration_scale * SPEED)
        if not math.isfinite(duration_seconds) or duration_seconds <= 0:
            raise ValueError("duration predictor returned a non-positive duration")
        latent_length = max(
            1, math.ceil(duration_seconds * SAMPLE_RATE / SAMPLES_PER_COMPRESSED_FRAME)
        )
        latent_mask = np.ones((1, 1, latent_length), dtype=np.float32)
        latent = (
            np.random.default_rng(seed)
            .standard_normal((1, 144, latent_length))
            .astype(np.float32)
        )
        latent = self.sampler.run(
            None,
            {
                "initial_latent": latent,
                "text_emb": text_emb,
                "style_ttl": style_ttl,
                "latent_mask": latent_mask,
                "text_mask": text_mask,
                "guidance": np.asarray([guidance], dtype=np.float32),
            },
        )[0]
        maximum_samples = round(duration_seconds * SAMPLE_RATE)
        return self.vocoder, latent, maximum_samples
