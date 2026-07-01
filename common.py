"""
gugak_musicgen_poc/scripts/common.py

A/B/C 세 실험 스크립트가 공유하는 유틸리티.
- 프롬프트 세트 로드
- MusicGen 모델 로드 (환경변수로 이름 지정 가능)
- 생성 결과 저장 + 매니페스트(JSON) 기록 -> 이후 평가 스크립트(7번 단계)에서 그대로 사용
"""
import os
import json
import time
from pathlib import Path
from datetime import datetime

REPO_ROOT = Path(__file__).resolve().parent
PROMPT_SET_PATH = REPO_ROOT / "prompt_set.json"


def load_prompt_set(path: Path = PROMPT_SET_PATH):
    with open(path, "r", encoding="utf-8") as f:
        data = json.load(f)
    return data["prompts"]


def load_musicgen(model_name: str, device: str = None):
    """
    audiocraft가 설치된 환경에서 MusicGen 모델을 로드.
    model_name 예: 'facebook/musicgen-medium', 'facebook/musicgen-melody'
    실행 환경(GPU 서버)에서만 동작 -- 로컬 코드 작성/검토 단계에서는 import가 실패해도 정상입니다.
    """
    import torch
    from audiocraft.models import MusicGen

    if device is None:
        device = "cuda" if torch.cuda.is_available() else "cpu"
    model = MusicGen.get_pretrained(model_name, device=device)
    return model


def save_generation(
    wav_tensor,
    sample_rate: int,
    out_dir: Path,
    filename_stem: str,
):
    """audiocraft.data.audio.audio_write 로 wav 저장. 확장자는 자동으로 .wav 붙음."""
    from audiocraft.data.audio import audio_write

    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / filename_stem
    audio_write(
        str(out_path),
        wav_tensor.cpu(),
        sample_rate,
        strategy="loudness",
        loudness_compressor=True,
    )
    return str(out_path) + ".wav"


class ManifestWriter:
    """
    실험 결과를 7번(평가) 단계에서 바로 읽을 수 있도록 JSONL로 기록.
    한 줄 = 생성 1건에 대한 메타데이터 (평가 스크립트의 입력 스펙과 1:1로 맞춤)
    """

    def __init__(self, out_path: Path):
        self.out_path = out_path
        self.out_path.parent.mkdir(parents=True, exist_ok=True)
        self._fh = open(self.out_path, "w", encoding="utf-8")

    def write(self, record: dict):
        record["_written_at"] = datetime.utcnow().isoformat()
        self._fh.write(json.dumps(record, ensure_ascii=False) + "\n")
        self._fh.flush()

    def close(self):
        self._fh.close()

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        self.close()


def timed(fn, *args, **kwargs):
    t0 = time.time()
    result = fn(*args, **kwargs)
    elapsed = time.time() - t0
    return result, elapsed


def env_model_name(default: str) -> str:
    return os.environ.get("MUSICGEN_MODEL", default)
