"""音频读写。解码统一交给 ffmpeg，MP3/WAV 走同一条路径。"""
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
import soundfile as sf


def find_ffmpeg() -> str:
    """优先用 PATH 里的 ffmpeg，找不到再用 conda 环境自带的。"""
    exe = shutil.which("ffmpeg")
    if exe:
        return exe
    bundled = Path(sys.prefix) / "Library" / "bin" / "ffmpeg.exe"
    if bundled.exists():
        return str(bundled)
    raise FileNotFoundError("找不到 ffmpeg，请先安装：conda install -c conda-forge ffmpeg")


def load_audio(path, samplerate: int, channels: int) -> np.ndarray:
    """读取音频文件，返回 float32 数组，形状为 (声道数, 采样点数)。"""
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"输入文件不存在：{path}")
    cmd = [
        find_ffmpeg(), "-v", "error", "-i", str(path),
        "-f", "f32le", "-acodec", "pcm_f32le",
        "-ac", str(channels), "-ar", str(samplerate), "-",
    ]
    result = subprocess.run(cmd, capture_output=True)
    if result.returncode != 0:
        raise RuntimeError(f"ffmpeg 解码失败：{result.stderr.decode(errors='ignore').strip()}")
    audio = np.frombuffer(result.stdout, dtype=np.float32)
    if audio.size == 0:
        raise RuntimeError(f"解码结果为空，文件可能损坏：{path}")
    return audio.reshape(-1, channels).T.copy()


def save_wav(path, audio: np.ndarray, samplerate: int) -> None:
    """保存为 24-bit WAV。audio 形状为 (声道数, 采样点数)。"""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    sf.write(str(path), audio.T, samplerate, subtype="PCM_24")
