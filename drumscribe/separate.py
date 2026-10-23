"""鼓分轨（M1）：从混音中分离出鼓。

可选模型（--sep-model）：
- htdemucs（默认）：Demucs v4
- htdemucs_ft：Demucs v4 各音轨微调版（4 个模型取其一的鼓模型组合，约慢 4 倍）
- bsroformer_sw：BS-Roformer SW 6 轨（jarredou，MIT；MVSEP 多曲排行鼓 SDR 约 14.1，可本地使用的最高者）。
  权重 third_party/bsroformer/BS-Rofo-SW-Fixed.ckpt（HuggingFace Blakus/bs_roformer_sw_6stem，原作者账号已注销后的重传），
  模型代码见 vendor/bs_roformer.py（MIT）
"""
import logging
import os
from pathlib import Path

# 模型已缓存时离线加载：不再每次联网检查（网络不稳时也能跑，也不会出现 HF_TOKEN 提示）。
# 必须在导入 demucs（及其依赖的 huggingface_hub）之前设置。
_HF_CACHE = Path(os.environ.get("HF_HOME", Path.home() / ".cache" / "huggingface")) / "hub" / "models--adefossez--HTDemucs"
if _HF_CACHE.exists():
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")

import numpy as np
import torch  # noqa: E402
from demucs.apply import apply_model  # noqa: E402
from demucs.pretrained import get_model  # noqa: E402

log = logging.getLogger(__name__)

SEP_MODELS = ("htdemucs", "htdemucs_ft", "bsroformer_sw")
ROFORMER_DIR = Path(__file__).resolve().parents[1] / "third_party" / "bsroformer"


def load_separator(name: str = "htdemucs"):
    if name == "bsroformer_sw":
        return _load_roformer()
    model = get_model(name)
    model.eval()
    return model


def _load_roformer():
    import yaml
    from types import SimpleNamespace
    from .vendor.bs_roformer import BSRoformer

    class Loader(yaml.SafeLoader):
        pass
    Loader.add_constructor("tag:yaml.org,2002:python/tuple", lambda ld, node: ld.construct_sequence(node))
    cfg = yaml.load((ROFORMER_DIR / "BS-Rofo-SW-Fixed.yaml").read_text(encoding="utf-8"), Loader=Loader)
    net = BSRoformer(**{k: v for k, v in cfg["model"].items()})
    state = torch.load(ROFORMER_DIR / "BS-Rofo-SW-Fixed.ckpt", map_location="cpu", weights_only=True)
    net.load_state_dict(state.get("state_dict", state) if isinstance(state, dict) else state)
    config = SimpleNamespace(audio=SimpleNamespace(chunk_size=cfg["audio"]["chunk_size"]),
                             inference=SimpleNamespace(num_overlap=cfg["inference"]["num_overlap"]))
    return SimpleNamespace(kind="roformer", net=net.eval(), config=config, samplerate=44100, audio_channels=2,
                           sources=[s.lower() for s in cfg["training"]["instruments"]])


def separate_drums(model, mix: np.ndarray, device: str) -> np.ndarray:
    """输入混音 (声道数, 采样点数)，返回同形状的鼓轨。

    split=True 会把长音频切成小段逐段推理，4GB 显存够用；
    显存仍然不够时自动退回 CPU（慢，但能跑完）。
    """
    if getattr(model, "kind", None) == "roformer":
        return _separate_roformer(model, mix, device)
    wav = torch.from_numpy(mix)
    # 与 Demucs 官方命令行一致：按整体均值/标准差归一化，推理后再还原
    ref = wav.mean(0)
    mean, std = ref.mean(), ref.std() + 1e-8
    wav = (wav - mean) / std

    try:
        sources = _run(model, wav, device)
    except torch.cuda.OutOfMemoryError:
        log.warning("显存不足，改用 CPU 分轨（会慢很多）")
        torch.cuda.empty_cache()
        sources = _run(model, wav, "cpu")

    drums = sources[model.sources.index("drums")] * std + mean
    return drums.numpy()


def _run(model, wav: torch.Tensor, device: str) -> torch.Tensor:
    with torch.no_grad():
        out = apply_model(model, wav[None], device=device, split=True,
                          overlap=0.25, shifts=0, progress=True)
    return out[0].cpu()


def _separate_roformer(model, mix: np.ndarray, device: str) -> np.ndarray:
    """分块重叠推理（与 DrumSep 共用 drumsep.separate 的做法），只取鼓轨。"""
    from .drumsep import overlap_add
    net = model.net.to(device)
    try:
        out = overlap_add(net, model.config, mix, device, len(model.sources))
    finally:
        model.net = net.cpu()
        if device == "cuda":
            torch.cuda.empty_cache()
    return out[model.sources.index("drums")]
