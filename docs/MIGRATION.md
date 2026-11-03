# 更换设备 / 新设备部署清单

## 1. 必须备份的东西（不在 git 里，丢了就要重新获取或无法恢复）

| 内容 | 位置 | 大小 | 丢失后果 |
|---|---|---|---|
| **git 仓库本身**（代码、文档、log.md、PRD、参考谱、测试结果） | 整个项目文件夹，尤其 `.git/` | ~50 MB | 上传 GitHub 后可从远程恢复 |
| **测试歌曲音频** | 项目根目录 `test.mp3`、`test2.mp3`、`test3.mp3`、`test4.wav` | — | 有版权、不进 git；丢失后 test~test3 无法复现 |
| **模型权重** | `third_party/`（beat_this、bsroformer、drumsep） | 1.2 GB | 可重新下载（链接与 sha256 见 requirements.txt），但下载慢、部分镜像不稳定 |
| Demucs 权重 | `%USERPROFILE%\.cache\huggingface\hub\models--adefossez--HTDemucs` | 81 MB | 首次运行自动下载 |
| MDB Drums 数据集 | `data/mdb` | ~300 MB | 可按 tests/README.md 重新下载 |
| 合成测试集 | `data/synth` | — | `python tests/make_synth.py` 重新生成（需 `third_party/fluidsynth`） |
| GMD（test4 来源） | `data/gmd` | ~80 MB | test4 已复制为 `test4.wav` 与 `tests/references/test4_reference.mid` |
| 输出结果 | `output/` | 33 GB | 均可重新生成；**不必全部备份**，建议只留最新各版（testre5、test2re17、test3re16、test4re4）供对照 |
| Claude 的项目记忆 | `%USERPROFILE%\.claude\projects\e--ME-Claude-Coding\memory\` | 很小 | 记录协作约定（重跑命名、先核实再解释等）；新设备上项目路径若不同，需复制到新路径对应的目录 |

> 2026-10-29 起，test 的参考谱已从 `output/test/m2/reference.mid` 复制到 `tests/references/test_reference.mid` 纳入 git。

## 2. 新设备上重建环境

1. 安装 Git、Anaconda（或 Miniconda）、MuseScore 4、NVIDIA 显卡驱动（≥ 525，支持 CUDA 12.1）
2. 取回代码：`git clone https://github.com/RozW7749/Grooveprint.git`（私有仓库，需登录 GitHub；或拷贝备份的项目文件夹）
3. 建环境（Python 3.11）：
   ```
   conda create -n myenv python=3.11
   conda activate myenv
   conda install -c conda-forge ffmpeg
   pip install torch==2.5.1 torchaudio==2.5.1 --index-url https://download.pytorch.org/whl/cu121
   pip install -r env/pip-freeze.txt
   ```
   中文 Windows 上 `conda install ffmpeg` 可能因 gdk-pixbuf 安装后脚本编码错误回滚（2026-11-03 遇到）：改用 `winget install Gyan.FFmpeg`，并把 `ffmpeg.exe` 复制到环境的 `Library\bin\`（程序会在那里找）。
   `env/conda-env.yml`、`env/pip-freeze.txt` 是 2026-10-29 本机环境的精确版本，`requirements.txt` 是带说明的精简版
4. 放回模型权重到 `third_party/`（备份拷回，或按 requirements.txt 中的链接下载并核对 sha256）
5. 放回测试音频到项目根目录
6. 打包界面：`python gui/build.py`（exe 只能在本机用，必须在新设备上重新打包）
7. 首次启动 `dist\Grooveprint.exe`：若 conda 不在 `C:\Users\Think\anaconda3\envs\myenv`，按提示选择 python.exe

## 3. 迁移后验证（与旧设备结果对照）

```
python -m grooveprint data/synth/A01_8beat_120/A01_8beat_120.mp3 -o 临时目录 --sep-model htdemucs
python tools/benchmark.py newdevice --drumsep-from current   # 需已拷回 output 中的最新版本；否则去掉该参数从头跑
python tools/benchmark.py --table
```
新设备的 `newdevice` 行应与 `base` / 组合方案的数值一致（GPU 型号不同可能有千分位差异）。

## 4. 与路径相关的写死项

| 位置 | 内容 | 新设备上 |
|---|---|---|
| `gui/app.py` `DEFAULT_PYTHON` | `C:\Users\Think\anaconda3\envs\myenv\python.exe` | 找不到时界面会让你选，并保存设置 |
| `drumscribe/mscz.py`、`gui/app.py` | MuseScore 默认路径 `C:\Program Files\MuseScore 4\bin\MuseScore4.exe` | 装在别处时设环境变量 `MUSESCORE` |
| `docs/make_diagrams.py` | Edge 路径 | 只影响重新生成流程图 |
| README 中的命令 | 写了本机 python 路径 | 改为新环境的 python |
