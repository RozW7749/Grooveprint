# Grooveprint

把歌曲里的鼓律动“印”成鼓谱。输入一首歌（MP3 / WAV 等），输出可在 [MuseScore](https://musescore.org) 中阅读和修改的鼓谱，同时附带鼓 MIDI 和单独的鼓轨音频。

![处理阶段与模型](docs/pipeline.png)

## 功能

- **分离鼓轨**：从混音中提取鼓声，保存为 WAV
- **转写鼓谱**：识别底鼓、军鼓、踩镲、嗵鼓、镲片的击点，输出 GM 映射的鼓 MIDI
- **识别节拍结构**：自动判断速度（支持变速）、拍号（4/4、3/4、6/8）和小节线
- **细分音色**：区分开 / 闭踩镲、ride / crash、嗵鼓高 / 中 / 落地，标出军鼓鬼音
- **节奏记谱**：摇摆段落按平直 8 分音符记谱并标注 Swing；支持 8 分三连音与 6 连音
- **导出 MuseScore 谱**：一条命令直接得到 `.mscz`，打开即可看谱、改谱
- **桌面界面**：拖入歌曲、查看进度、一键在 MuseScore 中打开

目标是得到一份尽量准确的**草稿**，细节仍需要你对照原曲在 MuseScore 中修改。各项指标见 [当前效果](#当前效果)。

## 运行要求

| 项目 | 要求 |
|---|---|
| 系统 | Windows 10 / 11 |
| 显卡 | 推荐 NVIDIA 显卡（显存 ≥ 4 GB，驱动支持 CUDA 12.1）；也可用 CPU，速度明显更慢 |
| 软件 | Python 3.11、ffmpeg、MuseScore 4（不装则只输出 MIDI） |
| 磁盘 | 模型权重约 1.2 GB；每首歌的输出约几十至几百 MB |

## 安装

完整步骤（含模型权重下载链接与校验值）见 [docs/MIGRATION.md](docs/MIGRATION.md) 和 [requirements.txt](requirements.txt)。概要：

```
conda create -n myenv python=3.11
conda activate myenv
pip install torch==2.5.1 torchaudio==2.5.1 --index-url https://download.pytorch.org/whl/cu121
pip install -r requirements.txt
```

然后：

1. 安装 ffmpeg（`conda install -c conda-forge ffmpeg`，或下载后放到 PATH）。
2. 把模型权重放到 `third_party/` 下（beat_this、bsroformer、drumsep 三个目录），下载地址见 [requirements.txt](requirements.txt)。
3. 安装 MuseScore 4；装在非默认位置时，设置环境变量 `MUSESCORE` 指向 `MuseScore4.exe`。

## 使用

### 桌面界面

1. 打包（只需一次）：`python gui\build.py`，生成 `dist\Grooveprint.exe`
2. 双击运行，把歌曲拖进窗口，选择模式后点“开始”

| 模式 | 说明 | 耗时参考（4~5 分钟的歌） |
|---|---|---|
| 精确 | 默认。分轨使用 BS-Roformer 与 htdemucs 的组合方案，最准 | 约 1.5~5 分钟，取决于显卡 |
| 快速 | 只用 htdemucs 分轨 | 约 30 秒~1 分钟 |

窗口会显示各阶段进度；完成后可一键在 MuseScore 中打开、打开所在文件夹或播放鼓轨。同名歌曲自动编号为 `歌名re2`、`歌名re3`……，不会覆盖旧结果。也可以直接把音频文件拖到 exe 图标上启动。

exe 只包含界面，处理时调用本机的 Python 环境，所以修改处理流程后不需要重新打包。首次启动会自动查找项目目录与 Python，找不到时会让你手动选择。

### 命令行

```
python -m launcher 歌曲.mp3
```

输出在 `output\歌曲名\`：

| 文件 | 内容 |
|---|---|
| `drums.mscz` | MuseScore 鼓谱：摇摆段落标 Swing / Straight，鬼音加括号 |
| `drums.mid` | 鼓 MIDI：第 10 通道、GM 鼓映射，含拍号与速度表，逐拍量化 |
| `drums.wav` | 鼓分轨音频 |
| `analysis.json` | 速度、拍号、第 1 小节起点、小节数、摇摆段落、连音拍数 |
| 其余文件 | 中间结果与缓存，`--reuse-stem` 时复用 |

常用选项：

| 选项 | 作用 |
|---|---|
| `-o 目录` | 输出目录（默认 `output`） |
| `--name 名称` | 输出子目录名（默认取音频文件名） |
| `--sep-model` | 分轨方案：`combo`（默认，最准）、`htdemucs`（快）、`bsroformer_sw`、`htdemucs_ft` |
| `--reuse-stem` | 输出目录已有同一模型的鼓轨与细分缓存时直接复用 |
| `--no-mscz` | 不导出 `.mscz` |
| `--no-post` / `--no-subdivide` | 跳过后处理 / 细分（用于对比） |
| `--cpu` | 强制使用 CPU |
| `--version` | 显示版本 |

`python -m launcher` 与 `python -m drumscribe` 等价（`drumscribe` 是内部代码包名；入口包 `launcher` 原名 `grooveprint`）。

## 工作原理

处理分为七个阶段：

| 阶段 | 模型 / 方法 | 权重许可 |
|---|---|---|
| ① 分轨 | BS-Roformer SW（供转写）+ Demucs htdemucs（供细分） | MIT / MIT |
| ② 转写 | ADTOF Frame-RNN，输入为“原混音 + 3 份鼓轨” | CC BY-NC-SA 4.0 |
| ③ 节拍网格 | Beat This! + 规则（拍号、变速、弱起） | MIT |
| ④ 量化 | 规则：逐拍细分、摇摆检测 | — |
| ⑤ 后处理 | 6 条演奏常识规则 | — |
| ⑥ 细分 | DrumSep MDX23C 6 轨 + 规则 / 曲内统计 | CC BY-NC-SA 4.0 |
| ⑦ 输出 | mido 写 MIDI；MuseScore 4 导出 `.mscz` | — |

- [docs/pipeline.png](docs/pipeline.png)：各阶段与所用模型
- [docs/dataflow.png](docs/dataflow.png)：完整数据流
- [docs/postprocess.md](docs/postprocess.md)：转写之后每一步处理的规则与参数

## 当前效果

版本 0.9，默认模式（精确）。下表为与参考谱比对的结果。

**主要指标：音符级 F1**——五类鼓件（底鼓、军鼓、踩镲、嗵鼓、镲片），击点时间容差 ±50 ms，逐音比对，不依赖量化网格，直接反映“识别出了多少、有多准”。

| 曲目 | 说明 | F1 |
|---|---|---|
| test | 真实录音，参考谱 133 小节 | 0.965 |
| test2 | 真实录音，参考谱 176 小节 | 0.950 |
| test4 | GMD 爵士华尔兹（3/4） | 0.744 |
| MDB Drums | 23 首真实录音，专家标注（含细分音色后的最终结果） | 0.798 |
| 合成测试集 | 12 例，答案绝对正确 | 0.963 |

**补充指标：V4 按拍一致率**——底鼓、军鼓、踩镲、ride 在量化后的每一拍内与参考谱完全一致的比例。要求更严（一拍内错一个音，整拍算错），目标 ≥ 90%，**尚未达到**。

| 曲目 | V4 |
|---|---|
| test | 79.9% |
| test2 | 81.7% |
| test4 | 16.3%（脚踩漏检为主因） |

速度与拍号：合成集全部正确；真实录音集中速度 19/23 正确，拍号 23/23 正确。指标定义见 [prd.md](prd.md) 第 3 节。

## 已知局限

- 脚踩踩镲几乎全部漏检（爵士的 2、4 拍脚踩因此失分）；军鼓边击未区分
- 四分三连、6/8 内的连音与 32 分音符暂不支持；摇摆比例固定按 2:1 回放
- 快速爵士、速度金属等曲目可能出现半速 / 倍速歧义
- 踩镲有零星漏检与误检，少数 ride 与开镲 / crash 无法区分
- 仅支持 4/4、3/4、6/8
- MP3 解码带编码延迟，输出相对原曲约偏后 15 ms，远小于量化网格，通常不可察觉

更多细节见 [log.md](log.md)“未解决问题”。

## 评估与测试

| 命令 | 用途 |
|---|---|
| `python tools\diff_score.py 输出.mid 参考.mid` | 逐音比对，生成标色谱（红 = 多出或判错，蓝 = 漏掉），打印各鼓件统计 |
| `python tests\run_suite.py` | 测试套件：合成 12 例 + MDB Drums 23 首，见 [tests/README.md](tests/README.md) |
| `python tools\benchmark.py 名称` | 换模型对比：统一口径跑 test~test4 与测试套件；`--table` 打印对比表 |
| `python tools\musescore_check.py 输出.mid` | 核对 MuseScore 导入后的速度与小节数 |
| `python docs\make_diagrams.py` | 重新生成流程图 |

## 项目结构

| 路径 | 内容 |
|---|---|
| `launcher/` | 对外入口（`python -m launcher`；原名 `grooveprint/`，2026-12 改名以避免与项目文件夹 `Grooveprint` 在 Windows 上同名冲突） |
| `drumscribe/` | 核心流程：分轨、转写、节拍网格、量化、后处理、细分、写 MIDI / `.mscz` |
| `drumscribe/vendor/` | 第三方模型结构代码（MDX23C、BS-Roformer，MIT） |
| `gui/` | 桌面界面（PySide6）与打包脚本 |
| `tools/`、`tests/` | 评估工具；测试套件与参考谱 |
| `docs/` | 流程图、处理步骤清单、界面说明、迁移指南 |
| `spikes/` | 已归档的实验脚本，仅为复现 log.md 中的结论，不再维护 |
| `env/` | 开发环境的精确版本清单 |

## 文档索引

| 文档 | 内容 |
|---|---|
| [prd.md](prd.md) | 需求、验收标准、里程碑与状态 |
| [log.md](log.md) | 开发日志：试验、决策、问题与结论 |
| [docs/postprocess.md](docs/postprocess.md) | 转写之后的全部处理步骤与参数 |
| [docs/frontend.md](docs/frontend.md) | 桌面界面说明 |
| [docs/MIGRATION.md](docs/MIGRATION.md) | 备份清单与新设备部署 |
| [docs/omitted-content.md](docs/omitted-content.md) | 本次文档整理中精简掉的内容汇总 |

## 许可

本仓库的自有代码采用 [MIT 许可证](LICENSE)。

但程序运行时需要自行下载的 ADTOF 与 DrumSep 模型权重采用 CC BY-NC-SA 4.0，因此**按默认配置运行整个工具时仅限非商业使用**；需要商用请自行替换这两个模型。BS-Roformer、Demucs、Beat This! 及 `drumscribe/vendor/` 中的代码为 MIT 许可。第三方代码、依赖与数据集的许可与署名见 [THIRD_PARTY_LICENSES.md](THIRD_PARTY_LICENSES.md)。
