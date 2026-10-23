# Grooveprint v0.9

把歌曲里的鼓律动“印”成鼓谱：从歌曲音频中分离鼓轨，并转写为可在 MuseScore 中阅读的鼓谱（MIDI + .mscz）。
内部代码包名为 `drumscribe`（项目早期名称），`python -m grooveprint` 与 `python -m drumscribe` 等价。
需求见 [prd.md](prd.md)，开发过程与经验见 [log.md](log.md)。

![处理阶段与模型](docs/pipeline.png)

## 使用

### 桌面界面

双击 `dist\Grooveprint.exe`（首次需先打包：`python gui\build.py`）：把歌曲拖进窗口 → 选择模式（精确 / 快速）→ 开始。
窗口显示各阶段进度，完成后可一键在 MuseScore 中打开、打开文件夹、播放鼓轨；同名歌曲自动编号为 `歌名re2`……，不覆盖旧结果。
也可以直接把音频文件拖到 exe 图标上启动。exe 只含界面，处理时调用本机 conda 环境，所以改了处理流程不必重新打包。

### 命令行

在项目目录下运行：

```
C:\Users\Think\anaconda3\envs\myenv\python.exe -m grooveprint 歌曲.mp3
```

一首 4~5 分钟的歌约 3 分钟（首次运行；`--sep-model htdemucs` 快速模式约 30 秒）。输出在 `output\歌曲名\`：

| 文件 | 内容 |
|---|---|
| `drums.mscz` | MuseScore 谱：摇摆段落标 Swing / Straight，鬼音加括号（需本机装有 MuseScore 4） |
| `drums.mid` | 鼓 MIDI：GM 鼓映射、第 10 通道；拍号、速度表；逐拍量化（16 分 / 8 分三连 / 6 连音） |
| `drums.wav` | 鼓分轨（BS-Roformer） |
| `analysis.json` | 速度、拍号、第 1 小节起点、小节数、摇摆段落、连音拍数 |
| `drums_htdemucs.wav`、`drumsep.npy`、`hits_raw.json`、`stems.json` | 中间结果与缓存（`--reuse-stem` 时复用） |

选项：

| 选项 | 作用 |
|---|---|
| `-o 目录` | 输出目录（默认 `output`） |
| `--name 名称` | 输出子目录名（默认取音频文件名） |
| `--sep-model` | 鼓分轨：`combo`（默认，BS-Roformer 转写 + htdemucs 细分，最准）/ `htdemucs`（快）/ `bsroformer_sw` / `htdemucs_ft` |
| `--reuse-stem` | 输出目录里已有同一模型的鼓轨与细分缓存时直接复用（`stems.json` 记录来源） |
| `--no-mscz` | 不导出 .mscz（找不到 MuseScore 时自动跳过；也可用环境变量 `MUSESCORE` 指定路径） |
| `--no-post` / `--no-subdivide` | 跳过后处理 / 细分（对比用） |
| `--cpu`、`--version` | 强制用 CPU、显示版本 |

## 处理流程

七个阶段，详见：

- [docs/pipeline.png](docs/pipeline.png)：各阶段与所用模型
- [docs/dataflow.png](docs/dataflow.png)：完整数据流（文件与内存数据）
- [docs/postprocess.md](docs/postprocess.md)：转写之后的全部处理步骤（网格、量化、6 条后处理规则、9 步细分、输出）及参数

| 阶段 | 模型 / 方法 | 许可 |
|---|---|---|
| ① 分轨 | BS-Roformer SW（转写用）+ Demucs htdemucs（细分用） | MIT / MIT |
| ② 转写 | ADTOF Frame-RNN，输入"原混音 + 3 × 鼓轨" | 权重 CC BY-NC-SA 4.0 |
| ③ 节拍网格 | Beat This! + 规则（拍号、变速、弱起） | MIT |
| ④ 量化 | 规则：逐拍细分、摇摆检测 | — |
| ⑤ 后处理 | 6 条演奏常识规则 | — |
| ⑥ 细分 | DrumSep MDX23C 6 轨 + 规则 / 曲内统计（scikit-learn） | 权重 CC BY-NC-SA 4.0 |
| ⑦ 输出 | mido 写 MIDI；MuseScore 4 导出 .mscz | — |

**许可提示**：ADTOF 与 DrumSep 的权重为 CC BY-NC-SA 4.0，整个工具仅限非商业使用。

## 评估工具

| 命令 | 用途 |
|---|---|
| `python tools\diff_score.py 输出.mid 参考.mid` | 逐音比对，生成标色谱 `drums_diff.mscz`（红 = 多出或判错，蓝 = 漏掉），打印 V4 与各鼓件统计 |
| `python tests\run_suite.py` | 测试套件：合成 12 首 + MDB Drums 23 首（见 [tests/README.md](tests/README.md)） |
| `python tools\benchmark.py 名称 --extra "..."` | 换模型对比：跑 test~test4 与测试套件，统一口径汇总；`--table` 打印对比表 |
| `python tools\musescore_check.py 输出.mid [--mscz]` | 核对 MuseScore 导入的速度与小节数；重新导出 .mscz |
| `python docs\make_diagrams.py` | 重新生成流程图 |

## 代码结构

| 路径 | 职责 |
|---|---|
| `grooveprint/` | 对外入口（`python -m grooveprint`），调用 drumscribe |
| `drumscribe/__main__.py` | 命令行主程序，串起整个流程 |
| `drumscribe/audio.py` | 音频读写（统一用 ffmpeg 解码） |
| `drumscribe/separate.py` | 鼓分轨（BS-Roformer / Demucs）与鼓轨缓存管理 |
| `drumscribe/transcribe.py` | 鼓转写（ADTOF） |
| `drumscribe/grid.py` | 节拍、拍号、强拍、小节网格（Beat This!） |
| `drumscribe/score.py` | 量化与节奏记谱（连音、摇摆） |
| `drumscribe/postprocess.py` | 后处理规则（可逐条开关） |
| `drumscribe/drumsep.py` | 鼓件分离（DrumSep 6 轨）与分块推理 |
| `drumscribe/subdivide.py` | 细分：开闭镲、ride / crash、嗵鼓音高、鬼音等 |
| `drumscribe/kit.py` | 鼓件定义：大类、细类、GM 音符号 |
| `drumscribe/midi.py`、`drumscribe/mscz.py` | 写 MIDI；导出 MuseScore 谱 |
| `drumscribe/evaluate.py` | 参考谱逐格评估 |
| `drumscribe/vendor/` | 第三方模型结构代码（MDX23C、BS-Roformer，MIT） |
| `gui/` | 桌面界面（PySide6）与打包脚本 |
| `tools/`、`tests/` | 评估工具；测试套件 |
| `docs/` | 流程图、处理步骤清单、前端方案草案 |
| `spikes/` | 已归档的实验脚本，保留以便复现 log.md 中的结论，不随正式代码维护 |

## 当前局限

- 脚踩踩镲几乎全部漏检（爵士 2、4 拍的脚踩因此失分）；军鼓边击未区分
- 四分三连、6/8 内的连音与 32 分音符未支持；摇摆比例固定按 2:1 回放
- 速度可能出现半速 / 倍速歧义（快速爵士、速度金属）
- 踩镲有零星漏 / 多（转写模型层面）；少数 ride 与开镲 / crash 无法区分
- 详见 [log.md](log.md)「未解决问题」
