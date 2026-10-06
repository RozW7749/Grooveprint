# drumscribe

从歌曲音频中分离鼓轨，并转写为可在 MuseScore 中阅读的鼓 MIDI。需求见 [prd.md](prd.md)，开发过程与经验见 [log.md](log.md)。

## 使用

在项目目录下运行：

```
C:\Users\Think\anaconda3\envs\myenv\python.exe -m drumscribe 歌曲.mp3
```

输出在 `output\歌曲名\`：

| 文件 | 内容 |
|---|---|
| `drums.wav` | 鼓分轨 |
| `drums.mid` | 鼓 MIDI：已测速、已定小节线、逐拍量化（16 分 / 8 分三连 / 6 连音）、GM 鼓映射（channel 10） |

常用选项：`-o 目录` 指定输出目录；`--reuse-stem` 已有 drums.wav 时跳过分轨；`--no-post` 跳过后处理；`--no-subdivide` 跳过镲片细分（不跑 DrumSep）；`--no-ride` 本曲没有 ride（计时镲片记为开镲）；`--cpu` 强制用 CPU。

检查 MIDI 在 MuseScore 中的导入结果（速度、小节数），并导出 .mscz：

```
C:\Users\Think\anaconda3\envs\myenv\python.exe tools\musescore_check.py output\歌曲名\drums.mid --mscz
```

## 处理流程

```
歌曲 ──► [separate] Demucs htdemucs ──► drums.wav
  │                                        │
  └────────── 原混音 + 3 × 鼓轨 ◄──────────┘
                     │
              [transcribe] ADTOF ──► 五件套击点（BD/SD/TT/HH/CY）
                     │
              [grid] Beat This! 拍点/强拍（原混音）→ 规整 → 恒速拟合（条件性用鼓击点精修）或变速逐小节
                     → 拍号（4/4、3/4、6/8）→ 补齐弱起小节
                     │
              [score] 逐拍量化：16 分 / 8 分三连 / 6 连音；摇摆段落按平直 8 分记谱
                     │
              [postprocess] 易混同格二选一（踩镲/吊镲、军鼓/嗵鼓）、按节奏型补吊镲/删孤立弱音、
                            双手 16 分踩镲时军鼓格去踩镲、每格最多两个手部音符
                     │
              [subdivide] DrumSep 6 轨（旁路）→ 踩镲/吊镲边界修正（歌内音色）、踩镲开 / 闭、吊镲类分 ride / crash、嗵鼓高 / 中 / 落地（脚踩开发中）
                     │
              [midi] → drums.mid
```

用参考谱打分（逐类 F 值、V4 小节正确率）：

```
C:\Users\Think\anaconda3\envs\myenv\python.exe tools\evaluate.py 参考谱.mscz output\歌曲名\drums.mid
```

## 代码结构

| 路径 | 职责 |
|---|---|
| `drumscribe/audio.py` | 音频读写（统一用 ffmpeg 解码） |
| `drumscribe/separate.py` | 鼓分轨（Demucs） |
| `drumscribe/transcribe.py` | 鼓转写（ADTOF，混音+3×鼓轨） |
| `drumscribe/grid.py` | 节拍、拍号、强拍、小节网格（Beat This!） |
| `drumscribe/kit.py` | 鼓件定义：大类、细分类别、GM 音符号 |
| `drumscribe/score.py` | 击点量化为网格上的音符 |
| `drumscribe/postprocess.py` | 后处理规则（可逐条开关） |
| `drumscribe/drumsep.py` | 鼓件分离（MDX23C DrumSep 6 轨） |
| `drumscribe/subdivide.py` | 细分：给音符贴细分类别 |
| `drumscribe/vendor/` | 第三方模型结构代码（MIT） |
| `drumscribe/midi.py` | 写 MIDI |
| `drumscribe/evaluate.py` | 用参考谱逐格评估 |
| `drumscribe/__main__.py` | 命令行入口，串起整个流程 |
| `tools/` | 辅助检查工具 |
| `tests/` | 测试套件：合成集 + MDB Drums 真实录音集，见 [tests/README.md](tests/README.md) |
| `spikes/` | 已归档的实验脚本（M2 及 re2），保留以便复现 log.md 中的结论，不随正式代码维护 |

## 当前局限

- 摇摆段落按平直 8 分记谱，Swing 标记只写进 `tools/musescore_check.py --mscz` 生成的 .mscz（MIDI 无法携带）；四分三连、6/8 内的连音尚未支持
- 速度可能出现半速/倍速歧义（如快速爵士、速度金属）
- 吊镲类已分 ride / crash（约 93%），被误判为吊镲的开镲按本曲踩镲音色改回；踩镲已分开 / 闭；嗵鼓按曲内音高分高 / 中 / 落地；脚踩尚未区分
- 嗵鼓误报较多；踩镲有零散漏/多；脚踩闭镲记为手打踩镲（见 log.md）
