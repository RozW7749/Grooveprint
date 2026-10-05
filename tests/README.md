# 测试套件

用"完全正确的参考答案"评价转写效果。两个测试集互补：

| | A：合成测试集 | B：MDB Drums 真实录音 |
|---|---|---|
| 来源 | `make_synth.py` 生成：鼓谱 MIDI + 伴奏，FluidSynth + MS Basic 音色渲染为 MP3 | 23 首 MedleyDB 多轨录音片段，研究者专家标注 |
| 参考答案 | 生成用的 MIDI 本身，绝对正确 | 击点时间（6 类 / 21 细类）+ 拍点（含小节内拍号） |
| 长处 | 变量可控（拍号、变速、弱起、齐奏、干扰乐器……），错误能精确定位 | 真实声音，覆盖摇滚、金属、disco、7 首爵士 |
| 局限 | 采样音源，与真实录音有差距 | 无完整乐谱，只能按时间比对击点 |
| 许可 | 音色 MIT；生成结果自用 | CC BY-NC-SA 4.0（非商用） |

## 准备（一次性）

1. FluidSynth 便携版解压到 `third_party/fluidsynth/`：
   https://github.com/FluidSynth/fluidsynth/releases/download/v2.6.1/fluidsynth-v2.6.1-win10-x64-cpp11.zip
2. 生成合成集：`python tests/make_synth.py`（约 1 分钟，输出到 `data/synth/`）
3. MDB Drums：从 https://github.com/CarlSouthall/MDBDrums 下载 `MDB Drums/audio/full_mix/` 与
   `MDB Drums/annotations/{class,subclass,beats}/`，放到 `data/mdb/` 下（保持 audio/、annotations/ 结构，约 230 MB）

## 运行

```
python tests/run_suite.py                 # 全部
python tests/run_suite.py --suite A       # 只跑合成集
python tests/run_suite.py --only Disco    # 名称包含 Disco 的用例
python tests/run_suite.py --no-post       # 关闭后处理，对比用
```

结果打印成表，并存到 `tests/results/`（JSON，纳入 git，便于比较各版本）。

## 指标

- **速度**：与参考相差 ±2% 内为通过（PRD V2）
- **拍号**：与参考一致（PRD V3）
- **强拍**：A 为小节线与参考对齐（速度、拍号都对时才有意义）；B 为标注强拍 ±70ms 内有小节线的比例
- **击点 F**：按音频时间 ±50ms 比对，不依赖网格，只反映转写本身（PRD V5）
- **格 F、V4**（仅 A）：按 16 分网格比对；V4 为底鼓/军鼓/踩镲在一拍（或一小节）内与参考完全一致的比例（PRD V4）

## 合成用例

| 用例 | 内容 | 检验 |
|---|---|---|
| A01 | 4/4 120 八分踩镲摇滚 | 基线 |
| A02 | 4/4 193，前半 8-beat、后半 2-beat | 快歌半速/倍速 |
| A03 | 4/4 115 双手 16 分踩镲 | hh_sticking |
| A04 | disco：四分底鼓、反拍开镲、正拍脚踩闭镲 | 开/闭镲 |
| A05 | ride 计时 + 段落 crash | ride 与踩镲 |
| A06 | 底鼓+落地嗵齐奏、军鼓+嗵鼓齐奏加花 | 嗵鼓规则误删 |
| A07 | 3/4 | 拍号 |
| A08 | 6/8 | 拍号 |
| A09 | 两拍弱起开头、段落加花 | 弱起与强拍 |
| A10 | 120 → 140 突变 | 变速 |
| A11 | 密集 16 分合成器伴奏 | 其他乐器引起的误报 |
| A12 | 爵士摇摆（三连音网格） | 摇摆节奏 |
