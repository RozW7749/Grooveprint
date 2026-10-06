# spikes：已归档的实验脚本

这些脚本是 M2 及 test2re2 阶段的一次性实验，用来得出 log.md 中记录的结论。
正式功能已整理进 `drumscribe/`，这里的代码**不再维护**，只为复现结论而保留。

| 脚本 | 用途 | 对应 log.md |
|---|---|---|
| `m2_spike.py` | 对 mix / stem / mix+3stem 三种输入转写，生成试听 WAV、粗略鼓谱 | M2 |
| `m2_eval.py` | 用 MuseScore 导出的参考谱给多种方案打分（对齐、逐类 F 值、逐小节定位） | M2 |
| `re2_grid.py` | 测速 + 强拍 + 量化的最小原型，三版本共用网格，MuseScore 自检 | test2re2 |
| `post_ablation.py` | 后处理规则逐条消融（单开、全开、全开去一条），用参考谱打分 | 后处理层 |
| `m3_beats.py` | Beat This! 在测试套件上的速度/拍号/拍点/强拍表现，与旧方法对照 | M3 |
| `m7_drumsep.py` | DrumSep 6 轨在参考击点处的特征（各轨能量、踩镲余音、嗵鼓主频）与简单规则的细分正确率 | M7 |
| `m7_hh.py` | 踩镲开/闭/脚踩特征第二版（余音只测到下一击之前、尖锐度、击前残留、相对音量） | M7 |
| `m7_hh_rules.py` | 在 MDB 上搜索踩镲细分阈值规则，test 独立验证 | M7 |
| `m7_boundary.py` | 用 DrumSep 踩镲轨能量比修正"踩镲 / 吊镲类"边界，按门槛统计改对改错 | M7 |
| `m7_timbre.py` | 高频频谱平坦度 / 集中度区分开镲、ride、crash | M7 |
| `m7_cluster.py` | 歌内按音色聚类镲片类音符，看各组真实构成（方案 C 起点） | M7 边界 |
| `m7_selftrain.py` | 按演奏角色挑种子做歌内自学习，及单类判别初版 | M7 边界 |
| `m7_oneclass.py` | 歌内单类判别（踩镲音色范围 + crash 角色保护），test2 / test / MDB 验证；参数 inc 为新增部分特征 | M7 边界 |
| `m7_ridecrash.py` | ride / crash 改比较击点新增能量、计时段 crash 加花规则 | test3re4 精听 |
| `m7_hhopen.py` | 踩镲开 / 闭：余音比 + 开镲段落 / 重音开镲 | test3re4 精听 |
| `m7_toms.py` | 嗵鼓音高（最低显著峰）+ 曲内分组 + 绝对参照命名 | M7 嗵鼓 |
| `m8_subdiv.py` | 每拍内击点位置分布：平直 / 摇摆 / 三连 | M8 |

运行方式（项目目录下）：`python spikes/<脚本> ...`，参数见各脚本开头说明。
