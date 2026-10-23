"""生成流程图：docs/pipeline.svg（各阶段与模型）、docs/dataflow.svg（完整数据流），并用 Edge 无界面渲染为 PNG。

用法：python docs/make_diagrams.py
不依赖画图库：直接拼 SVG 文本；PNG 由系统自带的 Microsoft Edge（--headless --screenshot）渲染。
"""
import subprocess
from pathlib import Path
from xml.sax.saxutils import escape

DOCS = Path(__file__).resolve().parent
EDGE = r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe"
FONT = "Microsoft YaHei, PingFang SC, sans-serif"

C = {   # 配色：模型 / 规则 / 文件 / 外部程序
    "model": ("#dbeafe", "#1d4ed8"), "rule": ("#f1f5f9", "#475569"), "file": ("#fef3c7", "#b45309"),
    "ext": ("#dcfce7", "#15803d"), "stage": ("#ffffff", "#94a3b8"),
}


class Svg:
    def __init__(self, w, h):
        self.w, self.h, self.items = w, h, []

    def box(self, x, y, w, h, kind, title, lines=(), r=8, title_size=15):
        fill, stroke = C[kind]
        dash = ' stroke-dasharray="6 4"' if kind == "stage" else ""
        self.items.append(f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="{r}" fill="{fill}" '
                          f'stroke="{stroke}" stroke-width="1.6"{dash}/>')
        if title:
            self.items.append(f'<text x="{x + w / 2}" y="{y + 22}" text-anchor="middle" font-size="{title_size}" '
                              f'font-weight="bold" fill="{stroke}">{escape(title)}</text>')
        for i, ln in enumerate(lines):
            self.items.append(f'<text x="{x + w / 2}" y="{y + 42 + i * 18}" text-anchor="middle" font-size="12.5" '
                              f'fill="#1e293b">{escape(ln)}</text>')

    def label(self, x, y, text, size=13, anchor="start", color="#334155", bold=False):
        fw = ' font-weight="bold"' if bold else ""
        self.items.append(f'<text x="{x}" y="{y}" text-anchor="{anchor}" font-size="{size}" fill="{color}"{fw}>{escape(text)}</text>')

    def arrow(self, pts, color="#64748b", text=None, dash=False):
        d = " ".join(f"{'M' if i == 0 else 'L'} {x} {y}" for i, (x, y) in enumerate(pts))
        da = ' stroke-dasharray="5 4"' if dash else ""
        self.items.append(f'<path d="{d}" fill="none" stroke="{color}" stroke-width="1.6"{da} marker-end="url(#a)"/>')
        if text:
            (x1, y1), (x2, y2) = pts[-2], pts[-1]
            self.label((x1 + x2) / 2 + 6, (y1 + y2) / 2 + 4, text, 11.5, "start", "#64748b")

    def save(self, name):
        head = (f'<svg xmlns="http://www.w3.org/2000/svg" width="{self.w}" height="{self.h}" '
                f'viewBox="0 0 {self.w} {self.h}" font-family="{FONT}">'
                '<defs><marker id="a" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" '
                'orient="auto-start-reverse"><path d="M 0 0 L 10 5 L 0 10 z" fill="#64748b"/></marker></defs>'
                f'<rect width="{self.w}" height="{self.h}" fill="#ffffff"/>')
        svg = head + "".join(self.items) + "</svg>"
        path = DOCS / f"{name}.svg"
        path.write_text(svg, encoding="utf-8")
        png = DOCS / f"{name}.png"
        subprocess.run([EDGE, "--headless", "--disable-gpu", "--hide-scrollbars", f"--screenshot={png}",
                        f"--window-size={self.w},{self.h}", "--default-background-color=ffffffff",
                        path.as_uri()], capture_output=True, timeout=120)
        print(path, png, png.exists())


def legend(s, x, y):
    for i, (kind, text) in enumerate((("model", "神经网络模型"), ("rule", "规则 / 算法（无训练）"),
                                      ("file", "文件"), ("ext", "外部程序"))):
        fill, stroke = C[kind]
        s.items.append(f'<rect x="{x + i * 170}" y="{y}" width="22" height="14" rx="3" fill="{fill}" stroke="{stroke}"/>')
        s.label(x + i * 170 + 30, y + 12, text, 12.5)


def pipeline():
    s = Svg(1180, 1190)
    s.label(590, 38, "Grooveprint v0.9：处理阶段与模型", 22, "middle", "#0f172a", True)
    legend(s, 255, 58)
    X0, W = 40, 1100
    # 输入
    s.box(470, 90, 240, 52, "file", "输入音频", ["MP3 / WAV（ffmpeg 解码）"])
    stages = [
        (160, 150, "① 分轨（--sep-model combo，默认）"),
        (330, 130, "② 转写"),
        (480, 130, "③ 节拍、拍号与小节网格"),
        (630, 130, "④ 量化与节奏记谱"),
        (780, 150, "⑤ 后处理（演奏常识）"),
        (950, 150, "⑥ 细分（音色）"),
        (1110, 66, "⑦ 输出"),
    ]
    for y, h, t in stages:
        s.box(X0, y, W, h, "stage", "")
        s.label(X0 + 14, y + 22, t, 14.5, "start", "#0f172a", True)
    # ① 分轨
    s.box(120, 188, 400, 108, "model", "BS-Roformer SW（6 轨）",
          ["jarredou · MIT · MVSEP 鼓 SDR ≈ 14.1", "→ drums.wav：转写用，并作为输出的鼓分轨"])
    s.box(660, 188, 400, 108, "model", "Demucs v4 htdemucs",
          ["Meta · MIT", "→ drums_htdemucs.wav：供 ⑥ DrumSep 细分"])
    s.arrow([(590, 142), (590, 165), (320, 165), (320, 188)])
    s.arrow([(590, 165), (860, 165), (860, 188)])
    # ② 转写
    s.box(120, 358, 520, 92, "model", "ADTOF Frame-RNN（PyTorch 移植版）",
          ["输入：原混音 + 3 × 鼓轨（单声道，同一解码路径）", "权重 CC BY-NC-SA 4.0（非商用）"])
    s.box(700, 358, 360, 92, "rule", "峰值拾取（逐类门槛）",
          ["5 类击点：底鼓 / 军鼓 / 嗵鼓 / 踩镲 / 吊镲", "保留逐帧激活值（供补音规则）"])
    s.arrow([(320, 296), (320, 358)], text="drums.wav")
    s.arrow([(640, 404), (700, 404)])
    # ③ 节拍
    s.box(120, 508, 360, 92, "model", "Beat This!（final0）",
          ["CPJKU · MIT · 在原混音上运行", "→ 拍点、强拍"])
    s.box(540, 508, 520, 92, "rule", "小节网格",
          ["拍号：底鼓/军鼓位置 + 计时镲片复核（4/4、3/4、6/8）",
           "速度：恒速 / 分段变速；击点精修；弱起小节"])
    s.arrow([(480, 554), (540, 554)])
    # ④ 量化
    s.box(120, 658, 940, 92, "rule", "逐拍量化（1 格 = 1/12 四分音符）",
          ["每拍选 16 分 / 8 分三连 / 6 连音；摇摆段落（反拍在拍内约 2/3）按平直 8 分记谱",
           "同格同鼓件只留置信度最高者"])
    s.arrow([(880, 450), (880, 470), (1110, 470), (1110, 640), (900, 640), (900, 658)], dash=True)
    s.label(1000, 464, "击点", 11.5, "start", "#64748b")
    s.arrow([(800, 600), (800, 658)])
    # ⑤ 后处理
    names = ["踩镲 / 吊镲同格\n二选一", "军鼓 / 嗵鼓同格\n删孤立误判", "按节奏型补吊镲\n（相邻相似小节）",
             "删孤立弱音", "双手 16 分踩镲\n军鼓格去踩镲", "每格最多\n两个手部音符"]
    for i, n in enumerate(names):
        x = 70 + i * 178
        a, b = n.split("\n") if "\n" in n else (n, "")
        s.box(x, 812, 160, 92, "rule", "", [a, b], title_size=13)
        s.label(x + 80, 832, f"规则 {i + 1}", 12.5, "middle", "#475569", True)
        if i:
            s.arrow([(x - 18, 858), (x, 858)])
    s.arrow([(590, 750), (590, 812)])
    # ⑥ 细分
    s.box(70, 984, 330, 96, "model", "DrumSep MDX23C（6 轨）",
          ["aufr33 & jarredou · CC BY-NC-SA 4.0", "底鼓 / 军鼓 / 嗵鼓 / 踩镲 / ride / crash"])
    s.box(440, 984, 640, 96, "rule", "细分规则（9 步，见 docs/postprocess.md）",
          ["ride / crash · 踩镲 / 吊镲边界（曲内 Ledoit-Wolf 单类判别，scikit-learn）",
           "开 / 闭镲 · 合镲声 · ride 补反拍 · 嗵鼓复核与高/中/落地 · 鬼音"])
    s.arrow([(1060, 242), (1150, 242), (1150, 962), (235, 962), (235, 984)], dash=True)
    s.label(1000, 956, "drums_htdemucs.wav", 11.5, "start", "#64748b")
    s.arrow([(400, 1032), (440, 1032)])
    s.label(405, 1024, "6 轨", 11.5, "start", "#64748b")
    s.arrow([(590, 904), (590, 940), (760, 940), (760, 984)])
    # ⑦ 输出
    s.box(150, 1122, 260, 44, "file", "drums.mid（GM，第 10 通道）")
    s.box(460, 1122, 260, 44, "ext", "MuseScore 4 → drums.mscz")
    s.box(770, 1122, 300, 44, "file", "analysis.json / 中间缓存")
    s.arrow([(760, 1080), (760, 1100), (280, 1100), (280, 1122)])
    s.arrow([(410, 1144), (460, 1144)])
    s.arrow([(760, 1100), (920, 1100), (920, 1122)])
    s.save("pipeline")


def dataflow():
    s = Svg(1180, 980)
    s.label(590, 38, "Grooveprint v0.9：完整数据流（output/歌名/ 下的文件与内存中的数据）", 21, "middle", "#0f172a", True)
    legend(s, 255, 58)
    F, R, M = "file", "rule", "model"
    s.box(490, 92, 200, 50, F, "歌曲.mp3 / .wav")
    s.box(70, 190, 250, 60, M, "BS-Roformer SW", ["鼓分轨（转写用）"])
    s.box(860, 190, 250, 60, M, "htdemucs", ["鼓分轨（细分用）"])
    s.box(70, 290, 250, 50, F, "drums.wav", ["44.1 kHz 立体声，对外输出"])
    s.box(860, 290, 250, 50, F, "drums_htdemucs.wav")
    s.box(465, 290, 250, 50, F, "stems.json", ["各文件由哪个模型产生"])
    s.arrow([(590, 142), (590, 165), (195, 165), (195, 190)])
    s.arrow([(590, 165), (985, 165), (985, 190)])
    s.arrow([(195, 250), (195, 290)])
    s.arrow([(985, 250), (985, 290)])
    # 转写输入
    s.box(70, 390, 420, 64, R, "转写输入", ["单声道混音 + 3 × 单声道鼓轨，归一化（ffmpeg 同一解码路径）"])
    s.arrow([(195, 340), (195, 390)])
    s.arrow([(590, 142), (590, 165)], dash=True)
    s.arrow([(690, 117), (740, 117), (740, 370), (450, 370), (450, 390)], dash=True)
    s.label(746, 260, "原混音", 11.5, "start", "#64748b")
    s.box(70, 490, 420, 58, M, "ADTOF", ["逐帧激活（5 类 × 100 帧/秒）→ 峰值拾取"])
    s.arrow([(280, 454), (280, 490)])
    s.box(70, 586, 200, 50, F, "hits_raw.json", ["原始击点（秒）"])
    s.box(290, 586, 200, 50, R, "DrumHits（内存）", ["击点 + 激活值"])
    s.arrow([(170, 548), (170, 586)])
    s.arrow([(390, 548), (390, 586)])
    # 节拍
    s.box(560, 490, 250, 58, M, "Beat This!", ["原混音 → 拍点、强拍"])
    s.arrow([(740, 370), (740, 470), (685, 470), (685, 490)], dash=True)
    s.box(560, 586, 250, 50, R, "Grid（内存）", ["小节线、拍号、速度表"])
    s.arrow([(685, 548), (685, 586)])
    s.arrow([(490, 611), (560, 611)], dash=True)
    s.label(500, 604, "击点", 11.5, "start", "#64748b")
    # 量化 → 后处理 → 细分
    s.box(290, 680, 520, 52, R, "量化 → Note 列表（格号、大类、置信度、细类、连音单位）")
    s.arrow([(390, 636), (390, 680)])
    s.arrow([(685, 636), (685, 680)])
    s.box(290, 768, 250, 50, R, "后处理 6 条规则")
    s.arrow([(415, 732), (415, 768)])
    s.box(860, 390, 250, 58, M, "DrumSep MDX23C", ["6 轨鼓件分离"])
    s.arrow([(985, 340), (985, 390)])
    s.box(860, 486, 250, 50, F, "drumsep.npy", ["6 轨缓存（float16）"])
    s.arrow([(985, 448), (985, 486)])
    s.box(580, 768, 250, 50, R, "细分 9 步", ["细类：开闭镲、ride/crash、嗵鼓音高、鬼音"])
    s.arrow([(540, 793), (580, 793)])
    s.arrow([(985, 536), (985, 793), (830, 793)], dash=True)
    s.arrow([(310, 636), (310, 656), (255, 656), (255, 750), (600, 750), (600, 768)], dash=True)
    s.label(80, 706, "激活值（补 ride 反拍）", 11.5, "start", "#64748b")
    # 输出
    s.box(330, 870, 210, 50, F, "drums.mid", ["GM 鼓、拍号、速度表"])
    s.box(570, 870, 210, 50, F, "analysis.json", ["速度、拍号、摇摆段、连音"])
    s.box(810, 870, 300, 50, "ext", "MuseScore 4（默认导出）", ["→ drums.mscz（Swing 标记、鬼音括号）"])
    s.arrow([(705, 818), (705, 845), (435, 845), (435, 870)])
    s.arrow([(705, 845), (675, 845), (675, 870)])
    s.arrow([(540, 895), (560, 895), (560, 940), (960, 940), (960, 920)], dash=True)
    s.save("dataflow")


if __name__ == "__main__":
    pipeline()
    dataflow()
