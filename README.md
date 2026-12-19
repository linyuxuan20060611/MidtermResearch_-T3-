# 民歌旋律的扰动与重建

一段旋律是 D、C、D，听起来先往下，再回去。电脑把中间的 C 换成更低的音，这个转弯还在。如果它把第一个 D 拖长了，中间那声 C 就没响，两个方向也一起丢了。

《音乐与数学》第三题。我们想知道，**盖住一部分乐谱后，电脑能找回多少这样的起伏？把空格分几次填，会比一次填完更好吗？**

[读 8 页报告（PDF）](第三题研究报告.pdf)　[下载可编辑报告（Word）](第三题研究报告.docx)　[看补充数据和计分方法](复核说明.md)

## 先听 10 秒

从 GitHub 的 **Code → Download ZIP** 下载整个项目，解压后双击 [listen.html](listen.html)。无需联网或安装软件。点“原谱 → 重建”，可以连听两段各 5 秒的旋律。页面下方的滑块会显示同一次抽样中每个空格怎样被填回。GitHub 网页只显示 HTML 源码。

| 先听什么 | 原谱 | 盖住约一半后 | 可以留意的地方 |
| --- | --- | --- | --- |
| 海南《我造机器你产粮》 | [听](appendix/hainan_original.wav) | [听](appendix/hainan_reconstruction_50.wav) | 第 1 秒附近，原来的小转弯消失了 |
| 北京《十里长亭》 | [听](appendix/beijing_original.wav) | [听](appendix/beijing_reconstruction_50.wav) | 第 18 格音高变了，仍连续向下走 |

也可以听两段从空白开始生成的旋律。这两段都没有原谱。[生成 A](appendix/generated_A.wav) 中间有半拍停顿，[生成 B](appendix/generated_B.wav) 里有一次向上跳了九个半音。

![海南原曲与三种重建。横线的位置表示音高，浅色竖带为被盖住的格子，橙点为补出的起音。](appendix/hainan_roll.png)

图中三档是三份分别填完的答案。谱例按得分选取，北京挑较好的，海南挑较差的，用来说明两种不同现象。仅凭这两个例子没法比较两地民歌的难度。

## 原实验发现了什么

两卷民歌共留用 1,456 首。模型在 1,019 首上学习，用 217 首选择训练轮次，最后在另外 220 首的 1,998 个八拍片段上评分。把一拍分成四格，电脑学着猜每格是一个新音、休止，还是让先前的音继续响。

原谱中相邻的两个起音，至少有一个位置被盖住，才算一道题。两个位置都要有音响起，上行、下行或同音也要猜对。多插的音在这里暂不扣分。下表合并三次抽签的计数，详见[原始记录](results/experiment.json)和[分子分母](results/checks/original.csv)。

| 期望遮盖率 | 逐步补全 | 同一模型一次填完 | 按全体符号频率抽签 |
| --- | ---: | ---: | ---: |
| 20% | 29.29% | 29.19% | 15.77% |
| 50% | 23.43% | 22.75% | 13.31% |
| 80% | 15.72% | 15.26% | 9.33% |

**遮得越多，找回的起伏越少。** 原实验里，逐步填比随机猜好，但与一次填完的差距都不到 1 个百分点。另从空白生成了 256 段，向上、向下和同音的比例接近测试片段。相邻两音相差至少七个半音的情况却更多，生成段占 10.33%，测试段占 6.50%。

## 哪些结论经得起再检查

看完原结果后，我们用原模型在 CPU 上重新抽签，另做三次完整训练。**以下补充结果与上表是不同批次，不能把两批分数直接相减来判断改进。**

- **低分怎么来的？** 遮住一半时，53,577 对里有 26,942 对在原来的两个位置都响了，其中 12,155 对方向也对。合起来是 22.69%。再要求中间没有多弹一个音，只剩 18.86%。[计分明细](results/checks/summary.csv)
- **只记住哪里常响，能得多少分？** 只看每四格里的位置，完全不读前后音，这一档也有 17.33%。模型比这条规则高 5.35 个百分点。按整首歌重复抽样，95% 区间是 4.71 到 5.99 个百分点。[怎样计算区间](复核说明.md) · [全部分差](results/checks/paired.csv)
- **逐步填总能赢吗？** 同样遮住一半，换三个起点训练后，两次略低、一次略高，差距均小于 0.12 个百分点。现有证据不足以说逐步填稳定领先。[每次训练的结果](results/refits/stability.csv)
- **测试时见过原题吗？** 尽管按整曲分组，仍有 25 / 1,998 段和训练片段逐格一致。用同一批预测剔除它们，逐步补全三档最多变化约 0.06 个百分点。相似曲调仍可能跨组。[重复片段清单](results/checks/overlap.csv)

片段彼此重叠，音多、曲子长的歌对总分影响较大。两个地区、一次曲目划分、八拍一段的结果，不能代表所有民歌。我们没有做听众实验，分数也不能替人判断音乐好不好听。

## 怎样复算

以下命令从项目根目录运行。报告和听谱页可以直接打开。只复算统计表时，已有 NumPy 的读者可以直接运行 `python analysis.py`。完整检查使用 Python 3.11，CPU 即可。

```bash
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python analysis.py
python -m unittest -v
```

Windows 的虚拟环境激活命令是 `.venv\Scripts\Activate.ps1`。统计表默认写入 `runs/tables/`，并逐项和存档比较。自动检查还会核对模型、谱例、每段音频、报告表格和计分规则。这两步都不需要原谱 ZIP。

### 从原始乐谱开始

从[数据发行页 v261104](https://github.com/m-july/Anthology-of-Chinese-Folk-Songs/releases/tag/v261104)下载两个数据版为 v261103 的文件，原样放入 `source-cache/`，不用解压。文件名中的版本号和发布标签相差一天。补充实验先检查文件内容和 12,589 条分组记录，匹配后才开始计算。

- `ACFS-v261103-scores-beijing.zip`
- `ACFS-v261103-scores-hainan.zip`

```bash
# 加载原模型，在 CPU 上重新抽签，结果写到 runs/checks
python rerun.py --data source-cache
# 换三个训练起点，结果写到 runs/refits
python stability.py --data source-cache
# 按原方案训练一次并从空白生成 256 段
python experiment.py --data source-cache --out runs/original --epochs 20
```

原实验使用 PyTorch 2.10.0+cu130、NumPy 2.3.5 和 CUDA。补充分析使用 [CPU 环境](results/checks/environment.json)。不同设备和版本即使使用同一随机种子，也可能抽到不同答案。请比较同一批次中的方法。上面的命令不会覆盖报告所用的模型和计数。

### 重新输出乐谱、声音和图

```bash
python -m pip install -r requirements-figures.txt
python examples.py --results results --out runs/appendix
```

重画新训练的结果时，将输入改为 `--results runs/original`。找不到中文字体时，追加 `--font "字体文件的完整路径"`。每段会生成 MusicXML、SVG 和 WAV，另有两图显示音高随时间的变化，一图比较正确率。已有的五线谱 PNG、报告和听谱文字是对应本次实验的成稿，重新训练不会自动改写它们。

详见[复核说明](复核说明.md)，包括指标定义、随机种子、文件字段、局限和参考文献。
