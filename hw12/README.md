# HW12：二维 Ising 模型临界行为

[实验报告](实验报告.md) · [要求](要求.md) · [统计结果](summary.csv) · [逐步采样数据](raw/)

在本目录运行：

```bash
python -m pip install -r requirements.txt
python analyze.py
```

分析直接读取已提交的 618 个压缩 CSV，生成统计表及四张图。若要重新模拟，先移走 `raw/`，运行 `python sim.py`，再执行分析。随机种子和误差估计见报告。
