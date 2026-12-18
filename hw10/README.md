# HW10：二维格点点源模型中的 SOR 方法

[实验报告](报告.md) · [作业要求](要求.md) · [扫描数据](scan.csv)

在本目录运行：

```bash
python -m pip install -r requirements.txt
python sor.py
```

程序先在 7×7 内部网格上用直接解验证 SOR，再完成响应分析和松弛因子扫描，输出四张 PNG 图和 `scan.csv`。无需图形界面。
