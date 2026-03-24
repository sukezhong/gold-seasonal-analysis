# 黄金季节性分析与投资策略

基于10年日度数据（2016-2026）和58年月度数据（1968-2026）的黄金价格季节性分析，重点研究清明节前后的交易策略。

## 分析模块

| 脚本 | 分析内容 |
|------|---------|
| `gold_holiday_analysis.py` | 中国7大节假日前后的金价表现 |
| `gold_kondratiev_analysis.py` | 康波周期（康德拉季耶夫长波）中的黄金走势 |
| `gold_april_long_analysis.py` | 4月效应的58年长周期验证 |
| `gold_april_trading_strategy.py` | 清明节交易策略回测（225种买卖组合） |
| `gold_reentry_analysis.py` | 卖出后最优回买时间分析 |
| `gold_dca_analysis.py` | 定投策略对比与季节性加权定投 |

## 核心发现

- **清明策略**：清明前14个交易日买入 → 清明后5个交易日卖出，10年平均收益 +5.1%，胜率 90%
- **4月效应**：在康波衰退/萧条期最强，2015年后显著增强
- **最优定投**：周一买入最便宜，5-7月弱势期加大投入
- **康波周期**：当前处于第5轮衰退末期/萧条初期，黄金长期趋势向上

## 数据

- `gold_monthly_long.csv` — 1833-2025年月度金价
- 日度数据需自行准备（CSV格式，Date + Value列）

## 输出

所有图表和报告生成在 `output/` 目录：
- 分析报告（`.md`）
- 可视化图表（`.png`）
- 统计数据（`.csv`）

## 运行

```bash
pip install pandas numpy matplotlib scipy
python gold_holiday_analysis.py
python gold_kondratiev_analysis.py
python gold_april_long_analysis.py
python gold_april_trading_strategy.py
python gold_reentry_analysis.py
python gold_dca_analysis.py
```
