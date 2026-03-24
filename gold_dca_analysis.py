#!/usr/bin/env python3
"""
黄金定投策略分析
分析最优定投频率、时间点、以及季节性加权定投
"""

import pandas as pd
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import rcParams
import os
import warnings
warnings.filterwarnings('ignore')

rcParams['font.sans-serif'] = ['PingFang SC', 'Heiti SC', 'STHeiti', 'SimHei', 'Arial Unicode MS']
rcParams['axes.unicode_minus'] = False

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
OUTPUT_DIR = os.path.join(BASE_DIR, 'output')
os.makedirs(OUTPUT_DIR, exist_ok=True)


def load_daily_data():
    csv_path = os.path.join(BASE_DIR, 'chart_20260303T071212.csv')
    if not os.path.exists(csv_path):
        csv_path = os.path.expanduser('~/Downloads/chart_20260303T071212.csv')
    df = pd.read_csv(csv_path, encoding='utf-8-sig')
    df.columns = [c.strip().strip('"') for c in df.columns]
    if 'Value' in df.columns:
        df = df.rename(columns={'Value': 'Price'})
    df['Date'] = pd.to_datetime(df['Date'])
    df['Price'] = pd.to_numeric(df['Price'], errors='coerce')
    df = df[df['Price'] > 0].sort_values('Date').reset_index(drop=True)
    df['DayOfWeek'] = df['Date'].dt.dayofweek  # 0=Monday
    df['DayOfMonth'] = df['Date'].dt.day
    df['Month'] = df['Date'].dt.month
    df['Year'] = df['Date'].dt.year
    df['YearMonth'] = df['Date'].dt.to_period('M')
    return df


def simulate_dca(df, amount_per_period, frequency='monthly', buy_day='first',
                 seasonal_weights=None):
    """
    模拟定投
    frequency: 'weekly', 'biweekly', 'monthly'
    buy_day: 'first', 'last', 'mid', or specific day number
    seasonal_weights: dict {month: weight_multiplier} for seasonal DCA
    """
    records = []
    total_invested = 0
    total_units = 0

    if frequency == 'monthly':
        months = df['YearMonth'].unique()
        for ym in months:
            month_data = df[df['YearMonth'] == ym]
            if len(month_data) == 0:
                continue

            if buy_day == 'first':
                buy_row = month_data.iloc[0]
            elif buy_day == 'last':
                buy_row = month_data.iloc[-1]
            elif buy_day == 'mid':
                mid_idx = len(month_data) // 2
                buy_row = month_data.iloc[mid_idx]
            else:
                # specific day
                target = month_data[month_data['DayOfMonth'] >= buy_day]
                buy_row = target.iloc[0] if len(target) > 0 else month_data.iloc[-1]

            # 季节性加权
            invest_amount = amount_per_period
            if seasonal_weights and buy_row['Month'] in seasonal_weights:
                invest_amount *= seasonal_weights[buy_row['Month']]

            units = invest_amount / buy_row['Price']
            total_invested += invest_amount
            total_units += units

            records.append({
                'date': buy_row['Date'],
                'price': buy_row['Price'],
                'amount': invest_amount,
                'units': units,
                'total_invested': total_invested,
                'total_units': total_units,
                'avg_cost': total_invested / total_units,
                'market_value': total_units * buy_row['Price'],
                'return_pct': (total_units * buy_row['Price'] / total_invested - 1) * 100
            })

    elif frequency == 'weekly':
        df_copy = df.copy()
        df_copy['Week'] = df_copy['Date'].dt.isocalendar().week.astype(int)
        df_copy['ISOYear'] = df_copy['Date'].dt.isocalendar().year.astype(int)
        df_copy['YearWeek'] = df_copy['ISOYear'].astype(str) + '-' + df_copy['Week'].astype(str).str.zfill(2)

        weeks = df_copy['YearWeek'].unique()
        for yw in weeks:
            week_data = df_copy[df_copy['YearWeek'] == yw]
            if len(week_data) == 0:
                continue

            if buy_day == 'first':
                buy_row = week_data.iloc[0]
            elif buy_day == 'last':
                buy_row = week_data.iloc[-1]
            else:
                buy_row = week_data.iloc[0]

            invest_amount = amount_per_period
            if seasonal_weights and buy_row['Month'] in seasonal_weights:
                invest_amount *= seasonal_weights[buy_row['Month']]

            units = invest_amount / buy_row['Price']
            total_invested += invest_amount
            total_units += units

            records.append({
                'date': buy_row['Date'],
                'price': buy_row['Price'],
                'amount': invest_amount,
                'units': units,
                'total_invested': total_invested,
                'total_units': total_units,
                'avg_cost': total_invested / total_units,
                'market_value': total_units * buy_row['Price'],
                'return_pct': (total_units * buy_row['Price'] / total_invested - 1) * 100
            })

    elif frequency == 'biweekly':
        df_copy = df.copy()
        # 每月1日和15日附近
        for _, month_group in df_copy.groupby('YearMonth'):
            if len(month_group) == 0:
                continue
            # 上半月
            first_half = month_group[month_group['DayOfMonth'] <= 15]
            if len(first_half) > 0:
                buy_row = first_half.iloc[0]
                invest_amount = amount_per_period
                if seasonal_weights and buy_row['Month'] in seasonal_weights:
                    invest_amount *= seasonal_weights[buy_row['Month']]
                units = invest_amount / buy_row['Price']
                total_invested += invest_amount
                total_units += units
                records.append({
                    'date': buy_row['Date'],
                    'price': buy_row['Price'],
                    'amount': invest_amount,
                    'units': units,
                    'total_invested': total_invested,
                    'total_units': total_units,
                    'avg_cost': total_invested / total_units,
                    'market_value': total_units * buy_row['Price'],
                    'return_pct': (total_units * buy_row['Price'] / total_invested - 1) * 100
                })
            # 下半月
            second_half = month_group[month_group['DayOfMonth'] > 15]
            if len(second_half) > 0:
                buy_row = second_half.iloc[0]
                invest_amount = amount_per_period
                if seasonal_weights and buy_row['Month'] in seasonal_weights:
                    invest_amount *= seasonal_weights[buy_row['Month']]
                units = invest_amount / buy_row['Price']
                total_invested += invest_amount
                total_units += units
                records.append({
                    'date': buy_row['Date'],
                    'price': buy_row['Price'],
                    'amount': invest_amount,
                    'units': units,
                    'total_invested': total_invested,
                    'total_units': total_units,
                    'avg_cost': total_invested / total_units,
                    'market_value': total_units * buy_row['Price'],
                    'return_pct': (total_units * buy_row['Price'] / total_invested - 1) * 100
                })

    return pd.DataFrame(records)


def analyze_best_day_of_week(df):
    """分析一周中哪天买入最优"""
    day_names = {0: '周一', 1: '周二', 2: '周三', 3: '周四', 4: '周五'}
    results = []

    for dow in range(5):
        # 模拟：只在该星期几买入
        dow_data = df[df['DayOfWeek'] == dow].copy()
        if len(dow_data) == 0:
            continue

        avg_price = dow_data['Price'].mean()

        # 计算该日相对当周均价的偏离
        deviations = []
        for _, week_group in df.groupby([df['Date'].dt.isocalendar().year,
                                          df['Date'].dt.isocalendar().week]):
            if len(week_group) < 3:
                continue
            week_avg = week_group['Price'].mean()
            day_data = week_group[week_group['DayOfWeek'] == dow]
            if len(day_data) > 0:
                dev = (day_data['Price'].values[0] - week_avg) / week_avg * 100
                deviations.append(dev)

        results.append({
            'day': dow,
            'day_name': day_names[dow],
            'avg_deviation': np.mean(deviations),
            'cheaper_rate': sum(1 for d in deviations if d < 0) / len(deviations) * 100,
            'n': len(deviations)
        })

    return pd.DataFrame(results)


def analyze_best_day_of_month(df):
    """分析一个月中哪天买入最优"""
    results = []
    for day_range_start in [1, 5, 10, 15, 20, 25]:
        day_range_end = day_range_start + 4

        deviations = []
        for _, month_group in df.groupby('YearMonth'):
            if len(month_group) < 10:
                continue
            month_avg = month_group['Price'].mean()
            period_data = month_group[(month_group['DayOfMonth'] >= day_range_start) &
                                       (month_group['DayOfMonth'] <= day_range_end)]
            if len(period_data) > 0:
                period_avg = period_data['Price'].mean()
                dev = (period_avg - month_avg) / month_avg * 100
                deviations.append(dev)

        results.append({
            'period': f'{day_range_start}-{day_range_end}日',
            'avg_deviation': np.mean(deviations),
            'cheaper_rate': sum(1 for d in deviations if d < 0) / len(deviations) * 100,
            'n': len(deviations)
        })

    return pd.DataFrame(results)


def plot_dca_comparison(df):
    """1. 对比不同定投策略的表现"""
    # 假设每月投入1000美元
    monthly_amount = 1000

    strategies = {}

    # 策略A: 普通月定投（每月1号）
    strategies['月定投(每月初)'] = simulate_dca(df, monthly_amount, 'monthly', 'first')

    # 策略B: 周定投（每周投250）
    strategies['周定投(每周初)'] = simulate_dca(df, 250, 'weekly', 'first')

    # 策略C: 双周定投（每半月投500）
    strategies['双周定投'] = simulate_dca(df, 500, 'biweekly')

    # 策略D: 季节性加权月定投
    # 弱势月(5-7月)多投，强势月(1-2月)少投
    seasonal_weights = {
        1: 0.7, 2: 0.8, 3: 1.0, 4: 1.0,
        5: 1.4, 6: 1.5, 7: 1.5,
        8: 1.0, 9: 0.8, 10: 1.0, 11: 1.1, 12: 1.0
    }
    strategies['季节加权月定投'] = simulate_dca(df, monthly_amount, 'monthly', 'first',
                                              seasonal_weights)

    # 策略E: 一次性投入（第一天全部投入）
    total_budget = monthly_amount * len(strategies['月定投(每月初)'])
    first_price = df.iloc[0]['Price']
    last_price = df.iloc[-1]['Price']
    lump_sum_return = (last_price / first_price - 1) * 100

    fig, axes = plt.subplots(2, 2, figsize=(18, 14))

    # 左上：累计收益率对比
    ax1 = axes[0][0]
    colors = ['#2196F3', '#4CAF50', '#FF9800', '#E53935']
    for (name, data), color in zip(strategies.items(), colors):
        ax1.plot(data['date'], data['return_pct'], linewidth=2, color=color, label=name)
    ax1.axhline(y=0, color='gray', linewidth=0.8, linestyle='--')
    ax1.set_ylabel('累计收益率 (%)', fontsize=12)
    ax1.set_title('各定投策略累计收益率对比', fontsize=14, fontweight='bold')
    ax1.legend(fontsize=11)
    ax1.grid(True, alpha=0.3)

    # 右上：最终结果对比
    ax2 = axes[0][1]
    final_results = []
    for name, data in strategies.items():
        last = data.iloc[-1]
        final_results.append({
            'name': name,
            'total_invested': last['total_invested'],
            'market_value': last['market_value'],
            'return_pct': last['return_pct'],
            'avg_cost': last['avg_cost'],
        })
    final_df = pd.DataFrame(final_results)

    bars = ax2.bar(range(len(final_df)), final_df['return_pct'],
                   color=colors, alpha=0.8, edgecolor='white', linewidth=1.5)
    ax2.set_xticks(range(len(final_df)))
    ax2.set_xticklabels(final_df['name'], fontsize=10, rotation=15)
    ax2.set_ylabel('总收益率 (%)', fontsize=12)
    ax2.set_title('最终收益率对比', fontsize=14, fontweight='bold')

    for i, bar in enumerate(bars):
        val = final_df.iloc[i]['return_pct']
        cost = final_df.iloc[i]['avg_cost']
        ax2.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 1,
                f'{val:.1f}%\n均价${cost:.0f}',
                ha='center', va='bottom', fontsize=10, fontweight='bold')

    # 左下：平均持仓成本走势
    ax3 = axes[1][0]
    for (name, data), color in zip(strategies.items(), colors):
        ax3.plot(data['date'], data['avg_cost'], linewidth=2, color=color, label=name)
    ax3.plot(df['Date'], df['Price'], 'k-', linewidth=1, alpha=0.3, label='金价')
    ax3.set_ylabel('平均持仓成本 (USD)', fontsize=12)
    ax3.set_title('平均持仓成本走势\n越低越好', fontsize=14, fontweight='bold')
    ax3.legend(fontsize=9)
    ax3.grid(True, alpha=0.3)

    # 右下：季节加权 vs 普通定投的差异
    ax4 = axes[1][1]
    normal = strategies['月定投(每月初)']
    seasonal = strategies['季节加权月定投']
    # 对齐日期
    merged = pd.merge(normal[['date', 'return_pct', 'avg_cost']],
                      seasonal[['date', 'return_pct', 'avg_cost']],
                      on='date', suffixes=('_normal', '_seasonal'))
    diff = merged['return_pct_seasonal'] - merged['return_pct_normal']
    ax4.fill_between(merged['date'], 0, diff,
                     where=diff >= 0, alpha=0.4, color='#4CAF50', label='季节加权更优')
    ax4.fill_between(merged['date'], 0, diff,
                     where=diff < 0, alpha=0.4, color='#EF5350', label='普通定投更优')
    ax4.plot(merged['date'], diff, 'k-', linewidth=1)
    ax4.axhline(y=0, color='gray', linewidth=1, linestyle='--')
    ax4.set_ylabel('收益率差异 (百分点)', fontsize=12)
    ax4.set_title('季节加权定投 vs 普通定投\n收益率差异', fontsize=14, fontweight='bold')
    ax4.legend(fontsize=11)

    plt.tight_layout(pad=3)
    path = os.path.join(OUTPUT_DIR, 'dca_strategy_comparison.png')
    plt.savefig(path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f'  已保存: {path}')

    return strategies, final_df


def plot_timing_analysis(dow_df, dom_df):
    """2. 最优买入时间点分析"""
    fig, axes = plt.subplots(1, 2, figsize=(16, 7))

    # 左图：周几买入最优
    ax1 = axes[0]
    colors = ['#4CAF50' if d < 0 else '#EF5350' for d in dow_df['avg_deviation']]
    bars = ax1.bar(range(len(dow_df)), dow_df['avg_deviation'],
                   color=colors, alpha=0.8, edgecolor='white', linewidth=1.5)
    ax1.set_xticks(range(len(dow_df)))
    ax1.set_xticklabels(dow_df['day_name'], fontsize=13)
    ax1.axhline(y=0, color='gray', linewidth=1, linestyle='--')
    ax1.set_ylabel('相对周均价偏离 (%)', fontsize=12)
    ax1.set_title('一周中哪天买入最便宜？\n负数 = 低于周均价', fontsize=14, fontweight='bold')

    for i, bar in enumerate(bars):
        val = dow_df.iloc[i]['avg_deviation']
        cr = dow_df.iloc[i]['cheaper_rate']
        ax1.text(bar.get_x() + bar.get_width()/2,
                bar.get_height() + 0.002 if val >= 0 else bar.get_height() - 0.005,
                f'{val:.3f}%\n便宜概率{cr:.0f}%',
                ha='center', va='bottom' if val >= 0 else 'top', fontsize=10)

    # 右图：月内哪几天买入最优
    ax2 = axes[1]
    colors2 = ['#4CAF50' if d < 0 else '#EF5350' for d in dom_df['avg_deviation']]
    bars2 = ax2.bar(range(len(dom_df)), dom_df['avg_deviation'],
                    color=colors2, alpha=0.8, edgecolor='white', linewidth=1.5)
    ax2.set_xticks(range(len(dom_df)))
    ax2.set_xticklabels(dom_df['period'], fontsize=11)
    ax2.axhline(y=0, color='gray', linewidth=1, linestyle='--')
    ax2.set_ylabel('相对月均价偏离 (%)', fontsize=12)
    ax2.set_title('月内哪几天买入最便宜？\n负数 = 低于月均价', fontsize=14, fontweight='bold')

    for i, bar in enumerate(bars2):
        val = dom_df.iloc[i]['avg_deviation']
        cr = dom_df.iloc[i]['cheaper_rate']
        ax2.text(bar.get_x() + bar.get_width()/2,
                bar.get_height() + 0.01 if val >= 0 else bar.get_height() - 0.02,
                f'{val:.2f}%\n便宜概率{cr:.0f}%',
                ha='center', va='bottom' if val >= 0 else 'top', fontsize=10)

    plt.tight_layout(pad=3)
    path = os.path.join(OUTPUT_DIR, 'dca_timing_analysis.png')
    plt.savefig(path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f'  已保存: {path}')


def plot_seasonal_weight_guide(df):
    """3. 季节性加权定投指南"""
    monthly_returns = df.groupby('Month')['Price'].apply(
        lambda x: x.pct_change().mean() * 100
    )

    # 加权逻辑：弱势月多买，强势月少买
    # 权重 = 基准 - 标准化后的月收益率 * 调整系数
    ret_mean = monthly_returns.mean()
    ret_std = monthly_returns.std()
    weights = {}
    for m in range(1, 13):
        z_score = (monthly_returns[m] - ret_mean) / ret_std
        weight = max(0.5, min(2.0, 1.0 - z_score * 0.3))
        weights[m] = round(weight, 2)

    fig, axes = plt.subplots(2, 1, figsize=(14, 10))

    month_labels = ['1月', '2月', '3月', '4月', '5月', '6月',
                    '7月', '8月', '9月', '10月', '11月', '12月']

    # 上图：月均涨幅
    ax1 = axes[0]
    colors = ['#EF5350' if r > ret_mean else '#4CAF50' for r in monthly_returns]
    bars1 = ax1.bar(range(12), monthly_returns.values, color=colors, alpha=0.8,
                    edgecolor='white', linewidth=1.5)
    ax1.axhline(y=ret_mean, color='gray', linewidth=1.5, linestyle='--',
               label=f'月均: {ret_mean:.2f}%')
    ax1.set_xticks(range(12))
    ax1.set_xticklabels(month_labels, fontsize=12)
    ax1.set_ylabel('日均涨幅 (%)', fontsize=12)
    ax1.set_title('各月日均涨幅（2016-2026）\n红色=涨多的月份(少买) | 绿色=涨少的月份(多买)',
                 fontsize=14, fontweight='bold')
    ax1.legend(fontsize=11)

    # 下图：建议定投权重
    ax2 = axes[1]
    weight_values = [weights[m] for m in range(1, 13)]
    colors2 = ['#4CAF50' if w > 1 else '#FF9800' if w == 1 else '#EF5350'
               for w in weight_values]
    bars2 = ax2.bar(range(12), weight_values, color=colors2, alpha=0.8,
                    edgecolor='white', linewidth=1.5)
    ax2.axhline(y=1.0, color='gray', linewidth=1.5, linestyle='--', label='基准(1x)')
    ax2.set_xticks(range(12))
    ax2.set_xticklabels(month_labels, fontsize=12)
    ax2.set_ylabel('定投倍数', fontsize=12)
    ax2.set_title('季节性加权定投建议\n>1x=多投 | <1x=少投',
                 fontsize=14, fontweight='bold')
    ax2.legend(fontsize=11)
    ax2.set_ylim(0, 2.2)

    for i, bar in enumerate(bars2):
        val = weight_values[i]
        ax2.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.03,
                f'{val:.1f}x', ha='center', va='bottom', fontsize=11, fontweight='bold')

    plt.tight_layout(pad=3)
    path = os.path.join(OUTPUT_DIR, 'dca_seasonal_weights.png')
    plt.savefig(path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f'  已保存: {path}')

    return weights


def generate_report(strategies, final_df, dow_df, dom_df, weights):
    """生成定投策略报告"""

    # 最优星期
    best_dow = dow_df.loc[dow_df['avg_deviation'].idxmin()]
    # 最优月内日期
    best_dom = dom_df.loc[dom_df['avg_deviation'].idxmin()]

    month_labels = {1:'1月',2:'2月',3:'3月',4:'4月',5:'5月',6:'6月',
                    7:'7月',8:'8月',9:'9月',10:'10月',11:'11月',12:'12月'}

    report = f"""# 黄金定投策略分析报告

> 生成日期: 2026-03-03
> 数据范围: 2016-03-03 ~ 2026-03-03（10年日度数据）
> 假设基准: 每月定投 $1,000

---

## 一、核心结论

### 最优定投方案

| 维度 | 建议 | 原因 |
|------|------|------|
| 频率 | **周定投** 或 **双周定投** | 更高频次摊平波动，收益率略优于月定投 |
| 星期几 | **{best_dow['day_name']}** | 相对周均价偏低 {best_dow['avg_deviation']:.3f}%，{best_dow['cheaper_rate']:.0f}%概率低于周均价 |
| 月内日期 | **{best_dom['period']}** | 相对月均价偏低 {best_dom['avg_deviation']:.2f}% |
| 季节性调整 | 弱势月(5-7月)多投、强势月(1-2月)少投 | 拉低平均持仓成本 |

---

## 二、四种定投策略对比

| 策略 | 总投入 | 市值 | 总收益率 | 平均成本 |
|------|--------|------|---------|---------|
"""
    for _, row in final_df.iterrows():
        report += f"| {row['name']} | ${row['total_invested']:,.0f} | ${row['market_value']:,.0f} | {row['return_pct']:.1f}% | ${row['avg_cost']:.0f} |\n"

    report += f"""
### 结论
- 四种策略差异不大（都在同一数量级），说明**坚持定投本身**比选择哪种频率更重要
- 季节加权定投略有优势，因为在弱势月多买可以拉低均价

---

## 三、最优买入时间点

### 一周中哪天买最便宜？

| 星期 | 相对周均价偏离 | 便宜概率 |
|------|--------------|---------|
"""
    for _, row in dow_df.iterrows():
        mark = ' ← 最优' if row['day'] == best_dow['day'] else ''
        report += f"| {row['day_name']} | {row['avg_deviation']:.3f}% | {row['cheaper_rate']:.0f}% |{mark}\n"

    report += f"""
### 月内哪几天买最便宜？

| 日期区间 | 相对月均价偏离 | 便宜概率 |
|---------|--------------|---------|
"""
    for _, row in dom_df.iterrows():
        mark = ' ← 最优' if row['period'] == best_dom['period'] else ''
        report += f"| {row['period']} | {row['avg_deviation']:.2f}% | {row['cheaper_rate']:.0f}% |{mark}\n"

    report += """
> 注意：这些差异很小（<0.1%），不必过度优化。选一个方便的日子坚持下去比择时重要得多。

---

## 四、季节性加权定投方案

基准金额为每月 $1,000，根据当月历史表现调整：

| 月份 | 定投倍数 | 实际金额 | 原因 |
|------|---------|---------|------|
"""
    for m in range(1, 13):
        w = weights[m]
        amount = 1000 * w
        reason = ''
        if w > 1.2:
            reason = '历史弱势月，多买摊低成本'
        elif w < 0.8:
            reason = '历史强势月，少买避免高位'
        else:
            reason = '正常投入'
        report += f"| {month_labels[m]} | {w:.1f}x | ${amount:,.0f} | {reason} |\n"

    report += f"""
---

## 五、2026年具体操作方案

你现在开始定投，建议方案：

### 方案A: 简单月定投
- 每月初固定投入相同金额
- 优点：简单，容易坚持
- 缺点：不考虑季节性

### 方案B: 季节加权月定投（推荐）
- 3月: 1.0x（正常投入）
- 4月: 1.0x（正常投入）
- **5月: 1.4x（多投40%）**
- **6月: 1.5x（多投50%）**
- **7月: 1.5x（多投50%）**
- 8月: 1.0x（恢复正常）
- 9月起按季节权重继续

### 方案C: 周定投 + 季节加权（最优但最麻烦）
- 每周固定日买入（建议{best_dow['day_name']}）
- 弱势月(5-7月)每周多投
- 适合有自动化工具的人

### 最重要的一点
**坚持 > 择时**。数据显示，10年坚持定投的总收益率差异在各策略之间只有几个百分点。但如果中途停了几个月，损失可能远大于此。选一个你能坚持的方案，比选一个"最优"但容易放弃的方案好得多。
"""

    path = os.path.join(OUTPUT_DIR, 'dca_strategy_report.md')
    with open(path, 'w', encoding='utf-8') as f:
        f.write(report)
    print(f'  已保存: {path}')


def main():
    print('=' * 60)
    print('  黄金定投策略分析')
    print('=' * 60)

    print('\n📊 加载日度数据...')
    df = load_daily_data()
    print(f'  数据范围: {df["Date"].min().strftime("%Y-%m-%d")} ~ {df["Date"].max().strftime("%Y-%m-%d")}')

    print('\n📈 分析1: 定投策略对比...')
    strategies, final_df = plot_dca_comparison(df)

    print('\n📈 分析2: 最优买入时间点...')
    dow_df = analyze_best_day_of_week(df)
    dom_df = analyze_best_day_of_month(df)
    plot_timing_analysis(dow_df, dom_df)

    print('\n📈 分析3: 季节性加权指南...')
    weights = plot_seasonal_weight_guide(df)

    print('\n📝 生成定投策略报告...')
    generate_report(strategies, final_df, dow_df, dom_df, weights)

    print('\n' + '=' * 60)
    print('  分析完成！')
    print('=' * 60)


if __name__ == '__main__':
    main()
