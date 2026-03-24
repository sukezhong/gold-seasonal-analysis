#!/usr/bin/env python3
"""
清明节/4月季节性交易策略回测
用2016-2025年日数据，找出最优买入/卖出时间窗口
"""

import pandas as pd
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import rcParams
from datetime import timedelta
import os
import warnings
warnings.filterwarnings('ignore')

rcParams['font.sans-serif'] = ['PingFang SC', 'Heiti SC', 'STHeiti', 'SimHei', 'Arial Unicode MS']
rcParams['axes.unicode_minus'] = False

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
OUTPUT_DIR = os.path.join(BASE_DIR, 'output')
os.makedirs(OUTPUT_DIR, exist_ok=True)

# 清明节日期
QINGMING_DATES = {
    2016: '2016-04-04',
    2017: '2017-04-04',
    2018: '2018-04-05',
    2019: '2019-04-05',
    2020: '2020-04-04',
    2021: '2021-04-04',
    2022: '2022-04-05',
    2023: '2023-04-05',
    2024: '2024-04-04',
    2025: '2025-04-04',
}


def load_daily_data():
    csv_path = os.path.join(BASE_DIR, 'chart_20260303T071212.csv')
    if not os.path.exists(csv_path):
        csv_path = os.path.expanduser('~/Downloads/chart_20260303T071212.csv')
    df = pd.read_csv(csv_path, encoding='utf-8-sig')
    df.columns = [c.strip().strip('"') for c in df.columns]
    if 'Value' in df.columns:
        df = df.rename(columns={'Value': 'Price'})
    if 'Date' not in df.columns:
        df.columns = ['Date', 'Price']
    df['Date'] = pd.to_datetime(df['Date'])
    df['Price'] = pd.to_numeric(df['Price'], errors='coerce')
    df = df[df['Price'] > 0].sort_values('Date').reset_index(drop=True)
    return df


def get_trading_day(df, target_date, direction='before'):
    """找到目标日期最近的交易日"""
    target = pd.to_datetime(target_date)
    if direction == 'before':
        valid = df[df['Date'] <= target]
        return valid.iloc[-1] if len(valid) > 0 else None
    else:
        valid = df[df['Date'] >= target]
        return valid.iloc[0] if len(valid) > 0 else None


def get_nth_trading_day(df, base_date, n):
    """从base_date往前/后找第n个交易日（n>0往后，n<0往前）"""
    base = pd.to_datetime(base_date)
    if n == 0:
        row = get_trading_day(df, base, 'before')
        return row
    elif n > 0:
        future = df[df['Date'] > base]
        if len(future) >= n:
            return future.iloc[n - 1]
        return None
    else:
        past = df[df['Date'] < base]
        if len(past) >= abs(n):
            return past.iloc[n]  # n is negative, so this indexes from end
        return None


def backtest_all_windows(df):
    """回测所有可能的买入/卖出窗口组合"""
    # 买入时间点：清明前15到前1个交易日
    # 卖出时间点：清明后1到后15个交易日
    buy_offsets = list(range(-15, 0))   # -15 to -1 (before Qingming)
    sell_offsets = list(range(1, 16))    # 1 to 15 (after Qingming)

    results = []

    for buy_n in buy_offsets:
        for sell_n in sell_offsets:
            yearly_returns = []
            yearly_details = []

            for year, qm_date in QINGMING_DATES.items():
                # 2025年数据可能不完整
                buy_row = get_nth_trading_day(df, qm_date, buy_n)
                sell_row = get_nth_trading_day(df, qm_date, sell_n)

                if buy_row is None or sell_row is None:
                    continue

                buy_price = buy_row['Price']
                sell_price = sell_row['Price']
                ret = (sell_price - buy_price) / buy_price * 100

                yearly_returns.append(ret)
                yearly_details.append({
                    'year': year,
                    'buy_date': buy_row['Date'].strftime('%m-%d'),
                    'buy_price': buy_price,
                    'sell_date': sell_row['Date'].strftime('%m-%d'),
                    'sell_price': sell_price,
                    'return_pct': ret
                })

            if len(yearly_returns) >= 5:
                avg_ret = np.mean(yearly_returns)
                win_rate = sum(1 for r in yearly_returns if r > 0) / len(yearly_returns) * 100
                max_loss = min(yearly_returns)
                max_gain = max(yearly_returns)
                sharpe = np.mean(yearly_returns) / np.std(yearly_returns) if np.std(yearly_returns) > 0 else 0

                results.append({
                    'buy_offset': buy_n,
                    'sell_offset': sell_n,
                    'hold_days': sell_n - buy_n,
                    'avg_return': avg_ret,
                    'win_rate': win_rate,
                    'max_loss': max_loss,
                    'max_gain': max_gain,
                    'sharpe': sharpe,
                    'n_years': len(yearly_returns),
                    'details': yearly_details
                })

    return pd.DataFrame(results)


def plot_heatmap(results_df):
    """1. 热力图：不同买入/卖出时间点的平均收益率"""
    fig, axes = plt.subplots(1, 2, figsize=(20, 8))

    for idx, (metric, title, cmap) in enumerate([
        ('avg_return', '平均收益率 (%)', 'RdYlGn'),
        ('win_rate', '胜率 (%)', 'RdYlGn'),
    ]):
        ax = axes[idx]
        pivot = results_df.pivot_table(index='buy_offset', columns='sell_offset',
                                        values=metric, aggfunc='first')

        im = ax.imshow(pivot.values, cmap=cmap, aspect='auto',
                       interpolation='nearest')
        ax.set_xticks(range(len(pivot.columns)))
        ax.set_xticklabels([f'+{c}' for c in pivot.columns], fontsize=9)
        ax.set_yticks(range(len(pivot.index)))
        ax.set_yticklabels([str(r) for r in pivot.index], fontsize=9)
        ax.set_xlabel('卖出时间点（清明后第N个交易日）', fontsize=12)
        ax.set_ylabel('买入时间点（清明前第N个交易日）', fontsize=12)
        ax.set_title(title, fontsize=14, fontweight='bold')

        # 标注数值
        for i in range(len(pivot.index)):
            for j in range(len(pivot.columns)):
                val = pivot.values[i, j]
                if not np.isnan(val):
                    text_color = 'white' if abs(val - pivot.values.mean()) > pivot.values.std() else 'black'
                    ax.text(j, i, f'{val:.1f}', ha='center', va='center',
                           fontsize=6.5, color=text_color)

        plt.colorbar(im, ax=ax, shrink=0.8)

    plt.suptitle('清明节交易策略回测（2016-2025）\n买入/卖出时间点 vs 收益', fontsize=16, fontweight='bold')
    plt.tight_layout(rect=[0, 0, 1, 0.93])
    path = os.path.join(OUTPUT_DIR, 'april_strategy_heatmap.png')
    plt.savefig(path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f'  已保存: {path}')


def find_top_strategies(results_df):
    """找出最优策略"""
    # 综合评分：收益率权重40% + 胜率权重40% + 夏普权重20%
    df = results_df.copy()
    df['score'] = (
        df['avg_return'].rank(pct=True) * 0.4 +
        df['win_rate'].rank(pct=True) * 0.4 +
        df['sharpe'].rank(pct=True) * 0.2
    )
    top = df.nlargest(10, 'score')
    return top


def plot_top_strategies(results_df, top_strategies):
    """2. Top策略详情图"""
    fig, axes = plt.subplots(2, 2, figsize=(18, 14))

    # 左上：Top10策略对比
    ax1 = axes[0][0]
    top10 = top_strategies.head(10)
    labels = [f"买T{row['buy_offset']} 卖T+{row['sell_offset']}" for _, row in top10.iterrows()]
    x = range(len(labels))

    bars = ax1.bar(x, top10['avg_return'], color='#EF5350', alpha=0.8, width=0.6)
    ax1.set_xticks(x)
    ax1.set_xticklabels(labels, rotation=45, ha='right', fontsize=10)
    ax1.set_ylabel('平均收益率 (%)', fontsize=12)
    ax1.set_title('Top 10 策略（综合评分）', fontsize=14, fontweight='bold')
    for i, bar in enumerate(bars):
        wr = top10.iloc[i]['win_rate']
        ax1.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.1,
                f'{bar.get_height():.1f}%\n胜率{wr:.0f}%',
                ha='center', va='bottom', fontsize=9)

    # 右上：最优策略的逐年表现
    ax2 = axes[0][1]
    best = top_strategies.iloc[0]
    details = best['details']
    years = [d['year'] for d in details]
    returns = [d['return_pct'] for d in details]
    colors = ['#EF5350' if r > 0 else '#42A5F5' for r in returns]
    ax2.bar(years, returns, color=colors, alpha=0.8, width=0.6)
    ax2.axhline(y=0, color='gray', linewidth=0.8, linestyle='--')
    ax2.set_title(f"最优策略逐年表现\n买入: 清明前{abs(best['buy_offset'])}个交易日 | 卖出: 清明后{best['sell_offset']}个交易日",
                 fontsize=13, fontweight='bold')
    ax2.set_ylabel('收益率 (%)', fontsize=12)
    for i, (y, r) in enumerate(zip(years, returns)):
        ax2.text(y, r + (0.2 if r > 0 else -0.3), f'{r:.1f}%',
                ha='center', va='bottom' if r > 0 else 'top', fontsize=9)

    # 左下：持仓天数 vs 收益率
    ax3 = axes[1][0]
    hold_stats = results_df.groupby('hold_days').agg({
        'avg_return': 'max',
        'win_rate': 'max'
    }).reset_index()
    ax3.plot(hold_stats['hold_days'], hold_stats['avg_return'], 'o-',
            color='#EF5350', linewidth=2, markersize=6, label='最优平均收益率')
    ax3_twin = ax3.twinx()
    ax3_twin.plot(hold_stats['hold_days'], hold_stats['win_rate'], 's--',
                 color='#42A5F5', linewidth=2, markersize=6, label='最优胜率')
    ax3.set_xlabel('持仓交易日数', fontsize=12)
    ax3.set_ylabel('最优平均收益率 (%)', fontsize=12, color='#EF5350')
    ax3_twin.set_ylabel('最优胜率 (%)', fontsize=12, color='#42A5F5')
    ax3.set_title('持仓天数 vs 收益/胜率', fontsize=14, fontweight='bold')
    lines1, labels1 = ax3.get_legend_handles_labels()
    lines2, labels2 = ax3_twin.get_legend_handles_labels()
    ax3.legend(lines1 + lines2, labels1 + labels2, fontsize=10)

    # 右下：最优策略累计收益（如果每年都做）
    ax4 = axes[1][1]
    cumulative = 100
    cum_values = [100]
    cum_years = [details[0]['year'] - 1]
    for d in details:
        cumulative *= (1 + d['return_pct'] / 100)
        cum_values.append(cumulative)
        cum_years.append(d['year'])

    ax4.plot(cum_years, cum_values, 'o-', color='#EF5350', linewidth=2.5, markersize=8)
    ax4.fill_between(cum_years, 100, cum_values, alpha=0.2, color='#EF5350')
    ax4.axhline(y=100, color='gray', linewidth=0.8, linestyle='--')
    total_ret = (cumulative / 100 - 1) * 100
    ax4.set_title(f"最优策略累计收益 (初始=100)\n10年累计: +{total_ret:.1f}%", fontsize=13, fontweight='bold')
    ax4.set_ylabel('累计净值', fontsize=12)
    ax4.set_xlabel('年份', fontsize=12)

    for i, (y, v) in enumerate(zip(cum_years[1:], cum_values[1:])):
        ax4.text(y, v + 1, f'{v:.0f}', ha='center', va='bottom', fontsize=9)

    plt.tight_layout(pad=3)
    path = os.path.join(OUTPUT_DIR, 'april_strategy_top.png')
    plt.savefig(path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f'  已保存: {path}')


def plot_2025_recommendation(df, top_strategies):
    """3. 2025/2026年操作建议时间线"""
    best = top_strategies.iloc[0]
    buy_offset = best['buy_offset']
    sell_offset = best['sell_offset']

    # 2025清明 = 4月4日
    qm_2025 = pd.to_datetime('2025-04-04')

    # 找实际交易日
    buy_row = get_nth_trading_day(df, '2025-04-04', buy_offset)
    sell_row = get_nth_trading_day(df, '2025-04-04', sell_offset)

    # 取3月到4月底的数据
    window = df[(df['Date'] >= '2025-03-01') & (df['Date'] <= '2025-04-30')].copy()

    # 也显示Top3策略的窗口
    top3 = top_strategies.head(3)

    fig, ax = plt.subplots(figsize=(16, 8))

    ax.plot(window['Date'], window['Price'], 'k-', linewidth=2, label='金价')

    colors = ['#E53935', '#FF9800', '#4CAF50']
    for i, (_, row) in enumerate(top3.iterrows()):
        b = get_nth_trading_day(df, '2025-04-04', row['buy_offset'])
        s = get_nth_trading_day(df, '2025-04-04', row['sell_offset'])
        if b is not None and s is not None:
            ax.axvspan(b['Date'], s['Date'], alpha=0.15, color=colors[i],
                      label=f"策略{i+1}: T{row['buy_offset']}→T+{row['sell_offset']} "
                            f"(均收益{row['avg_return']:.1f}%, 胜率{row['win_rate']:.0f}%)")
            ax.axvline(b['Date'], color=colors[i], linewidth=1.5, linestyle='--', alpha=0.7)
            ax.axvline(s['Date'], color=colors[i], linewidth=1.5, linestyle=':', alpha=0.7)

    # 标注清明
    ax.axvline(qm_2025, color='purple', linewidth=2, linestyle='-', alpha=0.8, label='清明节 4/4')

    ax.set_title('2025年清明节策略窗口示意（Top 3策略）', fontsize=16, fontweight='bold')
    ax.set_xlabel('日期', fontsize=12)
    ax.set_ylabel('金价 (USD)', fontsize=12)
    ax.legend(fontsize=11, loc='upper left')
    ax.grid(True, alpha=0.3)

    plt.tight_layout()
    path = os.path.join(OUTPUT_DIR, 'april_strategy_2025.png')
    plt.savefig(path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f'  已保存: {path}')


def plot_2026_recommendation(df, top_strategies):
    """4. 2026年操作建议"""
    # 2026清明 = 4月5日
    qm_2026 = pd.to_datetime('2026-04-05')
    top3 = top_strategies.head(3)

    fig, ax = plt.subplots(figsize=(16, 8))

    # 显示现有数据（到2026-03-03）
    recent = df[df['Date'] >= '2026-01-01'].copy()
    ax.plot(recent['Date'], recent['Price'], 'k-', linewidth=2, label='金价（实际）')

    # 预估未来窗口
    last_price = df.iloc[-1]['Price']
    last_date = df.iloc[-1]['Date']

    # 从最后日期延伸到4月底
    future_dates = pd.date_range(last_date + timedelta(days=1), '2026-04-30', freq='B')
    ax.axhline(y=last_price, color='gray', linewidth=1, linestyle=':', alpha=0.5)

    colors = ['#E53935', '#FF9800', '#4CAF50']
    for i, (_, row) in enumerate(top3.iterrows()):
        # 计算买入和卖出的大致日期
        buy_days = abs(row['buy_offset'])
        sell_days = row['sell_offset']

        # 近似：清明前N个交易日 ≈ 清明前N*1.4个自然日
        buy_date = qm_2026 - timedelta(days=int(buy_days * 1.4))
        sell_date = qm_2026 + timedelta(days=int(sell_days * 1.4))

        # 跳过周末
        while buy_date.weekday() >= 5:
            buy_date -= timedelta(days=1)
        while sell_date.weekday() >= 5:
            sell_date += timedelta(days=1)

        ax.axvspan(buy_date, sell_date, alpha=0.15, color=colors[i],
                  label=f"策略{i+1}: ~{buy_date.strftime('%m/%d')}买 → ~{sell_date.strftime('%m/%d')}卖\n"
                        f"  历史均收益{row['avg_return']:.1f}%, 胜率{row['win_rate']:.0f}%, "
                        f"持仓~{row['hold_days']}个交易日")

        # 标注买入卖出点
        ax.annotate(f'买入\n~{buy_date.strftime("%m/%d")}',
                   xy=(buy_date, last_price * 0.98),
                   fontsize=10, color=colors[i], fontweight='bold',
                   ha='center')
        ax.annotate(f'卖出\n~{sell_date.strftime("%m/%d")}',
                   xy=(sell_date, last_price * 1.02),
                   fontsize=10, color=colors[i], fontweight='bold',
                   ha='center')

    ax.axvline(qm_2026, color='purple', linewidth=2, linestyle='-', alpha=0.8, label='清明节 4/5')

    ax.set_title('2026年清明节策略操作建议\n基于2016-2025年回测最优窗口', fontsize=16, fontweight='bold')
    ax.set_xlabel('日期', fontsize=12)
    ax.set_ylabel('金价 (USD)', fontsize=12)
    ax.legend(fontsize=10, loc='upper left')
    ax.grid(True, alpha=0.3)

    plt.tight_layout()
    path = os.path.join(OUTPUT_DIR, 'april_strategy_2026.png')
    plt.savefig(path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f'  已保存: {path}')


def generate_report(top_strategies, results_df):
    """生成策略报告"""
    top3 = top_strategies.head(3)

    report = """# 清明节黄金季节性交易策略

> 生成日期: 2026-03-03
> 回测区间: 2016-2025（10年）
> 标的: 黄金（LBMA PM Fix / 现货）

---

## 一、策略概述

基于清明节前后黄金季节性效应，回测了所有可能的「买入时间点 × 卖出时间点」组合（共225种），找出最优窗口。

---

## 二、Top 3 最优策略

"""
    for i, (_, row) in enumerate(top3.iterrows(), 1):
        buy_n = abs(row['buy_offset'])
        sell_n = row['sell_offset']
        details = row['details']

        report += f"""### 策略{i}: 清明前{buy_n}个交易日买入 → 清明后{sell_n}个交易日卖出

| 指标 | 数值 |
|------|------|
| 持仓交易日 | ~{row['hold_days']}天 |
| 10年平均收益率 | **{row['avg_return']:.2f}%** |
| 胜率 | **{row['win_rate']:.0f}%** |
| 最大单年收益 | +{row['max_gain']:.1f}% |
| 最大单年亏损 | {row['max_loss']:.1f}% |
| 夏普比率 | {row['sharpe']:.2f} |

**逐年明细：**

| 年份 | 买入日 | 买入价 | 卖出日 | 卖出价 | 收益率 |
|------|--------|--------|--------|--------|--------|
"""
        for d in details:
            emoji = '✅' if d['return_pct'] > 0 else '❌'
            report += f"| {d['year']} | {d['buy_date']} | ${d['buy_price']:.1f} | {d['sell_date']} | ${d['sell_price']:.1f} | {d['return_pct']:+.1f}% {emoji} |\n"
        report += '\n'

    # 2026年操作建议
    qm_2026 = pd.to_datetime('2026-04-05')
    report += """---

## 三、2026年操作建议

2026年清明节：**4月5日（周日）**，清明假期4月4日-4月6日

"""
    for i, (_, row) in enumerate(top3.iterrows(), 1):
        buy_n = abs(row['buy_offset'])
        sell_n = row['sell_offset']
        buy_date = qm_2026 - pd.Timedelta(days=int(buy_n * 1.4))
        sell_date = qm_2026 + pd.Timedelta(days=int(sell_n * 1.4))
        while buy_date.weekday() >= 5:
            buy_date -= pd.Timedelta(days=1)
        while sell_date.weekday() >= 5:
            sell_date += pd.Timedelta(days=1)

        report += f"""### 策略{i}
- **买入**: ~{buy_date.strftime('%m月%d日')}（清明前{buy_n}个交易日）
- **卖出**: ~{sell_date.strftime('%m月%d日')}（清明后{sell_n}个交易日）
- **持仓**: ~{row['hold_days']}个交易日
- **历史胜率**: {row['win_rate']:.0f}% | **历史均收益**: {row['avg_return']:.1f}%

"""

    report += """---

## 四、风险提示

1. **历史不代表未来**：10年样本量有限，策略可能在未来失效
2. **交易成本**：点差、手续费会侵蚀收益，实际收益低于回测
3. **滑点风险**：如果很多人在同一窗口交易，会影响成交价格
4. **黑天鹅**：突发事件可能打破季节性规律
5. **仓位管理**：建议单次投入不超过总资金的10-20%
6. **止损必须设**：建议设置-3%止损，保护本金

## 五、操作形式建议

| 形式 | 适合度 | 说明 |
|------|--------|------|
| 黄金ETF（如GLD/IAU） | ⭐⭐⭐⭐⭐ | 流动性好，交易成本低 |
| 纸黄金 | ⭐⭐⭐⭐ | 银行渠道方便，但点差较大 |
| 黄金期货 | ⭐⭐⭐ | 有杠杆，需要更严格的止损 |
| 实物黄金 | ⭐⭐ | 买卖价差大，不适合短期策略 |
"""

    path = os.path.join(OUTPUT_DIR, 'april_strategy_report.md')
    with open(path, 'w', encoding='utf-8') as f:
        f.write(report)
    print(f'  已保存: {path}')


def main():
    print('=' * 60)
    print('  清明节黄金交易策略回测')
    print('=' * 60)

    print('\n📊 加载日度数据...')
    df = load_daily_data()
    print(f'  数据范围: {df["Date"].min().strftime("%Y-%m-%d")} ~ {df["Date"].max().strftime("%Y-%m-%d")}')

    print('\n🔄 回测所有买入/卖出窗口组合（225种）...')
    results_df = backtest_all_windows(df)
    print(f'  共计算 {len(results_df)} 种有效组合')

    print('\n📈 图表1: 收益率/胜率热力图...')
    plot_heatmap(results_df)

    print('\n🏆 寻找最优策略...')
    top_strategies = find_top_strategies(results_df)
    top3 = top_strategies.head(3)
    for i, (_, row) in enumerate(top3.iterrows(), 1):
        print(f'  策略{i}: 买T{row["buy_offset"]} 卖T+{row["sell_offset"]} '
              f'| 均收益{row["avg_return"]:.1f}% | 胜率{row["win_rate"]:.0f}% '
              f'| 夏普{row["sharpe"]:.2f}')

    print('\n📈 图表2: Top策略详情...')
    plot_top_strategies(results_df, top_strategies)

    print('\n📈 图表3: 2025年策略窗口...')
    plot_2025_recommendation(df, top_strategies)

    print('\n📈 图表4: 2026年操作建议...')
    plot_2026_recommendation(df, top_strategies)

    print('\n📝 生成策略报告...')
    generate_report(top_strategies, results_df)

    print('\n' + '=' * 60)
    print('  回测完成！')
    print('=' * 60)


if __name__ == '__main__':
    main()
