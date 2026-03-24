#!/usr/bin/env python3
"""
黄金价格与中国节假日关系分析
分析 2016-2026 年黄金价格在中国主要节假日前后的规律性模式
"""

import pandas as pd
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import rcParams
from scipy import stats
from datetime import datetime, timedelta
import os
import warnings
warnings.filterwarnings('ignore')

# ─── 中文字体设置 ───────────────────────────────────────────────
rcParams['font.sans-serif'] = ['PingFang SC', 'Heiti SC', 'STHeiti', 'SimHei', 'Arial Unicode MS']
rcParams['axes.unicode_minus'] = False

OUTPUT_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'output')
os.makedirs(OUTPUT_DIR, exist_ok=True)

# ─── 中国节假日日期定义 ───────────────────────────────────────────
# 格式: (假期开始日, 假期结束日)
# 数据来源：国务院每年发布的节假日安排

HOLIDAYS = {
    '元旦': {
        2017: ('2016-12-31', '2017-01-02'),
        2018: ('2017-12-30', '2018-01-01'),
        2019: ('2018-12-30', '2019-01-01'),
        2020: ('2020-01-01', '2020-01-01'),
        2021: ('2021-01-01', '2021-01-03'),
        2022: ('2022-01-01', '2022-01-03'),
        2023: ('2022-12-31', '2023-01-02'),
        2024: ('2024-01-01', '2024-01-01'),
        2025: ('2025-01-01', '2025-01-01'),
        2026: ('2026-01-01', '2026-01-03'),
    },
    '春节': {
        2016: ('2016-02-07', '2016-02-13'),
        2017: ('2017-01-27', '2017-02-02'),
        2018: ('2018-02-15', '2018-02-21'),
        2019: ('2019-02-04', '2019-02-10'),
        2020: ('2020-01-24', '2020-01-30'),
        2021: ('2021-02-11', '2021-02-17'),
        2022: ('2022-01-31', '2022-02-06'),
        2023: ('2023-01-21', '2023-01-27'),
        2024: ('2024-02-10', '2024-02-17'),
        2025: ('2025-01-28', '2025-02-04'),
        2026: ('2026-02-17', '2026-02-23'),
    },
    '清明节': {
        2016: ('2016-04-02', '2016-04-04'),
        2017: ('2017-04-02', '2017-04-04'),
        2018: ('2018-04-05', '2018-04-07'),
        2019: ('2019-04-05', '2019-04-07'),
        2020: ('2020-04-04', '2020-04-06'),
        2021: ('2021-04-03', '2021-04-05'),
        2022: ('2022-04-03', '2022-04-05'),
        2023: ('2023-04-05', '2023-04-05'),
        2024: ('2024-04-04', '2024-04-06'),
        2025: ('2025-04-04', '2025-04-06'),
    },
    '劳动节': {
        2016: ('2016-04-30', '2016-05-02'),
        2017: ('2017-04-29', '2017-05-01'),
        2018: ('2018-04-29', '2018-05-01'),
        2019: ('2019-05-01', '2019-05-04'),
        2020: ('2020-05-01', '2020-05-05'),
        2021: ('2021-05-01', '2021-05-05'),
        2022: ('2022-04-30', '2022-05-04'),
        2023: ('2023-04-29', '2023-05-03'),
        2024: ('2024-05-01', '2024-05-05'),
        2025: ('2025-05-01', '2025-05-05'),
    },
    '端午节': {
        2016: ('2016-06-09', '2016-06-11'),
        2017: ('2017-05-28', '2017-05-30'),
        2018: ('2018-06-16', '2018-06-18'),
        2019: ('2019-06-07', '2019-06-09'),
        2020: ('2020-06-25', '2020-06-27'),
        2021: ('2021-06-12', '2021-06-14'),
        2022: ('2022-06-03', '2022-06-05'),
        2023: ('2023-06-22', '2023-06-24'),
        2024: ('2024-06-08', '2024-06-10'),
        2025: ('2025-05-31', '2025-06-02'),
    },
    '中秋节': {
        2016: ('2016-09-15', '2016-09-17'),
        2017: ('2017-10-04', '2017-10-04'),  # 2017年中秋与国庆重叠
        2018: ('2018-09-22', '2018-09-24'),
        2019: ('2019-09-13', '2019-09-15'),
        2020: ('2020-10-01', '2020-10-01'),  # 2020年中秋与国庆重叠
        2021: ('2021-09-19', '2021-09-21'),
        2022: ('2022-09-10', '2022-09-12'),
        2023: ('2023-09-29', '2023-09-29'),  # 与国庆相连
        2024: ('2024-09-15', '2024-09-17'),
        2025: ('2025-10-06', '2025-10-06'),  # 与国庆重叠
    },
    '国庆节': {
        2016: ('2016-10-01', '2016-10-07'),
        2017: ('2017-10-01', '2017-10-08'),  # 含中秋
        2018: ('2018-10-01', '2018-10-07'),
        2019: ('2019-10-01', '2019-10-07'),
        2020: ('2020-10-01', '2020-10-08'),  # 含中秋
        2021: ('2021-10-01', '2021-10-07'),
        2022: ('2022-10-01', '2022-10-07'),
        2023: ('2023-10-01', '2023-10-06'),  # 含中秋
        2024: ('2024-10-01', '2024-10-07'),
        2025: ('2025-10-01', '2025-10-08'),  # 含中秋
    },
}


def load_data(filepath):
    """加载并清洗黄金价格数据"""
    df = pd.read_csv(filepath, encoding='utf-8-sig')
    df.columns = ['Date', 'Price']
    df['Date'] = pd.to_datetime(df['Date'], format='%m/%d/%Y')
    df['Price'] = pd.to_numeric(df['Price'], errors='coerce')

    # 移除异常值 (价格为0或NaN)
    invalid_count = ((df['Price'] == 0) | df['Price'].isna()).sum()
    if invalid_count > 0:
        print(f"  发现 {invalid_count} 条异常数据（价格为0或NaN），已移除")
        df = df[(df['Price'] > 0) & df['Price'].notna()]

    df = df.sort_values('Date').reset_index(drop=True)
    df['Return'] = df['Price'].pct_change()
    print(f"  数据范围: {df['Date'].min().strftime('%Y-%m-%d')} ~ {df['Date'].max().strftime('%Y-%m-%d')}")
    print(f"  有效数据条数: {len(df)}")
    return df


def find_nearest_trading_day(df, target_date, direction='before'):
    """找到最近的交易日"""
    if direction == 'before':
        mask = df['Date'] <= target_date
        if mask.any():
            return df.loc[mask, 'Date'].max()
    else:
        mask = df['Date'] >= target_date
        if mask.any():
            return df.loc[mask, 'Date'].min()
    return None


def get_trading_days_around(df, center_date, n_before=10, n_after=10):
    """获取某日期前后的交易日"""
    center = pd.Timestamp(center_date)
    before_mask = df['Date'] < center
    after_mask = df['Date'] > center

    days_before = df.loc[before_mask].tail(n_before)
    days_after = df.loc[after_mask].head(n_after)

    return days_before, days_after


def analyze_single_holiday(df, holiday_name, year, start_date, end_date):
    """分析单个节假日的价格变化"""
    start = pd.Timestamp(start_date)
    end = pd.Timestamp(end_date)

    # 节前最后一个交易日
    pre_holiday = find_nearest_trading_day(df, start - timedelta(days=1), 'before')
    # 节后第一个交易日
    post_holiday = find_nearest_trading_day(df, end + timedelta(days=1), 'after')

    if pre_holiday is None or post_holiday is None:
        return None

    pre_price = df.loc[df['Date'] == pre_holiday, 'Price'].values
    post_price = df.loc[df['Date'] == post_holiday, 'Price'].values

    if len(pre_price) == 0 or len(post_price) == 0:
        return None

    pre_price = pre_price[0]
    post_price = post_price[0]

    # 假期期间涨跌幅
    holiday_return = (post_price - pre_price) / pre_price * 100

    # 节前5个交易日
    pre5_days = df.loc[df['Date'] < start].tail(5)
    pre5_return = None
    if len(pre5_days) >= 5:
        pre5_return = (pre5_days['Price'].iloc[-1] - pre5_days['Price'].iloc[0]) / pre5_days['Price'].iloc[0] * 100

    # 节前10个交易日
    pre10_days = df.loc[df['Date'] < start].tail(10)
    pre10_return = None
    if len(pre10_days) >= 10:
        pre10_return = (pre10_days['Price'].iloc[-1] - pre10_days['Price'].iloc[0]) / pre10_days['Price'].iloc[0] * 100

    # 节后5个交易日
    post5_days = df.loc[df['Date'] > end].head(5)
    post5_return = None
    if len(post5_days) >= 5:
        post5_return = (post5_days['Price'].iloc[-1] - post5_days['Price'].iloc[0]) / post5_days['Price'].iloc[0] * 100

    # 节后10个交易日
    post10_days = df.loc[df['Date'] > end].head(10)
    post10_return = None
    if len(post10_days) >= 10:
        post10_return = (post10_days['Price'].iloc[-1] - post10_days['Price'].iloc[0]) / post10_days['Price'].iloc[0] * 100

    return {
        'holiday': holiday_name,
        'year': year,
        'start': start_date,
        'end': end_date,
        'pre_price': pre_price,
        'post_price': post_price,
        'holiday_return': holiday_return,
        'pre5_return': pre5_return,
        'pre10_return': pre10_return,
        'post5_return': post5_return,
        'post10_return': post10_return,
    }


def run_analysis(df):
    """运行全部节假日分析"""
    results = []
    for holiday_name, years_data in HOLIDAYS.items():
        for year, (start, end) in years_data.items():
            result = analyze_single_holiday(df, holiday_name, year, start, end)
            if result is not None:
                results.append(result)
    return pd.DataFrame(results)


def compute_summary(detail_df):
    """计算汇总统计"""
    summary_rows = []
    for holiday_name in HOLIDAYS.keys():
        hdf = detail_df[detail_df['holiday'] == holiday_name]
        if len(hdf) == 0:
            continue

        def calc_stats(series, name):
            valid = series.dropna()
            if len(valid) == 0:
                return {}
            win_rate = (valid > 0).sum() / len(valid) * 100
            t_stat, p_value = stats.ttest_1samp(valid, 0) if len(valid) >= 3 else (np.nan, np.nan)
            return {
                f'{name}_mean': valid.mean(),
                f'{name}_median': valid.median(),
                f'{name}_std': valid.std(),
                f'{name}_min': valid.min(),
                f'{name}_max': valid.max(),
                f'{name}_win_rate': win_rate,
                f'{name}_count': len(valid),
                f'{name}_t_stat': t_stat,
                f'{name}_p_value': p_value,
            }

        row = {'holiday': holiday_name}
        row.update(calc_stats(hdf['pre10_return'], 'pre10'))
        row.update(calc_stats(hdf['pre5_return'], 'pre5'))
        row.update(calc_stats(hdf['holiday_return'], 'during'))
        row.update(calc_stats(hdf['post5_return'], 'post5'))
        row.update(calc_stats(hdf['post10_return'], 'post10'))
        summary_rows.append(row)

    return pd.DataFrame(summary_rows)


def plot_holiday_returns_heatmap(detail_df):
    """绘制各节日各年份涨跌热力图"""
    fig, axes = plt.subplots(1, 3, figsize=(22, 8))

    for idx, (col, title) in enumerate([
        ('pre5_return', '节前5日涨跌幅 (%)'),
        ('holiday_return', '假期期间涨跌幅 (%)'),
        ('post5_return', '节后5日涨跌幅 (%)'),
    ]):
        pivot = detail_df.pivot_table(index='holiday', columns='year', values=col)
        # 按照自定义顺序排列
        holiday_order = ['元旦', '春节', '清明节', '劳动节', '端午节', '中秋节', '国庆节']
        ordered = [h for h in holiday_order if h in pivot.index]
        pivot = pivot.reindex(ordered)

        ax = axes[idx]
        vmax = max(abs(pivot.min().min()), abs(pivot.max().max()), 3)
        im = ax.imshow(pivot.values, cmap='RdYlGn', aspect='auto', vmin=-vmax, vmax=vmax)

        ax.set_xticks(range(len(pivot.columns)))
        ax.set_xticklabels(pivot.columns, rotation=45, fontsize=9)
        ax.set_yticks(range(len(pivot.index)))
        ax.set_yticklabels(pivot.index, fontsize=11)
        ax.set_title(title, fontsize=13, fontweight='bold')

        # 添加数值标注
        for i in range(len(pivot.index)):
            for j in range(len(pivot.columns)):
                val = pivot.values[i, j]
                if not np.isnan(val):
                    color = 'white' if abs(val) > vmax * 0.6 else 'black'
                    ax.text(j, i, f'{val:.1f}', ha='center', va='center', fontsize=8, color=color)

        plt.colorbar(im, ax=ax, shrink=0.8)

    fig.suptitle('黄金价格与中国节假日 — 涨跌幅热力图 (2016-2026)', fontsize=15, fontweight='bold', y=1.02)
    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_DIR, 'heatmap_returns.png'), dpi=150, bbox_inches='tight')
    plt.close()
    print("  已生成: heatmap_returns.png")


def plot_win_rate_comparison(summary_df):
    """绘制各节日胜率对比图"""
    fig, ax = plt.subplots(figsize=(14, 7))

    holiday_order = ['元旦', '春节', '清明节', '劳动节', '端午节', '中秋节', '国庆节']
    sdf = summary_df.set_index('holiday').reindex(holiday_order).reset_index()

    x = np.arange(len(sdf))
    width = 0.15

    metrics = [
        ('pre10_win_rate', '节前10日', '#2196F3'),
        ('pre5_win_rate', '节前5日', '#03A9F4'),
        ('during_win_rate', '假期期间', '#FF9800'),
        ('post5_win_rate', '节后5日', '#4CAF50'),
        ('post10_win_rate', '节后10日', '#8BC34A'),
    ]

    for i, (col, label, color) in enumerate(metrics):
        values = sdf[col].fillna(0).values
        bars = ax.bar(x + i * width, values, width, label=label, color=color, alpha=0.85)
        for bar, val in zip(bars, values):
            if val > 0:
                ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 1,
                        f'{val:.0f}%', ha='center', va='bottom', fontsize=7)

    ax.set_xticks(x + width * 2)
    ax.set_xticklabels(sdf['holiday'], fontsize=12)
    ax.set_ylabel('上涨胜率 (%)', fontsize=12)
    ax.set_title('各节假日黄金上涨胜率对比', fontsize=14, fontweight='bold')
    ax.axhline(y=50, color='red', linestyle='--', alpha=0.5, label='50% 基准线')
    ax.legend(loc='upper right', fontsize=9)
    ax.set_ylim(0, 110)

    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_DIR, 'win_rate_comparison.png'), dpi=150, bbox_inches='tight')
    plt.close()
    print("  已生成: win_rate_comparison.png")


def plot_avg_return_comparison(summary_df):
    """绘制各节日平均涨跌幅对比"""
    fig, ax = plt.subplots(figsize=(14, 7))

    holiday_order = ['元旦', '春节', '清明节', '劳动节', '端午节', '中秋节', '国庆节']
    sdf = summary_df.set_index('holiday').reindex(holiday_order).reset_index()

    x = np.arange(len(sdf))
    width = 0.15

    metrics = [
        ('pre10_mean', '节前10日', '#2196F3'),
        ('pre5_mean', '节前5日', '#03A9F4'),
        ('during_mean', '假期期间', '#FF9800'),
        ('post5_mean', '节后5日', '#4CAF50'),
        ('post10_mean', '节后10日', '#8BC34A'),
    ]

    for i, (col, label, color) in enumerate(metrics):
        values = sdf[col].fillna(0).values
        bars = ax.bar(x + i * width, values, width, label=label, color=color, alpha=0.85)

    ax.set_xticks(x + width * 2)
    ax.set_xticklabels(sdf['holiday'], fontsize=12)
    ax.set_ylabel('平均涨跌幅 (%)', fontsize=12)
    ax.set_title('各节假日黄金平均涨跌幅对比', fontsize=14, fontweight='bold')
    ax.axhline(y=0, color='red', linestyle='--', alpha=0.5)
    ax.legend(loc='best', fontsize=9)

    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_DIR, 'avg_return_comparison.png'), dpi=150, bbox_inches='tight')
    plt.close()
    print("  已生成: avg_return_comparison.png")


def plot_individual_holiday_trend(df, detail_df):
    """为每个节日绘制平均价格走势（归一化）"""
    fig, axes = plt.subplots(3, 3, figsize=(18, 16))
    axes = axes.flatten()

    holiday_order = ['元旦', '春节', '清明节', '劳动节', '端午节', '中秋节', '国庆节']

    for idx, holiday_name in enumerate(holiday_order):
        ax = axes[idx]
        hdf = detail_df[detail_df['holiday'] == holiday_name]

        all_normalized = []
        for _, row in hdf.iterrows():
            start = pd.Timestamp(row['start'])
            end = pd.Timestamp(row['end'])

            # 节前10个交易日
            pre_days = df.loc[df['Date'] < start].tail(10)
            # 节后10个交易日
            post_days = df.loc[df['Date'] > end].head(10)

            if len(pre_days) < 5 or len(post_days) < 5:
                continue

            # 以节前第10个交易日的价格归一化
            base_price = pre_days['Price'].iloc[0]
            combined_prices = pd.concat([
                pre_days[['Date', 'Price']],
                post_days[['Date', 'Price']]
            ])
            normalized = (combined_prices['Price'].values / base_price - 1) * 100

            # 给一个统一的x轴位置
            x_pos = list(range(-len(pre_days), 0)) + list(range(1, len(post_days) + 1))

            # 补齐长度
            min_len = min(len(x_pos), len(normalized))
            all_normalized.append((x_pos[:min_len], normalized[:min_len], row['year']))

        # 绘制每年的线
        for x_pos, norm, year in all_normalized:
            ax.plot(x_pos, norm, alpha=0.3, linewidth=1, label=str(year))

        # 绘制平均线
        if all_normalized:
            # 找到共同的x范围
            common_x = sorted(set.intersection(*[set(x) for x, _, _ in all_normalized]))
            if common_x:
                avg_values = []
                for cx in common_x:
                    vals = []
                    for x_pos, norm, _ in all_normalized:
                        if cx in x_pos:
                            vals.append(norm[x_pos.index(cx)])
                    avg_values.append(np.mean(vals))
                ax.plot(common_x, avg_values, color='red', linewidth=2.5, label='平均', zorder=10)

        ax.axvline(x=0, color='orange', linestyle='--', alpha=0.7, linewidth=1.5)
        ax.axhline(y=0, color='gray', linestyle='-', alpha=0.3)
        ax.set_title(f'{holiday_name}', fontsize=13, fontweight='bold')
        ax.set_xlabel('交易日 (0=假期)', fontsize=9)
        ax.set_ylabel('涨跌幅 (%)', fontsize=9)
        ax.legend(fontsize=6, ncol=3, loc='best')

    # 隐藏多余的子图
    for idx in range(len(holiday_order), len(axes)):
        axes[idx].set_visible(False)

    fig.suptitle('各节假日前后黄金价格走势（归一化）', fontsize=15, fontweight='bold')
    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_DIR, 'individual_trends.png'), dpi=150, bbox_inches='tight')
    plt.close()
    print("  已生成: individual_trends.png")


def plot_significance_summary(summary_df):
    """绘制统计显著性汇总图"""
    fig, ax = plt.subplots(figsize=(12, 6))

    holiday_order = ['元旦', '春节', '清明节', '劳动节', '端午节', '中秋节', '国庆节']
    sdf = summary_df.set_index('holiday').reindex(holiday_order).reset_index()

    metrics = [
        ('during_mean', 'during_p_value', '假期期间'),
        ('pre5_mean', 'pre5_p_value', '节前5日'),
        ('post5_mean', 'post5_p_value', '节后5日'),
    ]

    y_pos = np.arange(len(sdf))
    height = 0.25

    for i, (mean_col, p_col, label) in enumerate(metrics):
        means = sdf[mean_col].fillna(0).values
        p_vals = sdf[p_col].fillna(1).values

        colors = []
        for m, p in zip(means, p_vals):
            if p < 0.05:
                colors.append('#4CAF50' if m > 0 else '#F44336')
            elif p < 0.10:
                colors.append('#81C784' if m > 0 else '#E57373')
            else:
                colors.append('#BDBDBD')

        bars = ax.barh(y_pos + i * height, means, height, color=colors, alpha=0.85, label=label,
                       edgecolor='white', linewidth=0.5)

        for bar, m, p in zip(bars, means, p_vals):
            sig = '***' if p < 0.01 else '**' if p < 0.05 else '*' if p < 0.10 else ''
            if abs(m) > 0.05:
                ax.text(bar.get_width() + 0.05 if m >= 0 else bar.get_width() - 0.05,
                        bar.get_y() + bar.get_height() / 2,
                        f'{m:.2f}%{sig}', ha='left' if m >= 0 else 'right',
                        va='center', fontsize=8)

    ax.set_yticks(y_pos + height)
    ax.set_yticklabels(sdf['holiday'], fontsize=11)
    ax.set_xlabel('平均涨跌幅 (%)', fontsize=11)
    ax.set_title('节假日效应统计显著性\n(绿=显著上涨, 红=显著下跌, 灰=不显著; *p<0.10 **p<0.05 ***p<0.01)',
                 fontsize=12, fontweight='bold')
    ax.axvline(x=0, color='black', linewidth=0.5)
    ax.legend(loc='best', fontsize=9)

    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_DIR, 'significance_summary.png'), dpi=150, bbox_inches='tight')
    plt.close()
    print("  已生成: significance_summary.png")


def generate_report(detail_df, summary_df):
    """生成文字分析报告"""
    lines = []
    lines.append("# 黄金价格与中国节假日关系分析报告\n")
    lines.append(f"**分析日期**: {datetime.now().strftime('%Y-%m-%d')}")
    lines.append(f"**数据范围**: 2016年3月 ~ 2026年3月（约10年）")
    lines.append(f"**分析样本**: {len(detail_df)} 个节假日事件\n")

    lines.append("---\n")
    lines.append("## 一、整体概览\n")

    holiday_order = ['元旦', '春节', '清明节', '劳动节', '端午节', '中秋节', '国庆节']

    # 表头
    lines.append("| 节假日 | 样本数 | 假期涨跌幅(均) | 假期胜率 | 节前5日(均) | 节前胜率 | 节后5日(均) | 节后胜率 | 假期p值 |")
    lines.append("|--------|--------|---------------|---------|------------|---------|------------|---------|--------|")

    for holiday in holiday_order:
        row = summary_df[summary_df['holiday'] == holiday]
        if len(row) == 0:
            continue
        r = row.iloc[0]
        sig = ''
        p = r.get('during_p_value', 1)
        if not np.isnan(p):
            sig = ' ***' if p < 0.01 else ' **' if p < 0.05 else ' *' if p < 0.10 else ''

        lines.append(
            f"| {holiday} "
            f"| {int(r.get('during_count', 0))} "
            f"| {r.get('during_mean', 0):.2f}%{sig} "
            f"| {r.get('during_win_rate', 0):.0f}% "
            f"| {r.get('pre5_mean', 0):.2f}% "
            f"| {r.get('pre5_win_rate', 0):.0f}% "
            f"| {r.get('post5_mean', 0):.2f}% "
            f"| {r.get('post5_win_rate', 0):.0f}% "
            f"| {p:.3f} |"
        )

    lines.append("\n> 显著性标记: \\*p<0.10, \\*\\*p<0.05, \\*\\*\\*p<0.01\n")

    lines.append("---\n")
    lines.append("## 二、各节假日详细分析\n")

    for holiday in holiday_order:
        hdf = detail_df[detail_df['holiday'] == holiday].sort_values('year')
        srow = summary_df[summary_df['holiday'] == holiday]
        if len(hdf) == 0:
            continue

        lines.append(f"### {holiday}\n")

        sr = srow.iloc[0] if len(srow) > 0 else {}

        # 逐年明细
        lines.append("| 年份 | 节前10日 | 节前5日 | 假期期间 | 节后5日 | 节后10日 |")
        lines.append("|------|---------|--------|---------|--------|---------|")
        for _, row in hdf.iterrows():
            def fmt(v):
                return f"{v:+.2f}%" if pd.notna(v) else "N/A"
            lines.append(
                f"| {row['year']} "
                f"| {fmt(row['pre10_return'])} "
                f"| {fmt(row['pre5_return'])} "
                f"| {fmt(row['holiday_return'])} "
                f"| {fmt(row['post5_return'])} "
                f"| {fmt(row['post10_return'])} |"
            )

        lines.append("")

        # 简要结论
        during_mean = sr.get('during_mean', 0) if isinstance(sr, dict) else sr['during_mean']
        during_wr = sr.get('during_win_rate', 0) if isinstance(sr, dict) else sr['during_win_rate']
        during_p = sr.get('during_p_value', 1) if isinstance(sr, dict) else sr['during_p_value']

        if not np.isnan(during_p) and during_p < 0.10:
            direction = "上涨" if during_mean > 0 else "下跌"
            lines.append(f"**结论**: {holiday}期间黄金有统计显著的{direction}倾向，"
                         f"平均涨跌幅 {during_mean:.2f}%，胜率 {during_wr:.0f}%，p值={during_p:.3f}\n")
        else:
            lines.append(f"**结论**: {holiday}期间黄金无统计显著的方向性，"
                         f"平均涨跌幅 {during_mean:.2f}%，胜率 {during_wr:.0f}%\n")

    lines.append("---\n")
    lines.append("## 三、关键发现\n")

    # 找出最显著的节日效应
    significant = []
    for _, row in summary_df.iterrows():
        for period, prefix in [('假期期间', 'during'), ('节前5日', 'pre5'), ('节后5日', 'post5')]:
            p = row.get(f'{prefix}_p_value', 1)
            mean = row.get(f'{prefix}_mean', 0)
            wr = row.get(f'{prefix}_win_rate', 0)
            if not np.isnan(p) and p < 0.10:
                significant.append((row['holiday'], period, mean, wr, p))

    if significant:
        significant.sort(key=lambda x: x[4])
        lines.append("### 统计显著的节日效应（p<0.10）:\n")
        for holiday, period, mean, wr, p in significant:
            direction = "上涨" if mean > 0 else "下跌"
            sig_level = "***" if p < 0.01 else "**" if p < 0.05 else "*"
            lines.append(f"- **{holiday} - {period}**: 平均{direction} {abs(mean):.2f}%，胜率 {wr:.0f}%，p={p:.3f} {sig_level}")
        lines.append("")
    else:
        lines.append("未发现统计显著的节日效应（所有p值 > 0.10）。\n")
        lines.append("这可能说明黄金作为国际市场交易品种，不受单一国家节假日的显著影响。\n")

    lines.append("### 总结性观察:\n")

    # 最强正向效应
    best_holiday = summary_df.loc[summary_df['during_mean'].idxmax()]
    worst_holiday = summary_df.loc[summary_df['during_mean'].idxmin()]

    lines.append(f"- **假期期间最强正向效应**: {best_holiday['holiday']}，平均涨跌幅 +{best_holiday['during_mean']:.2f}%")
    lines.append(f"- **假期期间最强负向效应**: {worst_holiday['holiday']}，平均涨跌幅 {worst_holiday['during_mean']:.2f}%")

    # 最高胜率
    best_wr = summary_df.loc[summary_df['during_win_rate'].idxmax()]
    lines.append(f"- **假期期间最高胜率**: {best_wr['holiday']}，{best_wr['during_win_rate']:.0f}%")

    lines.append("\n---\n")
    lines.append("## 四、方法说明\n")
    lines.append("- **数据**: 黄金每日价格（可能为 LBMA PM Fix 或类似基准）")
    lines.append("- **节前/节后涨跌幅**: 以窗口首日价格为基准，计算末日相对首日的涨跌百分比")
    lines.append("- **假期期间涨跌幅**: 节前最后一个交易日收盘价 → 节后第一个交易日收盘价")
    lines.append("- **胜率**: 上涨次数 / 总样本数 × 100%")
    lines.append("- **统计检验**: 单样本 t-test，检验平均收益是否显著异于0")
    lines.append("- **显著性水平**: *p<0.10, **p<0.05, ***p<0.01")
    lines.append("\n> 注意：过去的规律不代表未来表现，任何投资决策请结合多维因素综合判断。")

    report_text = '\n'.join(lines)
    report_path = os.path.join(OUTPUT_DIR, 'analysis_report.md')
    with open(report_path, 'w', encoding='utf-8') as f:
        f.write(report_text)
    print(f"  已生成: analysis_report.md")
    return report_text


def main():
    print("=" * 60)
    print("  黄金价格与中国节假日关系分析")
    print("=" * 60)

    # 1. 加载数据
    print("\n[1/6] 加载数据...")
    # 优先在当前目录找，找不到就去 Downloads
    csv_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'chart_20260303T071212.csv')
    if not os.path.exists(csv_path):
        csv_path = os.path.expanduser('~/Downloads/chart_20260303T071212.csv')
    df = load_data(csv_path)

    # 2. 分析每个节假日
    print("\n[2/6] 分析各节假日...")
    detail_df = run_analysis(df)
    print(f"  共分析 {len(detail_df)} 个节假日事件")

    # 3. 汇总统计
    print("\n[3/6] 计算汇总统计...")
    summary_df = compute_summary(detail_df)

    # 4. 保存数据
    print("\n[4/6] 保存数据...")
    detail_df.to_csv(os.path.join(OUTPUT_DIR, 'holiday_detail.csv'), index=False, encoding='utf-8-sig')
    print("  已生成: holiday_detail.csv")
    summary_df.to_csv(os.path.join(OUTPUT_DIR, 'holiday_summary.csv'), index=False, encoding='utf-8-sig')
    print("  已生成: holiday_summary.csv")

    # 5. 生成图表
    print("\n[5/6] 生成图表...")
    plot_holiday_returns_heatmap(detail_df)
    plot_win_rate_comparison(summary_df)
    plot_avg_return_comparison(summary_df)
    plot_individual_holiday_trend(df, detail_df)
    plot_significance_summary(summary_df)

    # 6. 生成报告
    print("\n[6/6] 生成分析报告...")
    report = generate_report(detail_df, summary_df)

    print("\n" + "=" * 60)
    print("  分析完成！所有结果已保存到 output/ 目录")
    print("=" * 60)

    # 在终端打印报告摘要
    print("\n" + report)


if __name__ == '__main__':
    main()
