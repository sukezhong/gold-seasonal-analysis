#!/usr/bin/env python3
"""
黄金价格与康波周期（康德拉季耶夫长波）分析
将 1968-2026 年黄金价格映射到康波周期框架中
"""

import pandas as pd
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
from matplotlib import rcParams
from datetime import datetime
import os
import warnings
warnings.filterwarnings('ignore')

# ─── 中文字体 ──────────────────────────────────────────────────
rcParams['font.sans-serif'] = ['PingFang SC', 'Heiti SC', 'STHeiti', 'SimHei', 'Arial Unicode MS']
rcParams['axes.unicode_minus'] = False

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
OUTPUT_DIR = os.path.join(BASE_DIR, 'output')
os.makedirs(OUTPUT_DIR, exist_ok=True)

# ─── 康波周期定义 ─────────────────────────────────────────────
# 基于周金涛框架 + 国际学术共识
# 每个阶段: (name, start_year, end_year, season, color)
KONDRATIEV_PHASES = [
    # 第3轮 (电力/化工)
    ('3rd-春', 1890, 1900, '回升', '#C8E6C9'),
    ('3rd-夏', 1900, 1920, '繁荣', '#FFECB3'),
    ('3rd-秋', 1920, 1929, '衰退', '#FFE0B2'),
    ('3rd-冬', 1929, 1940, '萧条', '#FFCDD2'),

    # 第4轮 (汽车/石化/计算机)
    ('4th-春', 1940, 1955, '回升', '#C8E6C9'),
    ('4th-夏', 1955, 1966, '繁荣', '#FFECB3'),
    ('4th-秋', 1966, 1982, '衰退', '#FFE0B2'),
    ('4th-冬', 1982, 1991, '萧条', '#FFCDD2'),

    # 第5轮 (信息技术) — 周金涛划分
    ('5th-春', 1991, 2004, '回升', '#C8E6C9'),
    ('5th-夏', 2004, 2015, '繁荣', '#FFECB3'),
    ('5th-秋', 2015, 2025, '衰退', '#FFE0B2'),
    ('5th-冬?', 2025, 2035, '萧条', '#FFCDD2'),
]

# 关键历史事件
KEY_EVENTS = [
    (1971.6, '尼克松冲击\n金本位终结', 38),
    (1973.8, '第一次\n石油危机', 100),
    (1979.3, '第二次\n石油危机', 300),
    (1980.1, '金价见顶\n$850', 850),
    (1985.3, '广场协议', 320),
    (1997.7, '亚洲\n金融危机', 330),
    (2001.3, '互联网\n泡沫破裂', 260),
    (2008.9, '全球\n金融危机', 880),
    (2011.8, '金价见顶\n$1,920', 1920),
    (2016.1, '周金涛建议\n买入黄金', 1080),
    (2020.3, 'COVID-19\n全球疫情', 1580),
    (2022.3, '俄乌\n战争', 1950),
    (2025.4, '关税战\n全球震荡', 3100),
]

SEASON_LABELS = {
    '回升': '春 (回升)',
    '繁荣': '夏 (繁荣)',
    '衰退': '秋 (衰退)',
    '萧条': '冬 (萧条)',
}

SEASON_COLORS_DARK = {
    '回升': '#4CAF50',
    '繁荣': '#FFC107',
    '衰退': '#FF9800',
    '萧条': '#F44336',
}


def load_and_merge_data():
    """加载长期月度数据并与用户日数据合并"""
    # 长期月度数据
    monthly_path = os.path.join(BASE_DIR, 'gold_monthly_long.csv')
    df_monthly = pd.read_csv(monthly_path)
    df_monthly['Date'] = pd.to_datetime(df_monthly['Date'], format='%Y-%m')
    df_monthly = df_monthly[df_monthly['Price'] > 0]

    # 用户每日数据 — 补充 2025-07 之后的数据
    daily_path = os.path.join(BASE_DIR, 'chart_20260303T071212.csv')
    if not os.path.exists(daily_path):
        daily_path = os.path.expanduser('~/Downloads/chart_20260303T071212.csv')

    df_daily = pd.read_csv(daily_path, encoding='utf-8-sig')
    df_daily.columns = ['Date', 'Price']
    df_daily['Date'] = pd.to_datetime(df_daily['Date'], format='%m/%d/%Y')
    df_daily['Price'] = pd.to_numeric(df_daily['Price'], errors='coerce')
    df_daily = df_daily[(df_daily['Price'] > 0) & df_daily['Price'].notna()]

    # 将日数据转为月度（每月最后一个交易日）
    df_daily_monthly = df_daily.set_index('Date').resample('ME')['Price'].last().reset_index()
    df_daily_monthly = df_daily_monthly[df_daily_monthly['Price'].notna()]

    # 合并：月度数据到 2025-07，之后用日数据补充
    last_monthly = df_monthly['Date'].max()
    df_supplement = df_daily_monthly[df_daily_monthly['Date'] > last_monthly]

    df = pd.concat([df_monthly, df_supplement], ignore_index=True)
    df = df.sort_values('Date').reset_index(drop=True)

    print(f"  长期月度数据: {df_monthly['Date'].min().strftime('%Y-%m')} ~ {df_monthly['Date'].max().strftime('%Y-%m')} ({len(df_monthly)} 条)")
    print(f"  用户数据补充: {len(df_supplement)} 条月度数据")
    print(f"  合并后范围: {df['Date'].min().strftime('%Y-%m')} ~ {df['Date'].max().strftime('%Y-%m')} ({len(df)} 条)")

    return df


def get_phase_for_year(year):
    """获取某年所在的康波阶段"""
    for name, start, end, season, color in KONDRATIEV_PHASES:
        if start <= year < end:
            return name, season, color
    return None, None, None


def compute_phase_stats(df):
    """计算每个康波阶段的黄金表现统计"""
    # 只分析1968年以后（金价自由浮动之后）
    df_free = df[df['Date'] >= '1968-01-01'].copy()
    df_free['Year'] = df_free['Date'].dt.year + df_free['Date'].dt.month / 12

    results = []
    for name, start, end, season, color in KONDRATIEV_PHASES:
        if end <= 1968:
            continue

        actual_start = max(start, 1968)
        mask = (df_free['Date'] >= f'{actual_start}-01-01') & (df_free['Date'] < f'{end}-01-01')
        phase_data = df_free[mask]

        if len(phase_data) < 2:
            continue

        start_price = phase_data['Price'].iloc[0]
        end_price = phase_data['Price'].iloc[-1]
        years = (phase_data['Date'].iloc[-1] - phase_data['Date'].iloc[0]).days / 365.25

        if years <= 0 or start_price <= 0:
            continue

        total_return = (end_price / start_price - 1) * 100
        annualized_return = ((end_price / start_price) ** (1 / years) - 1) * 100

        # 计算最大回撤
        cummax = phase_data['Price'].cummax()
        drawdowns = (phase_data['Price'] - cummax) / cummax * 100
        max_drawdown = drawdowns.min()

        # 月度收益率波动率
        monthly_returns = phase_data['Price'].pct_change().dropna()
        monthly_vol = monthly_returns.std()
        annual_vol = monthly_vol * np.sqrt(12) * 100

        results.append({
            'phase': name,
            'season': season,
            'start': actual_start,
            'end': end,
            'years': years,
            'start_price': start_price,
            'end_price': end_price,
            'total_return': total_return,
            'annualized_return': annualized_return,
            'max_drawdown': max_drawdown,
            'annual_volatility': annual_vol,
            'color': color,
        })

    return pd.DataFrame(results)


def plot_kondratiev_timeline(df):
    """绘制康波周期全景时间线图"""
    df_plot = df[df['Date'] >= '1968-01-01'].copy()
    df_plot['YearFloat'] = df_plot['Date'].dt.year + df_plot['Date'].dt.month / 12

    fig, ax = plt.subplots(figsize=(24, 10))

    # 绘制康波阶段背景色块
    for name, start, end, season, color in KONDRATIEV_PHASES:
        if end <= 1968:
            continue
        actual_start = max(start, 1968)
        rect = Rectangle((actual_start, 0), end - actual_start, 100000,
                          facecolor=color, alpha=0.35, zorder=0)
        ax.add_patch(rect)

        # 阶段标签
        mid = (actual_start + end) / 2
        label = f'{name}\n{SEASON_LABELS.get(season, season)}\n({actual_start}-{end})'
        ax.text(mid, df_plot['Price'].max() * 1.35, label,
                ha='center', va='top', fontsize=8, fontweight='bold',
                color=SEASON_COLORS_DARK.get(season, 'black'))

    # 绘制金价曲线
    ax.semilogy(df_plot['YearFloat'], df_plot['Price'], color='#DAA520',
                linewidth=2, zorder=5, label='黄金价格 (USD/oz)')

    # 填充金价下方区域
    ax.fill_between(df_plot['YearFloat'], df_plot['Price'], alpha=0.15, color='#DAA520', zorder=4)

    # 标注关键事件
    for year, label, price in KEY_EVENTS:
        if year < 1968:
            continue
        # 找到最接近的价格
        closest_idx = (df_plot['YearFloat'] - year).abs().idxmin()
        actual_price = df_plot.loc[closest_idx, 'Price']

        ax.annotate(label,
                    xy=(year, actual_price),
                    xytext=(year, actual_price * 2.2),
                    fontsize=7,
                    ha='center',
                    arrowprops=dict(arrowstyle='->', color='#555', lw=0.8),
                    bbox=dict(boxstyle='round,pad=0.3', facecolor='white', alpha=0.8, edgecolor='#999'),
                    zorder=10)

    ax.set_xlim(1968, 2036)
    ax.set_ylim(30, df_plot['Price'].max() * 3)
    ax.set_xlabel('年份', fontsize=12)
    ax.set_ylabel('黄金价格 USD/oz (对数坐标)', fontsize=12)
    ax.set_title('黄金价格与康波周期 (1968-2026)\n基于周金涛康波框架', fontsize=16, fontweight='bold')

    # 添加图例
    from matplotlib.patches import Patch
    legend_elements = [
        Patch(facecolor='#C8E6C9', alpha=0.5, label='春 (回升期)'),
        Patch(facecolor='#FFECB3', alpha=0.5, label='夏 (繁荣期)'),
        Patch(facecolor='#FFE0B2', alpha=0.5, label='秋 (衰退期)'),
        Patch(facecolor='#FFCDD2', alpha=0.5, label='冬 (萧条期)'),
        plt.Line2D([0], [0], color='#DAA520', lw=2, label='黄金价格'),
    ]
    ax.legend(handles=legend_elements, loc='upper left', fontsize=10)

    ax.grid(True, alpha=0.3, which='both')
    ax.set_xticks(range(1970, 2040, 5))

    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_DIR, 'kondratiev_timeline.png'), dpi=150, bbox_inches='tight')
    plt.close()
    print("  已生成: kondratiev_timeline.png")


def plot_phase_stats(stats_df):
    """绘制各阶段统计对比图"""
    fig, axes = plt.subplots(1, 3, figsize=(20, 8))

    phases = stats_df['phase'].values
    x = np.arange(len(phases))
    colors = [SEASON_COLORS_DARK.get(s, '#999') for s in stats_df['season']]

    # 年化收益率
    ax = axes[0]
    bars = ax.bar(x, stats_df['annualized_return'], color=colors, alpha=0.8, edgecolor='white', linewidth=1)
    ax.axhline(y=0, color='black', linewidth=0.5)
    for bar, val in zip(bars, stats_df['annualized_return']):
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + (0.5 if val >= 0 else -1.5),
                f'{val:.1f}%', ha='center', va='bottom' if val >= 0 else 'top', fontsize=9, fontweight='bold')
    ax.set_xticks(x)
    ax.set_xticklabels(phases, rotation=45, ha='right', fontsize=9)
    ax.set_ylabel('年化收益率 (%)', fontsize=11)
    ax.set_title('各康波阶段黄金年化收益率', fontsize=13, fontweight='bold')
    ax.grid(axis='y', alpha=0.3)

    # 最大回撤
    ax = axes[1]
    bars = ax.bar(x, stats_df['max_drawdown'], color=colors, alpha=0.8, edgecolor='white', linewidth=1)
    for bar, val in zip(bars, stats_df['max_drawdown']):
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() - 1,
                f'{val:.1f}%', ha='center', va='top', fontsize=9, fontweight='bold')
    ax.set_xticks(x)
    ax.set_xticklabels(phases, rotation=45, ha='right', fontsize=9)
    ax.set_ylabel('最大回撤 (%)', fontsize=11)
    ax.set_title('各康波阶段黄金最大回撤', fontsize=13, fontweight='bold')
    ax.grid(axis='y', alpha=0.3)

    # 年化波动率
    ax = axes[2]
    bars = ax.bar(x, stats_df['annual_volatility'], color=colors, alpha=0.8, edgecolor='white', linewidth=1)
    for bar, val in zip(bars, stats_df['annual_volatility']):
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.3,
                f'{val:.1f}%', ha='center', va='bottom', fontsize=9, fontweight='bold')
    ax.set_xticks(x)
    ax.set_xticklabels(phases, rotation=45, ha='right', fontsize=9)
    ax.set_ylabel('年化波动率 (%)', fontsize=11)
    ax.set_title('各康波阶段黄金年化波动率', fontsize=13, fontweight='bold')
    ax.grid(axis='y', alpha=0.3)

    # 添加季节色块图例
    from matplotlib.patches import Patch
    legend_elements = [
        Patch(facecolor='#4CAF50', alpha=0.8, label='春 (回升)'),
        Patch(facecolor='#FFC107', alpha=0.8, label='夏 (繁荣)'),
        Patch(facecolor='#FF9800', alpha=0.8, label='秋 (衰退)'),
        Patch(facecolor='#F44336', alpha=0.8, label='冬 (萧条)'),
    ]
    fig.legend(handles=legend_elements, loc='lower center', ncol=4, fontsize=11,
              bbox_to_anchor=(0.5, -0.02))

    fig.suptitle('康波周期各阶段黄金表现统计 (1968-2026)', fontsize=15, fontweight='bold')
    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_DIR, 'kondratiev_phase_stats.png'), dpi=150, bbox_inches='tight')
    plt.close()
    print("  已生成: kondratiev_phase_stats.png")


def plot_winter_comparison(df):
    """对比两个康波萧条期的黄金表现"""
    fig, axes = plt.subplots(1, 2, figsize=(18, 8))

    winters = [
        ('第4轮萧条期\n1982-1991', 1982, 1991, '#E57373'),
        ('第5轮衰退期\n2015-2025', 2015, 2025, '#FF9800'),
    ]

    for idx, (title, start, end, color) in enumerate(winters):
        ax = axes[idx]
        mask = (df['Date'] >= f'{start}-01-01') & (df['Date'] < f'{end + 1}-01-01')
        phase_data = df[mask].copy()

        if len(phase_data) == 0:
            continue

        # 归一化到起点 = 100
        base_price = phase_data['Price'].iloc[0]
        phase_data = phase_data.copy()
        phase_data['Normalized'] = phase_data['Price'] / base_price * 100
        phase_data['MonthsFromStart'] = ((phase_data['Date'] - phase_data['Date'].iloc[0]).dt.days / 30.44).astype(int)

        ax.plot(phase_data['MonthsFromStart'], phase_data['Normalized'],
                color=color, linewidth=2.5, label=f'黄金价格 (起点=100)')
        ax.fill_between(phase_data['MonthsFromStart'], 100, phase_data['Normalized'],
                        where=phase_data['Normalized'] >= 100, alpha=0.2, color='green')
        ax.fill_between(phase_data['MonthsFromStart'], 100, phase_data['Normalized'],
                        where=phase_data['Normalized'] < 100, alpha=0.2, color='red')

        ax.axhline(y=100, color='gray', linestyle='--', alpha=0.5)

        # 标注起止价格
        start_p = phase_data['Price'].iloc[0]
        end_p = phase_data['Price'].iloc[-1]
        total_ret = (end_p / start_p - 1) * 100
        years = (phase_data['Date'].iloc[-1] - phase_data['Date'].iloc[0]).days / 365.25
        ann_ret = ((end_p / start_p) ** (1 / max(years, 0.1)) - 1) * 100

        info_text = (f'起点: ${start_p:,.0f}\n'
                     f'终点: ${end_p:,.0f}\n'
                     f'总收益: {total_ret:+.1f}%\n'
                     f'年化: {ann_ret:+.1f}%')
        ax.text(0.98, 0.97, info_text, transform=ax.transAxes,
                fontsize=11, va='top', ha='right',
                bbox=dict(boxstyle='round', facecolor='white', alpha=0.9, edgecolor='#ccc'))

        ax.set_xlabel('月数 (从阶段起点)', fontsize=11)
        ax.set_ylabel('归一化价格 (起点=100)', fontsize=11)
        ax.set_title(title, fontsize=14, fontweight='bold', color=color)
        ax.legend(loc='upper left', fontsize=10)
        ax.grid(True, alpha=0.3)

    fig.suptitle('康波"冬天"与"秋天"黄金表现对比：截然相反的走势', fontsize=15, fontweight='bold')
    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_DIR, 'kondratiev_winter_compare.png'), dpi=150, bbox_inches='tight')
    plt.close()
    print("  已生成: kondratiev_winter_compare.png")


def plot_season_aggregate(stats_df):
    """按季节（春夏秋冬）汇总黄金表现"""
    fig, ax = plt.subplots(figsize=(12, 7))

    season_order = ['回升', '繁荣', '衰退', '萧条']
    season_labels = ['春 (回升)', '夏 (繁荣)', '秋 (衰退)', '冬 (萧条)']
    season_colors = ['#4CAF50', '#FFC107', '#FF9800', '#F44336']

    agg_data = []
    for season in season_order:
        sdf = stats_df[stats_df['season'] == season]
        if len(sdf) > 0:
            agg_data.append({
                'season': season,
                'avg_annual_return': sdf['annualized_return'].mean(),
                'returns': sdf['annualized_return'].values,
                'phases': sdf['phase'].values,
            })

    x = np.arange(len(agg_data))

    # 绘制每个阶段的散点 + 平均柱状图
    for i, data in enumerate(agg_data):
        # 平均柱状
        ax.bar(i, data['avg_annual_return'], color=season_colors[i], alpha=0.4, width=0.6,
               edgecolor=season_colors[i], linewidth=2)
        # 各轮次散点
        for j, (ret, phase) in enumerate(zip(data['returns'], data['phases'])):
            ax.scatter(i + (j - len(data['returns']) / 2) * 0.12, ret,
                       color=season_colors[i], s=80, zorder=5, edgecolor='white', linewidth=1)
            ax.annotate(phase, (i + (j - len(data['returns']) / 2) * 0.12, ret),
                        fontsize=7, ha='center', va='bottom',
                        xytext=(0, 5), textcoords='offset points')

        # 平均值标签
        ax.text(i, data['avg_annual_return'] + (0.8 if data['avg_annual_return'] >= 0 else -1.5),
                f"均值: {data['avg_annual_return']:.1f}%",
                ha='center', fontsize=11, fontweight='bold', color=season_colors[i])

    ax.axhline(y=0, color='black', linewidth=0.8)
    ax.set_xticks(x)
    ax.set_xticklabels(season_labels, fontsize=13)
    ax.set_ylabel('年化收益率 (%)', fontsize=12)
    ax.set_title('康波周期各季节黄金平均年化收益率\n(1968-2026, 含各轮次明细)', fontsize=14, fontweight='bold')
    ax.grid(axis='y', alpha=0.3)

    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_DIR, 'kondratiev_season_aggregate.png'), dpi=150, bbox_inches='tight')
    plt.close()
    print("  已生成: kondratiev_season_aggregate.png")


def generate_report(df, stats_df):
    """生成康波周期分析报告"""
    lines = []
    lines.append("# 黄金价格与康波周期分析报告\n")
    lines.append(f"**分析日期**: {datetime.now().strftime('%Y-%m-%d')}")
    lines.append(f"**数据范围**: 1968年 ~ 2026年3月（约58年月度数据）")
    lines.append(f"**理论框架**: 康德拉季耶夫长波周期（周金涛划分）\n")

    lines.append("---\n")
    lines.append("## 一、康波周期与黄金表现总览\n")

    lines.append("| 阶段 | 季节 | 时段 | 年数 | 起始价 | 终止价 | 总收益 | 年化收益 | 最大回撤 | 波动率 |")
    lines.append("|------|------|------|------|--------|--------|--------|---------|---------|--------|")

    for _, row in stats_df.iterrows():
        lines.append(
            f"| {row['phase']} "
            f"| {SEASON_LABELS.get(row['season'], row['season'])} "
            f"| {row['start']}-{row['end']} "
            f"| {row['years']:.1f} "
            f"| ${row['start_price']:,.0f} "
            f"| ${row['end_price']:,.0f} "
            f"| {row['total_return']:+.1f}% "
            f"| {row['annualized_return']:+.1f}% "
            f"| {row['max_drawdown']:.1f}% "
            f"| {row['annual_volatility']:.1f}% |"
        )

    lines.append("\n---\n")
    lines.append("## 二、各季节黄金表现规律\n")

    for season in ['回升', '繁荣', '衰退', '萧条']:
        sdf = stats_df[stats_df['season'] == season]
        if len(sdf) == 0:
            continue
        avg_ret = sdf['annualized_return'].mean()
        label = SEASON_LABELS.get(season, season)

        lines.append(f"### {label}\n")
        for _, row in sdf.iterrows():
            lines.append(f"- **{row['phase']}** ({row['start']}-{row['end']}): "
                         f"年化 {row['annualized_return']:+.1f}%, "
                         f"总收益 {row['total_return']:+.1f}%")
        lines.append(f"\n**平均年化收益率: {avg_ret:+.1f}%**\n")

    lines.append("---\n")
    lines.append("## 三、核心发现\n")

    # 按季节汇总
    season_avgs = {}
    for season in ['回升', '繁荣', '衰退', '萧条']:
        sdf = stats_df[stats_df['season'] == season]
        if len(sdf) > 0:
            season_avgs[season] = sdf['annualized_return'].mean()

    best_season = max(season_avgs, key=season_avgs.get)
    worst_season = min(season_avgs, key=season_avgs.get)

    lines.append(f"### 1. 黄金在康波「{SEASON_LABELS[best_season]}」表现最强\n")
    lines.append(f"平均年化收益率 **{season_avgs[best_season]:+.1f}%**。"
                 "这一阶段通常伴随通胀上升、地缘政治紧张或经济不确定性增加，"
                 "驱动避险资金涌入黄金。\n")

    lines.append(f"### 2. 黄金在康波「{SEASON_LABELS[worst_season]}」表现最弱\n")
    lines.append(f"平均年化收益率 **{season_avgs[worst_season]:+.1f}%**。"
                 "这一阶段通常伴随利率下降、新技术驱动的繁荣预期或股市走强，"
                 "资金从黄金流出到风险资产。\n")

    lines.append("### 3. 两个「冬天/秋天」的截然不同\n")

    winter_4 = stats_df[stats_df['phase'] == '4th-冬']
    autumn_5 = stats_df[stats_df['phase'] == '5th-秋']

    if len(winter_4) > 0 and len(autumn_5) > 0:
        w4 = winter_4.iloc[0]
        a5 = autumn_5.iloc[0]
        lines.append(f"- **第4轮萧条期 (1982-1991)**: 年化 {w4['annualized_return']:+.1f}%，金价从高点大幅下跌")
        lines.append(f"- **第5轮衰退期 (2015-2025)**: 年化 {a5['annualized_return']:+.1f}%，金价持续创新高\n")
        lines.append("差异原因:")
        lines.append("- 1982-1991: 沃尔克加息成功压制通胀，实际利率飙升，美元走强，黄金失去吸引力")
        lines.append("- 2015-2025: 全球货币宽松（QE/零利率）、去美元化趋势、央行大规模购金、")
        lines.append("  地缘冲突频发（俄乌/中东/关税战），黄金作为避险资产需求持续攀升\n")

    lines.append("### 4. 周金涛预判验证\n")

    # 2016年初的金价
    gold_2016 = df[(df['Date'] >= '2016-01-01') & (df['Date'] < '2016-02-01')]
    gold_latest = df.iloc[-1]
    if len(gold_2016) > 0:
        p2016 = gold_2016['Price'].iloc[0]
        p_now = gold_latest['Price']
        years = (gold_latest['Date'] - gold_2016['Date'].iloc[0]).days / 365.25
        total_ret = (p_now / p2016 - 1) * 100
        ann_ret = ((p_now / p2016) ** (1 / years) - 1) * 100

        lines.append(f"周金涛在 2016 年初建议买入黄金，当时金价约 **${p2016:,.0f}**。")
        lines.append(f"截至 {gold_latest['Date'].strftime('%Y-%m')}，金价约 **${p_now:,.0f}**。\n")
        lines.append(f"- **总收益: {total_ret:+.1f}%**")
        lines.append(f"- **年化收益: {ann_ret:+.1f}%**")
        lines.append(f"- **持有年数: {years:.1f} 年**\n")
        lines.append("结论: 周金涛的预判**高度准确**。黄金在这一时期的表现远超大多数传统资产。\n")

    lines.append("---\n")
    lines.append("## 四、当前位置与展望\n")

    lines.append("按照周金涛框架，2025年是第5轮康波衰退期的尾声，可能即将进入萧条期或第6轮的回升期。\n")
    lines.append("**历史上康波回升期（春天）黄金的表现:**\n")

    spring_phases = stats_df[stats_df['season'] == '回升']
    for _, row in spring_phases.iterrows():
        lines.append(f"- {row['phase']} ({row['start']}-{row['end']}): 年化 {row['annualized_return']:+.1f}%")

    if len(spring_phases) > 0:
        avg_spring = spring_phases['annualized_return'].mean()
        lines.append(f"\n回升期平均年化: **{avg_spring:+.1f}%**\n")

    lines.append("**关键变量:**")
    lines.append("- 如果全球进入新一轮技术革命（AI/能源转型），黄金可能随着风险偏好回升而承压")
    lines.append("- 如果去美元化趋势和央行购金持续，黄金可能维持强势")
    lines.append("- 实际利率、地缘政治、美元指数仍是短期核心驱动因素\n")

    lines.append("---\n")
    lines.append("## 五、方法说明\n")
    lines.append("- **数据**: 1833-2025.07 月度数据来自 GitHub datasets/gold-prices, 2025.08-2026.03 补充自用户每日数据")
    lines.append("- **康波划分**: 基于周金涛框架（第5轮: 回升1991-2004, 繁荣2004-2015, 衰退2015-2025）")
    lines.append("- **年化收益率**: (终值/初值)^(1/年数) - 1")
    lines.append("- **最大回撤**: 期间内从峰值到谷底的最大跌幅")
    lines.append("- **波动率**: 月度收益率标准差 × √12\n")
    lines.append("> 注: 康波周期理论存在学术争议，不同经济学家对阶段划分有分歧。本报告采用周金涛主流划分，仅供参考。")

    report_text = '\n'.join(lines)
    report_path = os.path.join(OUTPUT_DIR, 'kondratiev_report.md')
    with open(report_path, 'w', encoding='utf-8') as f:
        f.write(report_text)
    print(f"  已生成: kondratiev_report.md")
    return report_text


def main():
    print("=" * 60)
    print("  黄金价格与康波周期分析")
    print("=" * 60)

    # 1. 加载数据
    print("\n[1/5] 加载与合并数据...")
    df = load_and_merge_data()

    # 2. 计算各阶段统计
    print("\n[2/5] 计算各康波阶段黄金表现...")
    stats_df = compute_phase_stats(df)
    stats_df.to_csv(os.path.join(OUTPUT_DIR, 'kondratiev_stats.csv'), index=False, encoding='utf-8-sig')
    print("  已生成: kondratiev_stats.csv")

    # 3. 绘制图表
    print("\n[3/5] 绘制全景时间线...")
    plot_kondratiev_timeline(df)

    print("\n[4/5] 绘制统计图表...")
    plot_phase_stats(stats_df)
    plot_winter_comparison(df)
    plot_season_aggregate(stats_df)

    # 5. 生成报告
    print("\n[5/5] 生成分析报告...")
    report = generate_report(df, stats_df)

    print("\n" + "=" * 60)
    print("  分析完成！所有结果已保存到 output/ 目录")
    print("=" * 60)

    print("\n" + report)


if __name__ == '__main__':
    main()
