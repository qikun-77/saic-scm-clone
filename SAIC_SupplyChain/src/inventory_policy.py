# # inventory_policy.py
# import pandas as pd
# import numpy as np
# from scipy.stats import norm
# import os
# import warnings
#
# warnings.filterwarnings('ignore')
#
# # ========== 1. 加载数据和模型 ==========
# df = pd.read_csv(
#     '../data/supply_chain_data.csv',
#     encoding='utf-8-sig',
#     parse_dates=['订单日期', '承诺交付日', '实际交付日']
# )
#
# # 模拟新采购订单的特征，用于风险预测（从原数据中抽取未来部分）
# # 实际场景中应该是"下单时还未到货"的订单，这里我们用测试集逻辑模拟
# df = df.sort_values('订单日期').reset_index(drop=True)
#
# # 特征工程（同 risk_model.py，保持一致性）
# df['供应商历史延迟率'] = df.groupby('供应商名称')['是否延迟'].transform(
#     lambda x: x.shift().expanding().mean()
# )
# df['供应商历史延迟率'] = df['供应商历史延迟率'].fillna(df['是否延迟'].mean())
#
# df['供应商近3单延迟率'] = df.groupby('供应商名称')['是否延迟'].transform(
#     lambda x: x.shift().rolling(3, min_periods=1).mean()
# )
# df['供应商近3单延迟率'] = df['供应商近3单延迟率'].fillna(df['是否延迟'].mean())
#
# df['供应商近10单延迟率'] = df.groupby('供应商名称')['是否延迟'].transform(
#     lambda x: x.shift().rolling(10, min_periods=1).mean()
# )
# df['供应商近10单延迟率'] = df['供应商近10单延迟率'].fillna(df['是否延迟'].mean())
#
# df['供应商历史最大延迟'] = df.groupby('供应商名称')['延迟天数'].transform(
#     lambda x: x.shift().expanding().max()
# )
# df['供应商历史最大延迟'] = df['供应商历史最大延迟'].fillna(0)
#
# df['供应商历史均延迟'] = df.groupby('供应商名称')['延迟天数'].transform(
#     lambda x: x.shift().expanding().mean()
# )
# df['供应商历史均延迟'] = df['供应商历史均延迟'].fillna(df['延迟天数'].mean())
#
# df['供应商累计订单数'] = df.groupby('供应商名称').cumcount()
# df['供应商平均评分'] = df.groupby('供应商名称')['供应商评分'].transform('mean')
#
# df['供应商评分标准差'] = df.groupby('供应商名称')['供应商评分'].transform(
#     lambda x: x.shift().expanding().std()
# )
# df['供应商评分标准差'] = df['供应商评分标准差'].fillna(0)
#
# df['零件历史延迟均天'] = df.groupby('零部件名称')['延迟天数'].transform(
#     lambda x: x.shift().expanding().mean()
# )
# df['零件历史延迟均天'] = df['零件历史延迟均天'].fillna(df['延迟天数'].mean())
#
# df['零件近10单延迟均天'] = df.groupby('零部件名称')['延迟天数'].transform(
#     lambda x: x.shift().rolling(10, min_periods=1).mean()
# )
# df['零件近10单延迟均天'] = df['零件近10单延迟均天'].fillna(df['延迟天数'].mean())
#
# df['零件延迟率'] = df.groupby('零部件名称')['是否延迟'].transform(
#     lambda x: x.shift().expanding().mean()
# )
# df['零件延迟率'] = df['零件延迟率'].fillna(df['是否延迟'].mean())
#
# df['订单金额'] = df['数量'] * df['单价']
# df['数量×提前期'] = df['数量'] * df['提前期_天']
# df['单价×提前期'] = df['单价'] * df['提前期_天']
#
# df = pd.get_dummies(df, columns=['运输方式'], prefix='运输')
#
# df['月份'] = df['订单日期'].dt.month
# df['星期几'] = df['订单日期'].dt.dayofweek
# df['是否周末'] = (df['星期几'] >= 5).astype(int)
# df['是否季度末'] = df['月份'].isin([3, 6, 9, 12]).astype(int)
#
# # ========== 2. 加载模型并预测延迟概率 ==========
# import joblib
#
# model = joblib.load('../model/risk_model_xgb.pkl')
#
# feature_cols = [
#     '供应商历史延迟率', '供应商近3单延迟率', '供应商近10单延迟率',
#     '供应商历史最大延迟', '供应商历史均延迟',
#     '供应商平均评分', '供应商评分标准差', '供应商累计订单数', '供应商评分',
#     '零件历史延迟均天', '零件近10单延迟均天', '零件延迟率',
#     '数量', '单价', '订单金额', '提前期_天', '数量×提前期', '单价×提前期',
#     '运输_海运', '运输_陆运', '运输_空运',
#     '月份', '星期几', '是否周末', '是否季度末'
# ]
#
# # 用后30%的数据作为"待补货订单"
# split_idx = int(len(df) * 0.7)
# future_orders = df.iloc[split_idx:].copy()
# future_orders['预测延迟概率'] = model.predict_proba(future_orders[feature_cols])[:, 1]
# future_orders['预测延迟'] = (future_orders['预测延迟概率'] > 0.3238).astype(int)  # 最佳阈值
#
# # ========== 3. 库存模拟（针对某一高频零部件） ==========
# # 选出现频率最高的零件
# top_part = df['零部件名称'].value_counts().index[0]
# print(f"模拟零部件：{top_part}")
#
# part_orders = future_orders[future_orders['零部件名称'] == top_part].sort_values('订单日期').copy()
#
# if len(part_orders) < 30:
#     # 如果数据不够，选有最多订单的那个
#     top_part = future_orders['零部件名称'].value_counts().index[0]
#     part_orders = future_orders[future_orders['零部件名称'] == top_part].sort_values('订单日期').copy()
#
# # 计算需求参数
# daily_demand = part_orders['数量'].mean()
# std_demand = part_orders['数量'].std()
# lead_time = 7  # 提前期7天
# z = norm.ppf(0.95)  # 95%服务水平 → z=1.645
#
# # 经典安全库存
# base_ss = z * std_demand * np.sqrt(lead_time)
# base_ROP = daily_demand * lead_time + base_ss
#
# print(f"平均日需求：{daily_demand:.0f}，需求标准差：{std_demand:.0f}")
# print(f"经典安全库存：{base_ss:.0f}，再订货点：{base_ROP:.0f}")
#
#
# # ========== 4. 模拟：静态策略 vs 风险动态策略 ==========
# def simulate_inventory(orders, rop, ss, use_risk=False, risk_mult=2.0):
#     """
#     模拟库存变化
#     - rop: 再订货点
#     - ss: 安全库存
#     - use_risk: 是否启用风险动态调整
#     - risk_mult: 高风险订单的安全库存倍数
#     """
#     inventory = 1000  # 初始库存
#     in_transit = 0  # 在途库存
#     transit_arrival = None  # 在途货物到达日期
#     shortage_count = 0
#     holding_cost = 0
#     order_cost = 0
#     shortage_units = 0
#
#     for idx, (_, row) in enumerate(orders.iterrows()):
#         # 更新库存：检查在途是否到达
#         if transit_arrival is not None and row['订单日期'] >= transit_arrival:
#             inventory += in_transit
#             in_transit = 0
#             transit_arrival = None
#
#         # 消耗库存（满足需求）
#         demand = row['数量']
#         if inventory >= demand:
#             inventory -= demand
#         else:
#             shortage_count += 1
#             shortage_units += (demand - inventory)
#             inventory = 0
#
#         # 检查是否需要补货
#         effective_ss = ss
#         if use_risk and row['预测延迟概率'] > 0.5:
#             effective_ss = ss * risk_mult
#
#         effective_ROP = daily_demand * lead_time + effective_ss
#
#         if inventory <= effective_ROP and in_transit == 0:
#             # 下单补货
#             order_qty = effective_ROP + 500  # 简单策略：补到ROP+500
#             in_transit = order_qty
#             order_cost += 100  # 每次订货固定成本100元
#             # 模拟在途到达日（如果被预测为延迟，则多等3天）
#             if row['预测延迟概率'] > 0.5:
#                 transit_arrival = row['订单日期'] + pd.Timedelta(days=lead_time + 3)
#             else:
#                 transit_arrival = row['订单日期'] + pd.Timedelta(days=lead_time)
#
#         # 持有成本（每日1元/件）
#         holding_cost += max(inventory, 0)
#
#     return {
#         '缺货次数': shortage_count,
#         '缺货总件数': shortage_units,
#         '持有成本': holding_cost,
#         '订货成本': order_cost,
#         '总成本': holding_cost + order_cost + shortage_units * 50  # 缺货惩罚50元/件
#     }
#
#
# # 运行静态策略
# static_result = simulate_inventory(part_orders, base_ROP, base_ss, use_risk=False)
#
# # 运行动态风险策略
# dynamic_result = simulate_inventory(part_orders, base_ROP, base_ss, use_risk=True, risk_mult=2.0)
#
# # ========== 5. 结果对比 ==========
# print("\n========== 库存策略对比 ==========")
# print(f"{'指标':<15} {'静态策略':<15} {'动态风险策略':<15} {'改善':<10}")
# print("-" * 55)
# for key in ['缺货次数', '缺货总件数', '持有成本', '订货成本', '总成本']:
#     static_val = static_result[key]
#     dynamic_val = dynamic_result[key]
#     if static_val > 0:
#         improvement = (static_val - dynamic_val) / static_val * 100
#     else:
#         improvement = 0
#     print(f"{key:<15} {static_val:<15.0f} {dynamic_val:<15.0f} {improvement:>+.1f}%")
#
# # ========== 6. 保存结果 ==========
# result_df = pd.DataFrame({
#     '指标': ['缺货次数', '缺货总件数', '持有成本', '订货成本', '总成本'],
#     '静态策略': [static_result['缺货次数'], static_result['缺货总件数'],
#                  static_result['持有成本'], static_result['订货成本'], static_result['总成本']],
#     '动态风险策略': [dynamic_result['缺货次数'], dynamic_result['缺货总件数'],
#                      dynamic_result['持有成本'], dynamic_result['订货成本'], dynamic_result['总成本']],
# })
# os.makedirs('../data', exist_ok=True)
# result_df.to_csv('../data/inventory_comparison.csv', index=False, encoding='utf-8-sig')
# print("\n结果已保存至 data/inventory_comparison.csv")


import pandas as pd
import numpy as np
from scipy.stats import norm
import os
import warnings

warnings.filterwarnings('ignore')

# ========== 1. 加载数据并做特征工程 ==========
df = pd.read_csv(
    '../data/supply_chain_data.csv',
    encoding='utf-8-sig',
    parse_dates=['订单日期', '承诺交付日', '实际交付日']
)

df = df.sort_values('订单日期').reset_index(drop=True)

# 特征工程（与 risk_model.py 完全一致）
df['供应商历史延迟率'] = df.groupby('供应商名称')['是否延迟'].transform(
    lambda x: x.shift().expanding().mean()
)
df['供应商历史延迟率'] = df['供应商历史延迟率'].fillna(df['是否延迟'].mean())

df['供应商近3单延迟率'] = df.groupby('供应商名称')['是否延迟'].transform(
    lambda x: x.shift().rolling(3, min_periods=1).mean()
)
df['供应商近3单延迟率'] = df['供应商近3单延迟率'].fillna(df['是否延迟'].mean())

df['供应商近10单延迟率'] = df.groupby('供应商名称')['是否延迟'].transform(
    lambda x: x.shift().rolling(10, min_periods=1).mean()
)
df['供应商近10单延迟率'] = df['供应商近10单延迟率'].fillna(df['是否延迟'].mean())

df['供应商历史最大延迟'] = df.groupby('供应商名称')['延迟天数'].transform(
    lambda x: x.shift().expanding().max()
)
df['供应商历史最大延迟'] = df['供应商历史最大延迟'].fillna(0)

df['供应商历史均延迟'] = df.groupby('供应商名称')['延迟天数'].transform(
    lambda x: x.shift().expanding().mean()
)
df['供应商历史均延迟'] = df['供应商历史均延迟'].fillna(df['延迟天数'].mean())

df['供应商累计订单数'] = df.groupby('供应商名称').cumcount()
df['供应商平均评分'] = df.groupby('供应商名称')['供应商评分'].transform('mean')

df['供应商评分标准差'] = df.groupby('供应商名称')['供应商评分'].transform(
    lambda x: x.shift().expanding().std()
)
df['供应商评分标准差'] = df['供应商评分标准差'].fillna(0)

df['零件历史延迟均天'] = df.groupby('零部件名称')['延迟天数'].transform(
    lambda x: x.shift().expanding().mean()
)
df['零件历史延迟均天'] = df['零件历史延迟均天'].fillna(df['延迟天数'].mean())

df['零件近10单延迟均天'] = df.groupby('零部件名称')['延迟天数'].transform(
    lambda x: x.shift().rolling(10, min_periods=1).mean()
)
df['零件近10单延迟均天'] = df['零件近10单延迟均天'].fillna(df['延迟天数'].mean())

df['零件延迟率'] = df.groupby('零部件名称')['是否延迟'].transform(
    lambda x: x.shift().expanding().mean()
)
df['零件延迟率'] = df['零件延迟率'].fillna(df['是否延迟'].mean())

df['订单金额'] = df['数量'] * df['单价']
df['数量×提前期'] = df['数量'] * df['提前期_天']
df['单价×提前期'] = df['单价'] * df['提前期_天']

df = pd.get_dummies(df, columns=['运输方式'], prefix='运输')

df['月份'] = df['订单日期'].dt.month
df['星期几'] = df['订单日期'].dt.dayofweek
df['是否周末'] = (df['星期几'] >= 5).astype(int)
df['是否季度末'] = df['月份'].isin([3, 6, 9, 12]).astype(int)

# ========== 2. 加载模型并预测 ==========
import joblib

model = joblib.load('../model/risk_model_xgb.pkl')

feature_cols = [
    '供应商历史延迟率', '供应商近3单延迟率', '供应商近10单延迟率',
    '供应商历史最大延迟', '供应商历史均延迟',
    '供应商平均评分', '供应商评分标准差', '供应商累计订单数', '供应商评分',
    '零件历史延迟均天', '零件近10单延迟均天', '零件延迟率',
    '数量', '单价', '订单金额', '提前期_天', '数量×提前期', '单价×提前期',
    '运输_海运', '运输_陆运', '运输_空运',
    '月份', '星期几', '是否周末', '是否季度末'
]

split_idx = int(len(df) * 0.7)
future_orders = df.iloc[split_idx:].copy()
future_orders['预测延迟概率'] = model.predict_proba(future_orders[feature_cols])[:, 1]

# ========== 3. 模拟参数 ==========
top_part = future_orders['零部件名称'].value_counts().index[0]
print(f"模拟零部件：{top_part}")

part_orders = future_orders[future_orders['零部件名称'] == top_part].sort_values('订单日期').copy()

daily_demand = part_orders['数量'].mean()
std_demand = part_orders['数量'].std()
lead_time = 7
z = norm.ppf(0.95)

base_ss = z * std_demand * np.sqrt(lead_time)
base_ROP = daily_demand * lead_time + base_ss

print(f"平均日需求：{daily_demand:.0f}，需求标准差：{std_demand:.0f}")
print(f"经典安全库存：{base_ss:.0f}，再订货点：{base_ROP:.0f}")


# ========== 4. 改进版库存模拟 ==========
def simulate_inventory_v2(orders, rop, ss, strategy='static'):
    """
    strategy:
      - 'static': 固定安全库存
      - 'linear': 根据预测概率线性调整安全库存 (1.0 ~ 2.0 倍)
      - 'graded': 分级调整（低风险不变，中风险1.5倍，高风险2倍）
    """
    inventory = 1500  # 初始库存
    in_transit = 0
    transit_arrival = None
    shortage_count = 0
    shortage_units = 0
    holding_cost = 0
    order_cost = 0
    max_inventory = base_ROP * 2  # 库存上限，防止无限囤货

    for _, row in orders.iterrows():
        # 在途到达
        if transit_arrival is not None and row['订单日期'] >= transit_arrival:
            inventory = min(inventory + in_transit, max_inventory)
            in_transit = 0
            transit_arrival = None

        # 满足需求
        demand = row['数量']
        if inventory >= demand:
            inventory -= demand
        else:
            shortage_count += 1
            shortage_units += (demand - inventory)
            inventory = 0

        # 计算风险调整后的安全库存
        prob = row['预测延迟概率']

        if strategy == 'static':
            effective_ss = ss
        elif strategy == 'linear':
            # 概率 0→1 映射为倍数 1.0→2.0
            multiplier = 1.0 + prob
            effective_ss = ss * multiplier
        elif strategy == 'graded':
            if prob < 0.4:
                multiplier = 1.0
            elif prob < 0.6:
                multiplier = 1.5
            else:
                multiplier = 2.0
            effective_ss = ss * multiplier
        else:
            effective_ss = ss

        effective_ROP = daily_demand * lead_time + effective_ss

        # 补货决策
        if inventory <= effective_ROP and in_transit == 0:
            order_qty = effective_ROP + 300 - inventory  # 只补到ROP+300
            order_qty = max(order_qty, 100)  # 最少订100件
            in_transit = order_qty
            order_cost += 100

            # 高风险订单模拟延迟到货
            if prob > 0.5:
                transit_arrival = row['订单日期'] + pd.Timedelta(days=lead_time + 3)
            else:
                transit_arrival = row['订单日期'] + pd.Timedelta(days=lead_time)

        holding_cost += max(inventory, 0) * 1  # 日持有成本1元/件

    return {
        '缺货次数': shortage_count,
        '缺货总件数': int(shortage_units),
        '持有成本': int(holding_cost),
        '订货成本': order_cost,
        '总成本': int(holding_cost + order_cost + shortage_units * 50)
    }


# ========== 5. 三种策略对比 ==========
static = simulate_inventory_v2(part_orders, base_ROP, base_ss, 'static')
linear = simulate_inventory_v2(part_orders, base_ROP, base_ss, 'linear')
graded = simulate_inventory_v2(part_orders, base_ROP, base_ss, 'graded')

print("\n========== 三种库存策略对比 ==========")
print(f"{'指标':<15} {'静态':<12} {'线性风险':<12} {'分级风险':<12}")
print("-" * 55)
for key in ['缺货次数', '缺货总件数', '持有成本', '订货成本', '总成本']:
    print(f"{key:<15} {static[key]:<12} {linear[key]:<12} {graded[key]:<12}")

# 改善幅度
print("\n========== 相比静态策略的改善 ==========")
print(f"{'指标':<15} {'线性风险':<15} {'分级风险':<15}")
print("-" * 45)
for key in ['缺货次数', '缺货总件数', '总成本']:
    s = static[key]
    l = linear[key]
    g = graded[key]
    if s > 0:
        l_imp = (s - l) / s * 100
        g_imp = (s - g) / s * 100
        print(f"{key:<15} {l_imp:>+.1f}%{'':<9} {g_imp:>+.1f}%")
    else:
        print(f"{key:<15} N/A{'':<11} N/A")

# ========== 6. 保存 ==========
result_df = pd.DataFrame({
    '指标': ['缺货次数', '缺货总件数', '持有成本', '订货成本', '总成本'],
    '静态策略': [static['缺货次数'], static['缺货总件数'], static['持有成本'], static['订货成本'], static['总成本']],
    '线性风险策略': [linear['缺货次数'], linear['缺货总件数'], linear['持有成本'], linear['订货成本'],
                     linear['总成本']],
    '分级风险策略': [graded['缺货次数'], graded['缺货总件数'], graded['持有成本'], graded['订货成本'],
                     graded['总成本']],
})
os.makedirs('../data', exist_ok=True)
result_df.to_csv('../data/inventory_comparison.csv', index=False, encoding='utf-8-sig')
print("\n结果已保存至 data/inventory_comparison.csv")