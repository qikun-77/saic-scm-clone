import pandas as pd
import numpy as np
from datetime import datetime, timedelta
import os

# 设置随机种子，保证结果可复现
np.random.seed(42)

n_orders = 15000

# ========== 中文供应商名称（20家） ==========
suppliers = [
    "上海三立零部件", "浙江万向精工", "江苏恒立液压", "广州昭和汽车",
    "北京海纳川",    "宁波拓普集团", "安徽中鼎密封", "重庆长安志远",
    "天津鹏翎胶管",  "深圳欣旺达",   "武汉东风李尔", "南京奥特佳",
    "青岛双星轮胎",  "柳州福达",     "长沙住友橡胶", "保定立中车轮",
    "厦门正新橡胶",  "长春一汽富维", "沈阳航天三菱", "成都航利汽车"
]

# ========== 中文零部件名称（50种） ==========
parts = [
    "发动机活塞", "刹车片", "燃油泵", "转向机总成", "减震器",
    "空调压缩机", "发电机", "启动电机", "散热器", "中冷器",
    "排气管", "三元催化器", "氧传感器", "节气门体", "进气歧管",
    "曲轴位置传感器", "凸轮轴", "连杆", "飞轮", "离合器片",
    "变速箱齿轮", "半轴", "轮毂轴承", "刹车盘", "制动主缸",
    "ABS泵", "方向机拉杆", "下摆臂", "稳定杆", "平衡杆胶套",
    "发动机支架", "变速箱悬置", "排气管吊耳", "油箱", "碳罐",
    "喷油嘴", "高压油泵", "涡轮增压器", "中冷器管路", "进气软管",
    "空调冷凝器", "蒸发器", "鼓风机电机", "暖风水箱", "电子扇",
    "ECU电脑板", "车身线束", "组合开关", "点火线圈", "火花塞"
]

# ========== 中文运输方式 ==========
transport_modes = ["海运", "陆运", "空运"]

# 供应商被选中的概率（模拟真实订单量差异）
supplier_probs = [
    0.12, 0.08, 0.06, 0.07, 0.05,
    0.06, 0.04, 0.05, 0.03, 0.04,
    0.07, 0.05, 0.04, 0.03, 0.05,
    0.06, 0.03, 0.04, 0.02, 0.03
]
# 归一化确保总和为1
supplier_probs = np.array(supplier_probs) / np.sum(supplier_probs)

data = []
start_date = datetime(2024, 1, 1)

for i in range(n_orders):
    # 订单日期：2024年内随机一天
    order_date = start_date + timedelta(days=np.random.randint(0, 365))

    # 选择供应商
    supplier = np.random.choice(suppliers, p=supplier_probs)
    # 每个供应商的基础延迟风险与索引相关（模拟不同供应商表现差异）
    supplier_idx = suppliers.index(supplier)
    base_delay_prob = 0.1 + (supplier_idx % 5) * 0.08  # 0.1 ~ 0.42

    # 随机选择零部件
    part = np.random.choice(parts)

    # 订货数量（50~500件）
    quantity = np.random.randint(50, 500)
    # 单价（10~200元）
    price = np.round(np.random.uniform(10, 200), 2)

    # 承诺提前期（天）
    promised_lead = np.random.choice([3, 5, 7, 14, 21])
    # 【关键修复】转为原生 int
    promised_delivery = order_date + timedelta(days=int(promised_lead))

    # 运输方式
    transport = np.random.choice(transport_modes, p=[0.5, 0.3, 0.2])

    # 根据运输方式调整延迟概率
    if transport == "海运":
        prob = base_delay_prob * 1.8
    elif transport == "陆运":
        prob = base_delay_prob * 1.2
    else:  # 空运
        prob = base_delay_prob * 0.4

    # 订货量越大，延迟概率越高
    prob += 0.0003 * quantity
    prob = min(prob, 0.9)

    is_delayed = np.random.rand() < prob

    if is_delayed:
        delay_days = np.random.exponential(scale=3) + 1
        actual_delivery = promised_delivery + timedelta(days=int(delay_days))
    else:
        delay_days = 0
        offset = int(np.random.choice([-1, 0, 1], p=[0.1, 0.8, 0.1]))
        actual_delivery = promised_delivery + timedelta(days=offset)

    # 供应商历史评分（与延迟概率负相关，加噪声）
    supplier_rating = round(np.clip(np.random.normal(0.7 - base_delay_prob * 0.5, 0.15), 0, 1), 2)

    data.append([
        f"ORD{i:06d}",      # 订单编号
        supplier,           # 供应商名称
        part,               # 零部件名称
        order_date,
        promised_delivery,
        actual_delivery,
        quantity,
        price,
        promised_lead,
        delay_days if is_delayed else 0,
        1 if is_delayed else 0,
        supplier_rating,
        transport
    ])

# ========== 用中文列名创建 DataFrame ==========
df = pd.DataFrame(data, columns=[
    "订单编号", "供应商名称", "零部件名称", "订单日期",
    "承诺交付日", "实际交付日", "数量", "单价",
    "提前期_天", "延迟天数", "是否延迟", "供应商评分", "运输方式"
])

# 转换日期列类型
df["订单日期"] = pd.to_datetime(df["订单日期"])
df["承诺交付日"] = pd.to_datetime(df["承诺交付日"])
df["实际交付日"] = pd.to_datetime(df["实际交付日"])

# 确保 data 目录存在（相对于项目根目录）
os.makedirs("../data", exist_ok=True)

# 保存为 CSV（用 utf-8-sig 编码，Excel 打开不会乱码）
df.to_csv("../data/supply_chain_data.csv", index=False, encoding="utf-8-sig")

print(f"✅ 数据集生成完毕！共 {len(df)} 条订单记录")
print("📁 文件已保存至：data/supply_chain_data.csv")
print("📋 前5条数据预览：")
print(df.head())