from flask import Flask, render_template, jsonify
import pandas as pd
import numpy as np
import joblib
import random
import threading
import time
from datetime import datetime

app = Flask(__name__)

# ==================== 加载真实模型 ====================
try:
    model = joblib.load('model/risk_model_xgb.pkl')
    print("✅ XGBoost 风险模型加载成功")
except:
    model = None
    print("⚠️ 模型未找到，使用备用规则")

# ==================== 加载历史数据 ====================
df_hist = pd.read_csv(
    'data/supply_chain_data.csv',
    encoding='utf-8-sig',
    parse_dates=['订单日期', '承诺交付日', '实际交付日']
)
df_hist = df_hist.sort_values('订单日期').reset_index(drop=True)

global_delay_mean = df_hist['是否延迟'].mean()

# ==================== 全局实时数据 ====================
lock = threading.Lock()

suppliers = [
    "上海三立零部件", "浙江万向精工", "江苏恒立液压", "广州昭和汽车",
    "北京海纳川", "宁波拓普集团", "安徽中鼎密封", "重庆长安志远",
    "天津鹏翎胶管", "深圳欣旺达", "武汉东风李尔", "南京奥特佳",
    "青岛双星轮胎", "柳州福达", "长沙住友橡胶", "保定立中车轮",
    "厦门正新橡胶", "长春一汽富维", "沈阳航天三菱", "成都航利汽车"
]

parts = [
    "发动机活塞", "刹车片", "燃油泵", "转向机总成", "减震器",
    "空调压缩机", "发电机", "启动电机", "散热器", "中冷器",
    "排气管", "三元催化器", "氧传感器", "节气门体", "进气歧管",
    "曲轴位置传感器", "凸轮轴", "连杆", "飞轮", "离合器片",
    "变速箱齿轮", "半轴", "轮毂轴承", "刹车盘", "制动主缸",
    "ABS泵", "方向机拉杆", "下摆臂", "稳定杆", "平衡杆胶套"
]

regions = ["华东", "华南", "华北", "西南", "华中", "东北"]

# 供应商历史统计
supplier_history = {}
for s in suppliers:
    s_data = df_hist[df_hist['供应商名称'] == s]
    if len(s_data) > 0:
        supplier_history[s] = {
            'delay_rate': s_data['是否延迟'].mean(),
            'avg_delay': s_data['延迟天数'].mean(),
            'max_delay': s_data['延迟天数'].max(),
            'rating': s_data['供应商评分'].mean(),
            'order_count': len(s_data)
        }
    else:
        supplier_history[s] = {
            'delay_rate': global_delay_mean,
            'avg_delay': 3,
            'max_delay': 10,
            'rating': 0.7,
            'order_count': 0
        }

# 零件历史统计
part_history = {}
for p in parts:
    p_data = df_hist[df_hist['零部件名称'] == p]
    if len(p_data) > 0:
        part_history[p] = {
            'delay_rate': p_data['是否延迟'].mean(),
            'avg_delay': p_data['延迟天数'].mean()
        }
    else:
        part_history[p] = {
            'delay_rate': global_delay_mean,
            'avg_delay': 3
        }

# 库存
inventory_data = {}
for part in parts:
    inventory_data[part] = {
        "current": random.randint(50, 500),
        "safety": random.randint(100, 300),
        "max": 600,
        "daily_use": random.randint(10, 50),
        "in_transit": random.randint(0, 200)
    }

recent_orders = []
alerts_list = []
order_counter = 15000
total_orders_all = len(df_hist)
delayed_orders_all = int(df_hist['是否延迟'].sum())

# ==================== 风险预测 ====================
def predict_risk(supplier, part, transport, quantity, price, lead_time):
    if model is not None:
        try:
            s_hist = supplier_history.get(supplier, supplier_history[suppliers[0]])
            p_hist = part_history.get(part, part_history[parts[0]])

            features = pd.DataFrame([{
                '供应商历史延迟率': s_hist['delay_rate'],
                '供应商近3单延迟率': s_hist['delay_rate'],
                '供应商近10单延迟率': s_hist['delay_rate'],
                '供应商历史最大延迟': s_hist['max_delay'],
                '供应商历史均延迟': s_hist['avg_delay'],
                '供应商平均评分': s_hist['rating'],
                '供应商评分标准差': 0.1,
                '供应商累计订单数': s_hist['order_count'],
                '供应商评分': s_hist['rating'],
                '零件历史延迟均天': p_hist['avg_delay'],
                '零件近10单延迟均天': p_hist['avg_delay'],
                '零件延迟率': p_hist['delay_rate'],
                '数量': quantity,
                '单价': price,
                '订单金额': quantity * price,
                '提前期_天': lead_time,
                '数量×提前期': quantity * lead_time,
                '单价×提前期': price * lead_time,
                '运输_海运': 1 if transport == '海运' else 0,
                '运输_陆运': 1 if transport == '陆运' else 0,
                '运输_空运': 1 if transport == '空运' else 0,
                '月份': datetime.now().month,
                '星期几': datetime.now().weekday(),
                '是否周末': 1 if datetime.now().weekday() >= 5 else 0,
                '是否季度末': 1 if datetime.now().month in [3, 6, 9, 12] else 0
            }])

            prob = model.predict_proba(features)[0, 1]
            return round(float(prob), 4)
        except Exception as e:
            print(f"模型预测失败: {e}")

    # 备用规则
    base = supplier_history.get(supplier, {}).get('delay_rate', 0.4)
    if transport == '海运':
        prob = min(0.95, base * 1.8)
    elif transport == '陆运':
        prob = min(0.85, base * 1.2)
    else:
        prob = min(0.6, base * 0.5)
    return round(prob + random.uniform(-0.05, 0.05), 4)

# ==================== 后台任务 ====================
def background_task():
    global order_counter, total_orders_all, recent_orders, alerts_list

    while True:
        time.sleep(2)

        # 更新库存
        for part, info in inventory_data.items():
            info["current"] = max(0, info["current"] - random.randint(0, info["daily_use"]))
            if info["current"] < info["safety"] and info["in_transit"] == 0:
                info["in_transit"] = info["safety"] * 2
            if info["in_transit"] > 0 and random.random() < 0.15:
                arrive = min(info["in_transit"], random.randint(50, 200))
                info["current"] = min(info["max"], info["current"] + arrive)
                info["in_transit"] -= arrive

        # 生成新订单
        order_counter += 1
        supplier = random.choice(suppliers)
        part = random.choice(parts)
        transport = random.choice(["海运", "陆运", "空运"])
        quantity = random.randint(50, 500)
        price = round(random.uniform(10, 200), 2)
        lead_time = random.choice([3, 5, 7, 14, 21])

        risk = predict_risk(supplier, part, transport, quantity, price, lead_time)

        if risk > 0.5:
            level = "高"
        elif risk > 0.3:
            level = "中"
        else:
            level = "低"

        new_order = {
            "id": f"PO{order_counter:06d}",
            "time": datetime.now().strftime("%H:%M:%S"),
            "supplier": supplier,
            "supplier_short": supplier[:4] + "...",
            "part": part,
            "quantity": quantity,
            "amount": round(quantity * price, 2),
            "transport": transport,
            "risk": risk,
            "risk_pct": round(risk * 100, 1),
            "level": level
        }

        with lock:
            recent_orders.insert(0, new_order)
            if len(recent_orders) > 50:
                recent_orders = recent_orders[:50]
            total_orders_all += 1

        # 报警
        if level == "高":
            with lock:
                alerts_list.insert(0, {
                    "time": datetime.now().strftime("%H:%M:%S"),
                    "type": "高风险订单",
                    "level": "严重",
                    "content": f"模型预测: {supplier} - {part} - 延迟概率{risk*100:.0f}%"
                })

        for part_name, info in inventory_data.items():
            if info["current"] < info["safety"] * 0.5:
                with lock:
                    alerts_list.insert(0, {
                        "time": datetime.now().strftime("%H:%M:%S"),
                        "type": "库存预警",
                        "level": "警告",
                        "content": f"{part_name} 库存仅{info['current']}件，低于安全库存{info['safety']}件的50%"
                    })

        with lock:
            if len(alerts_list) > 30:
                alerts_list = alerts_list[:30]

thread = threading.Thread(target=background_task, daemon=True)
thread.start()

# ==================== 路由 ====================
@app.route('/')
def index():
    return render_template('dashboard.html')

@app.route('/api/dashboard')
def dashboard():
    with lock:
        orders_snap = list(recent_orders[:20])
        alerts_snap = list(alerts_list[:15])

        inv_list = []
        low_count = 0
        for part_name, info in inventory_data.items():
            if info["current"] < info["safety"] * 0.5:
                status = "缺货"
                low_count += 1
            elif info["current"] < info["safety"]:
                status = "偏低"
            else:
                status = "正常"
            inv_list.append({
                "part": part_name,
                "current": info["current"],
                "safety": info["safety"],
                "status": status
            })
        inv_list.sort(key=lambda x: x["current"] / max(x["safety"], 1))

        supplier_stats = {}
        for o in orders_snap:
            s = o["supplier"]
            if s not in supplier_stats:
                supplier_stats[s] = {"risk_sum": 0, "count": 0, "region": random.choice(regions)}
            supplier_stats[s]["risk_sum"] += o["risk"]
            supplier_stats[s]["count"] += 1

        supplier_risk = []
        for s, v in supplier_stats.items():
            supplier_risk.append({
                "name": s,
                "region": v["region"],
                "risk": round(v["risk_sum"] / v["count"], 3),
                "count": v["count"]
            })
        supplier_risk.sort(key=lambda x: x["risk"], reverse=True)

        region_risk = {}
        for r in regions:
            region_risk[r] = {"risk_sum": 0, "count": 0}
        for o in orders_snap:
            for sr in supplier_risk:
                if sr["name"] == o["supplier"]:
                    region_risk[sr["region"]]["risk_sum"] += o["risk"]
                    region_risk[sr["region"]]["count"] += 1
                    break

        region_list = []
        for r, v in region_risk.items():
            region_list.append({
                "region": r,
                "risk": round(v["risk_sum"] / max(v["count"], 1), 3),
                "count": v["count"]
            })

        transport_data = {"海运": [], "陆运": [], "空运": []}
        for o in orders_snap:
            transport_data[o["transport"]].append(o["risk"])
        transport_list = []
        for t, risks in transport_data.items():
            transport_list.append({
                "name": t,
                "risk": round(sum(risks) / max(len(risks), 1), 3),
                "count": len(risks)
            })

        high_risk_count = sum(1 for o in orders_snap if o["level"] == "高")

    return jsonify({
        "stats": {
            "total": total_orders_all,
            "delay_rate": round(delayed_orders_all / total_orders_all * 100, 1),
            "realtime_count": len(orders_snap),
            "high_risk": high_risk_count,
            "low_inventory": low_count
        },
        "orders": orders_snap,
        "suppliers": supplier_risk[:10],
        "regions": region_list,
        "transports": transport_list,
        "inventory": inv_list[:20],
        "alerts": alerts_snap
    })

if __name__ == '__main__':
    print("=" * 55)
    print("  上汽供应链风险预警与智能补货系统 v3.0")
    print(f"  模型状态: {'XGBoost 已加载' if model else '备用规则'}")
    print("  后台更新中（每2秒）...")
    print("  打开 http://127.0.0.1:5000")
    print("=" * 55)
    app.run(debug=False, port=5000)