# import pandas as pd
# import numpy as np
# from sklearn.model_selection import train_test_split, GridSearchCV
# from sklearn.metrics import classification_report, roc_auc_score, confusion_matrix, precision_recall_curve
# import xgboost as xgb
# import matplotlib.pyplot as plt
# import matplotlib
# import os
# import warnings
# warnings.filterwarnings('ignore')
#
# # ========== 中文字体设置 ==========
# try:
#     matplotlib.font_manager.fontManager.addfont('C:/Windows/Fonts/msyh.ttc')
#     plt.rcParams['font.sans-serif'] = ['Microsoft YaHei', 'SimHei', 'WenQuanYi Micro Hei', 'Arial']
# except:
#     pass
# plt.rcParams['axes.unicode_minus'] = False
#
# # ========== 1. 读取数据 ==========
# df = pd.read_csv(
#     '../data/supply_chain_data.csv',
#     encoding='utf-8-sig',
#     parse_dates=['订单日期', '承诺交付日', '实际交付日']
# )
#
# print("原始数据形状：", df.shape)
# print("延迟订单比例：{:.2%}".format(df['是否延迟'].mean()))
#
# # ========== 2. 强化特征工程 ==========
# df = df.sort_values('订单日期').reset_index(drop=True)
#
# # 2.1 供应商历史延迟率（扩展窗口）
# df['供应商历史延迟率'] = df.groupby('供应商名称')['是否延迟'].transform(
#     lambda x: x.shift().expanding().mean()
# )
# df['供应商历史延迟率'] = df['供应商历史延迟率'].fillna(df['是否延迟'].mean())
#
# # 2.2 供应商最近3笔订单的延迟率（近期表现）
# df['供应商近3单延迟率'] = df.groupby('供应商名称')['是否延迟'].transform(
#     lambda x: x.shift().rolling(3, min_periods=1).mean()
# )
# df['供应商近3单延迟率'] = df['供应商近3单延迟率'].fillna(df['是否延迟'].mean())
#
# # 2.3 供应商历史最大延迟天数
# df['供应商历史最大延迟'] = df.groupby('供应商名称')['延迟天数'].transform(
#     lambda x: x.shift().expanding().max()
# )
# df['供应商历史最大延迟'] = df['供应商历史最大延迟'].fillna(0)
#
# # 2.4 供应商平均评分
# df['供应商平均评分'] = df.groupby('供应商名称')['供应商评分'].transform('mean')
#
# # 2.5 零部件历史平均延迟天数
# df['零件历史延迟均天'] = df.groupby('零部件名称')['延迟天数'].transform(
#     lambda x: x.shift().expanding().mean()
# )
# df['零件历史延迟均天'] = df['零件历史延迟均天'].fillna(df['延迟天数'].mean())
#
# # 2.6 零部件近3单延迟均天
# df['零件近3单延迟均天'] = df.groupby('零部件名称')['延迟天数'].transform(
#     lambda x: x.shift().rolling(3, min_periods=1).mean()
# )
# df['零件近3单延迟均天'] = df['零件近3单延迟均天'].fillna(df['延迟天数'].mean())
#
# # 2.7 供应商当前进行中的订单数（压力指数）
# df['供应商在途订单数'] = df.groupby('供应商名称').cumcount()  # 粗略替代：累计订单数，可反映业务量
#
# # 2.8 运输方式 one-hot
# df = pd.get_dummies(df, columns=['运输方式'], prefix='运输')
#
# # 2.9 时间特征
# df['月份'] = df['订单日期'].dt.month
# df['星期几'] = df['订单日期'].dt.dayofweek  # 周几下单是否影响？
#
# # 2.10 交互特征
# df['订单金额'] = df['数量'] * df['单价']
# df['数量×提前期'] = df['数量'] * df['提前期_天']
#
# # ========== 3. 选择更丰富的特征 ==========
# feature_cols = [
#     '数量', '单价', '订单金额',
#     '提前期_天', '供应商评分', '供应商历史延迟率',
#     '供应商近3单延迟率', '供应商历史最大延迟',
#     '供应商平均评分', '供应商在途订单数',
#     '零件历史延迟均天', '零件近3单延迟均天',
#     '月份', '星期几', '数量×提前期',
#     '运输_海运', '运输_陆运', '运输_空运'
# ]
#
# X = df[feature_cols]
# y = df['是否延迟']
#
# # ========== 4. 按时间切分 ==========
# split_idx = int(len(df) * 0.7)
# X_train, X_test = X.iloc[:split_idx], X.iloc[split_idx:]
# y_train, y_test = y.iloc[:split_idx], y.iloc[split_idx:]
#
# print(f"训练集样本数：{len(X_train)}，测试集样本数：{len(X_test)}")
# print(f"训练集延迟比例：{y_train.mean():.2%}，测试集延迟比例：{y_test.mean():.2%}")
#
# # ========== 5. XGBoost 模型与调参 ==========
# # 基础参数
# xgb_model = xgb.XGBClassifier(
#     objective='binary:logistic',
#     eval_metric='auc',
#     use_label_encoder=False,
#     random_state=42
# )
#
# # 超参数网格（缩小范围以快速运行）
# param_grid = {
#     'n_estimators': [100, 200],
#     'max_depth': [5, 7, 9],
#     'learning_rate': [0.05, 0.1],
#     'subsample': [0.8, 1.0],
#     'colsample_bytree': [0.8, 1.0],
#     'scale_pos_weight': [1, 1.5]  # 处理类别不平衡，因正类略少
# }
#
# # 网格搜索，使用3折交叉验证
# grid = GridSearchCV(
#     xgb_model, param_grid,
#     cv=3, scoring='roc_auc', n_jobs=-1, verbose=1
# )
# grid.fit(X_train, y_train)
#
# print("最佳参数：", grid.best_params_)
# best_model = grid.best_estimator_
#
# # ========== 6. 评估 ==========
# y_pred = best_model.predict(X_test)
# y_prob = best_model.predict_proba(X_test)[:, 1]
#
# print("\n========== 分类报告 ==========")
# print(classification_report(y_test, y_pred, target_names=['未延迟', '延迟']))
# print("========== 混淆矩阵 ==========")
# print(confusion_matrix(y_test, y_pred))
#
# auc = roc_auc_score(y_test, y_prob)
# print(f"AUC 值：{auc:.4f}")
#
# # ========== 7. 调整阈值优化召回率 ==========
# precisions, recalls, thresholds = precision_recall_curve(y_test, y_prob)
# # 寻找使召回率 >= 0.75 的最小阈值
# target_recall = 0.75
# idx = np.where(recalls >= target_recall)[0]
# if len(idx) > 0:
#     opt_threshold = thresholds[idx[0]]
#     print(f"为达到召回率 >= {target_recall}，建议阈值设为：{opt_threshold:.4f}")
#     y_pred_adj = (y_prob >= opt_threshold).astype(int)
#     print("\n========== 调整阈值后的分类报告 ==========")
#     print(classification_report(y_test, y_pred_adj, target_names=['未延迟', '延迟']))
# else:
#     print("无法达到目标召回率，请放宽要求。")
#
# # ========== 8. 特征重要性（基于增益） ==========
# importance = best_model.feature_importances_
# feat_imp = pd.Series(importance, index=feature_cols).sort_values(ascending=False)
# print("\n========== 特征重要性 Top 15 ==========")
# print(feat_imp.head(15))
#
# plt.figure(figsize=(10, 6))
# feat_imp.head(10).plot(kind='barh')
# plt.title('优化后特征重要性 Top 10 (XGBoost)')
# plt.xlabel('重要性得分')
# plt.gca().invert_yaxis()
# plt.tight_layout()
#
# os.makedirs('../data', exist_ok=True)
# save_path = '../data/feature_importance_xgb.png'
# plt.savefig(save_path, dpi=150)
# print(f"特征重要性图已保存至：{save_path}")
#
# try:
#     plt.show()
# except AttributeError:
#     print("当前环境不支持 plt.show()，请直接查看保存的图片文件。")
#     plt.close()
#
# # ========== 9. 保存最佳模型 ==========
# import joblib
# os.makedirs('../model', exist_ok=True)
# joblib.dump(best_model, '../model/risk_model_xgb.pkl')
# print("优化模型已保存至 model/risk_model_xgb.pkl")
import pandas as pd
import numpy as np
from sklearn.model_selection import GridSearchCV
from sklearn.metrics import classification_report, roc_auc_score, confusion_matrix, precision_recall_curve
import xgboost as xgb
import matplotlib.pyplot as plt
import matplotlib
import os
import warnings
warnings.filterwarnings('ignore')

# ========== 中文字体设置 ==========
try:
    matplotlib.font_manager.fontManager.addfont('C:/Windows/Fonts/msyh.ttc')
    plt.rcParams['font.sans-serif'] = ['Microsoft YaHei', 'SimHei', 'WenQuanYi Micro Hei', 'Arial']
except:
    pass
plt.rcParams['axes.unicode_minus'] = False

# ========== 1. 读取数据 ==========
df = pd.read_csv(
    '../data/supply_chain_data.csv',
    encoding='utf-8-sig',
    parse_dates=['订单日期', '承诺交付日', '实际交付日']
)

print("原始数据形状：", df.shape)
print("延迟订单比例：{:.2%}".format(df['是否延迟'].mean()))

# ========== 2. 强化特征工程 ==========
df = df.sort_values('订单日期').reset_index(drop=True)

# --- 供应商侧特征 ---
# 历史延迟率（全部历史）
df['供应商历史延迟率'] = df.groupby('供应商名称')['是否延迟'].transform(
    lambda x: x.shift().expanding().mean()
)
df['供应商历史延迟率'] = df['供应商历史延迟率'].fillna(df['是否延迟'].mean())

# 近3单延迟率
df['供应商近3单延迟率'] = df.groupby('供应商名称')['是否延迟'].transform(
    lambda x: x.shift().rolling(3, min_periods=1).mean()
)
df['供应商近3单延迟率'] = df['供应商近3单延迟率'].fillna(df['是否延迟'].mean())

# 近10单延迟率（中长期表现）
df['供应商近10单延迟率'] = df.groupby('供应商名称')['是否延迟'].transform(
    lambda x: x.shift().rolling(10, min_periods=1).mean()
)
df['供应商近10单延迟率'] = df['供应商近10单延迟率'].fillna(df['是否延迟'].mean())

# 历史最大延迟天数
df['供应商历史最大延迟'] = df.groupby('供应商名称')['延迟天数'].transform(
    lambda x: x.shift().expanding().max()
)
df['供应商历史最大延迟'] = df['供应商历史最大延迟'].fillna(0)

# 历史平均延迟天数
df['供应商历史均延迟'] = df.groupby('供应商名称')['延迟天数'].transform(
    lambda x: x.shift().expanding().mean()
)
df['供应商历史均延迟'] = df['供应商历史均延迟'].fillna(df['延迟天数'].mean())

# 累计订单数（反映供应商产能压力）
df['供应商累计订单数'] = df.groupby('供应商名称').cumcount()

# 供应商平均评分
df['供应商平均评分'] = df.groupby('供应商名称')['供应商评分'].transform('mean')

# 供应商评分标准差（稳定性）
df['供应商评分标准差'] = df.groupby('供应商名称')['供应商评分'].transform(
    lambda x: x.shift().expanding().std()
)
df['供应商评分标准差'] = df['供应商评分标准差'].fillna(0)

# --- 零部件侧特征 ---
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

# --- 订单自身特征 ---
df['订单金额'] = df['数量'] * df['单价']
df['数量×提前期'] = df['数量'] * df['提前期_天']
df['单价×提前期'] = df['单价'] * df['提前期_天']

# --- 运输方式 One-Hot ---
df = pd.get_dummies(df, columns=['运输方式'], prefix='运输')

# --- 时间特征 ---
df['月份'] = df['订单日期'].dt.month
df['星期几'] = df['订单日期'].dt.dayofweek
df['是否周末'] = (df['星期几'] >= 5).astype(int)
df['是否季度末'] = df['月份'].isin([3, 6, 9, 12]).astype(int)

# ========== 3. 特征列表 ==========
feature_cols = [
    # 供应商行为
    '供应商历史延迟率', '供应商近3单延迟率', '供应商近10单延迟率',
    '供应商历史最大延迟', '供应商历史均延迟',
    '供应商平均评分', '供应商评分标准差', '供应商累计订单数',
    '供应商评分',
    # 零件行为
    '零件历史延迟均天', '零件近10单延迟均天', '零件延迟率',
    # 订单
    '数量', '单价', '订单金额', '提前期_天', '数量×提前期', '单价×提前期',
    # 运输
    '运输_海运', '运输_陆运', '运输_空运',
    # 时间
    '月份', '星期几', '是否周末', '是否季度末'
]

X = df[feature_cols]
y = df['是否延迟']

# ========== 4. 按时间切分 ==========
split_idx = int(len(df) * 0.7)
X_train, X_test = X.iloc[:split_idx], X.iloc[split_idx:]
y_train, y_test = y.iloc[:split_idx], y.iloc[split_idx:]

print(f"训练集：{len(X_train)}，测试集：{len(X_test)}")
print(f"训练集延迟比例：{y_train.mean():.2%}，测试集延迟比例：{y_test.mean():.2%}")

# ========== 5. XGBoost 网格搜索（精简版） ==========
xgb_model = xgb.XGBClassifier(
    objective='binary:logistic',
    eval_metric='auc',
    use_label_encoder=False,
    random_state=42
)

param_grid = {
    'n_estimators': [150],
    'max_depth': [4, 6, 8],
    'learning_rate': [0.05, 0.1],
    'subsample': [0.8],
    'colsample_bytree': [0.8],
    'reg_alpha': [0, 0.1],        # L1 正则化，防止过拟合
    'reg_lambda': [1, 5],         # L2 正则化
}

print("开始网格搜索（共 24 组参数）...")
grid = GridSearchCV(
    xgb_model, param_grid,
    cv=3, scoring='roc_auc', n_jobs=-1, verbose=1
)
grid.fit(X_train, y_train)

print("最佳参数：", grid.best_params_)
best_model = grid.best_estimator_

# ========== 6. 评估 ==========
y_prob = best_model.predict_proba(X_test)[:, 1]
y_pred_default = best_model.predict(X_test)
auc = roc_auc_score(y_test, y_prob)

print(f"\nAUC 值：{auc:.4f}")
print("\n========== 默认阈值分类报告 ==========")
print(classification_report(y_test, y_pred_default, target_names=['未延迟', '延迟']))
print("混淆矩阵：")
print(confusion_matrix(y_test, y_pred_default))

# ========== 7. 寻找最佳阈值 ==========
precisions, recalls, thresholds = precision_recall_curve(y_test, y_prob)

# 方法1：找 F1 最大的阈值
f1_scores = 2 * (precisions * recalls) / (precisions + recalls + 1e-10)
best_f1_idx = np.argmax(f1_scores)
best_f1_threshold = thresholds[best_f1_idx]
print(f"\nF1 最佳阈值：{best_f1_threshold:.4f}，F1={f1_scores[best_f1_idx]:.4f}，"
      f"精确率={precisions[best_f1_idx]:.4f}，召回率={recalls[best_f1_idx]:.4f}")

# 方法2：找召回率≥0.75 且精确率最高的阈值
target_recall = 0.75
candidates = np.where(recalls >= target_recall)[0]
if len(candidates) > 0:
    best_precision_idx = candidates[np.argmax(precisions[candidates])]
    opt_threshold = thresholds[best_precision_idx]
    print(f"召回率≥{target_recall} 最佳阈值：{opt_threshold:.4f}，"
          f"精确率={precisions[best_precision_idx]:.4f}，召回率={recalls[best_precision_idx]:.4f}")
else:
    opt_threshold = 0.5
    print("未找到满足目标召回率的阈值，使用默认 0.5")

# 用最佳阈值预测
y_pred_opt = (y_prob >= best_f1_threshold).astype(int)
print(f"\n========== 最佳阈值（F1最优）分类报告 ==========")
print(classification_report(y_test, y_pred_opt, target_names=['未延迟', '延迟']))

# ========== 8. 特征重要性 ==========
feat_imp = pd.Series(best_model.feature_importances_, index=feature_cols).sort_values(ascending=False)
print("\n========== 特征重要性 Top 20 ==========")
for i, (feat, imp) in enumerate(feat_imp.head(20).items(), 1):
    print(f"{i:2d}. {feat}: {imp:.4f}")

# 画图
plt.figure(figsize=(10, 6))
feat_imp.head(15).plot(kind='barh', color='steelblue')
plt.title('供应链延迟风险 - 特征重要性 Top 15 (XGBoost)')
plt.xlabel('重要性得分（增益）')
plt.gca().invert_yaxis()
plt.tight_layout()

os.makedirs('../data', exist_ok=True)
save_path = '../data/feature_importance_xgb.png'
plt.savefig(save_path, dpi=150)
print(f"\n特征重要性图已保存至：{save_path}")

try:
    plt.show()
except AttributeError:
    plt.close()

# ========== 9. 保存 ==========
import joblib
os.makedirs('../model', exist_ok=True)
joblib.dump(best_model, '../model/risk_model_xgb.pkl')
print("优化模型已保存至 model/risk_model_xgb.pkl")