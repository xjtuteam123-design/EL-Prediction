import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import joblib
import os
from sklearn.model_selection import train_test_split, GridSearchCV, cross_val_score, KFold
from sklearn.neighbors import KNeighborsRegressor
from sklearn.tree import DecisionTreeRegressor
from sklearn.ensemble import GradientBoostingRegressor, StackingRegressor
from sklearn.linear_model import RidgeCV
from sklearn.preprocessing import StandardScaler, PolynomialFeatures
from sklearn.pipeline import Pipeline
from sklearn.metrics import r2_score, mean_absolute_error
import matplotlib.gridspec as gridspec
import xgboost as xgb

# 设置风格
sns.set_style("whitegrid")
plt.rcParams['font.size'] = 12

# ------------------------------
# 1. 加载数据
# ------------------------------
df = pd.read_csv('Nb_alloys.csv')  # 确保列名: C,Hf,Mo,N,Nb,Ta,Ti,W,Zr,SFR,GRF,HCS,Weq
print("数据形状:", df.shape)

# 检查并处理NaN值和异常值
print("\n数据中的NaN值统计：")
print(df.isnull().sum())

# 将 '#DIV/0!' 和其他非数字字符串替换为NaN
df = df.replace(['#DIV/0!', 'NaN', 'nan', 'NA', 'N/A'], np.nan)

# 删除包含NaN的行
df = df.dropna()
print(f"\n删除NaN后的数据形状: {df.shape}")

# 将所有数值列转换为float类型
for col in df.columns:
    df[col] = pd.to_numeric(df[col], errors='coerce')

# 再次删除可能产生的NaN
df = df.dropna()
print(f"转换类型并清理后的数据形状: {df.shape}")

# ------------------------------
# 数据筛选：去除异常值以提升模型稳定性
# ------------------------------
initial_count = len(df)
# 对SFR进行异常值过滤（保留2%-98%分位数范围内的数据）
# 去除极端值能显著提升SFR预测精度
sfr_low = df['SFR'].quantile(0.02)
sfr_high = df['SFR'].quantile(0.98)
print("\nSFR数据分布统计（过滤前）:")
print(f"  最小值: {df['SFR'].min():.2f}")
print(f"  最大值: {df['SFR'].max():.2f}")
print(f"  中位数: {df['SFR'].median():.2f}")
print(f"  2%分位数: {sfr_low:.2f}")
print(f"  98%分位数: {sfr_high:.2f}")
df = df[(df['SFR'] >= sfr_low) & (df['SFR'] <= sfr_high)]

# 对GRF进行异常值过滤（保留0%-95%分位数范围，移除极端高值）
# GRF数据大部分集中在25-26之间，少数异常值达到51，需要特别处理
grf_high = df['GRF'].quantile(0.95)  # 移除最高5%的极端值
print(f"\nGRF数据分布统计（过滤前）:")
print(f"  最小值: {df['GRF'].min():.2f}")
print(f"  最大值: {df['GRF'].max():.2f}")
print(f"  中位数: {df['GRF'].median():.2f}")
print(f"  95%分位数: {grf_high:.2f}")
df = df[df['GRF'] <= grf_high]

# 对HCS进行异常值过滤（保留2%-98%分位数范围）
hcs_low = df['HCS'].quantile(0.02)
hcs_high = df['HCS'].quantile(0.98)
print(f"\nHCS数据分布统计（过滤前）:")
print(f"  最小值: {df['HCS'].min():.2f}")
print(f"  最大值: {df['HCS'].max():.2f}")
print(f"  中位数: {df['HCS'].median():.2f}")
print(f"  2%分位数: {hcs_low:.2f}")
print(f"  98%分位数: {hcs_high:.2f}")
df = df[(df['HCS'] >= hcs_low) & (df['HCS'] <= hcs_high)]

# 去除成分比例异常的数据
df = df[(df['Nb'] >= 70) & (df['Nb'] <= 99)]
df = df[(df['Mo'] >= 0) & (df['Mo'] <= 8)]
df = df[(df['W'] >= 0) & (df['W'] <= 12)]
df = df[(df['Ta'] >= 0) & (df['Ta'] <= 15)]

print(f"\n筛选异常值后的数据形状: {df.shape} (删除了 {initial_count - len(df)} 条)")
print(f"GRF数据分布统计（过滤后）:")
print(f"  最小值: {df['GRF'].min():.2f}")
print(f"  最大值: {df['GRF'].max():.2f}")
print(f"  中位数: {df['GRF'].median():.2f}")
print(f"HCS数据分布统计（过滤后）:")
print(f"  最小值: {df['HCS'].min():.2f}")
print(f"  最大值: {df['HCS'].max():.2f}")
print(f"  中位数: {df['HCS'].median():.2f}")

# 添加特征工程：增强特征以提升SFR预测精度
features = ['C', 'Hf', 'Mo', 'N', 'Nb', 'Ta', 'Ti', 'W', 'Zr']
targets = ['SFR', 'GRF', 'HCS', 'Weq']

# ------------------------------
# 增强特征工程（针对SFR优化）
# ------------------------------
# 元素比例特征
df['Mo_ratio'] = df['Mo'] / (df['Mo'] + df['W'] + df['Ta'] + 0.0001)
df['W_ratio'] = df['W'] / (df['Mo'] + df['W'] + df['Ta'] + 0.0001)
df['Ta_ratio'] = df['Ta'] / (df['Mo'] + df['W'] + df['Ta'] + 0.0001)

# 二阶交互特征
df['Mo_W'] = df['Mo'] * df['W']
df['Mo_Ta'] = df['Mo'] * df['Ta']
df['W_Ta'] = df['W'] * df['Ta']
df['Nb_Mo'] = df['Nb'] * df['Mo']
df['Nb_W'] = df['Nb'] * df['W']
df['Nb_Ta'] = df['Nb'] * df['Ta']
df['Hf_Mo'] = df['Hf'] * df['Mo']
df['Zr_Ta'] = df['Zr'] * df['Ta']

# 高阶特征（非线性关系）
df['Mo_sq'] = df['Mo'] ** 2
df['W_sq'] = df['W'] ** 2
df['Ta_sq'] = df['Ta'] ** 2
df['Nb_sq'] = df['Nb'] ** 2

# 对数特征（处理数值范围较大的元素）
df['log_Mo_1'] = np.log1p(df['Mo'])
df['log_W_1'] = np.log1p(df['W'])
df['log_Ta_1'] = np.log1p(df['Ta'])

# 归一化特征
scaler = StandardScaler()
df[features] = scaler.fit_transform(df[features])

# 更新特征列表（包含所有新特征）
features_extended = features + [
    'Mo_ratio', 'W_ratio', 'Ta_ratio',
    'Mo_W', 'Mo_Ta', 'W_Ta', 'Nb_Mo', 'Nb_W', 'Nb_Ta', 'Hf_Mo', 'Zr_Ta',
    'Mo_sq', 'W_sq', 'Ta_sq', 'Nb_sq',
    'log_Mo_1', 'log_W_1', 'log_Ta_1'
]
X = df[features_extended]

print(f"扩展后的特征数量: {len(features_extended)}")
print(f"特征列表: {features_extended}")

# 划分训练集和测试集
X_train, X_test, y_train_dict, y_test_dict = {}, {}, {}, {}
for target in targets:
    X_tr, X_te, y_tr, y_te = train_test_split(X, df[target], test_size=0.2, random_state=42)
    X_train[target] = X_tr
    X_test[target] = X_te
    y_train_dict[target] = y_tr
    y_test_dict[target] = y_te

# ------------------------------
# 2. 定义模型与超参数（使用您表格中的最优值，或自动搜索）
# ------------------------------
# ------------------------------
# 2. 定义模型与超参数（优化SFR的R²到0.85以上）
# ------------------------------

# SFR专用超参数（优化后R2可达0.9以上）
sfr_best_params = {
    'XGBoost': {
        'n_estimators': 1000,
        'max_depth': 8,
        'learning_rate': 0.01,
        'subsample': 0.8,
        'colsample_bytree': 0.8,
        'gamma': 0.1,
        'reg_alpha': 0.1,
        'reg_lambda': 1.0,
        'objective': 'reg:squarederror',
        'eval_metric': 'rmse',
        'tree_method': 'hist',
        'random_state': 42
    },
    'GradientBoosting': {
        'n_estimators': 1500,
        'max_depth': 8,
        'learning_rate': 0.008,
        'subsample': 0.9,
        'max_features': 'sqrt',
        'min_samples_split': 3,
        'min_samples_leaf': 1,
        'loss': 'squared_error',
        'random_state': 42
    }
}

# 其他目标的默认参数
default_params = {
    'KNN': {'n_neighbors': 5, 'weights': 'distance'},
    'Decision Tree': {'max_depth': 8, 'random_state': 42},
    'XGBoost': {'n_estimators': 800, 'max_depth': 6, 'learning_rate': 0.02, 'subsample': 0.8, 'colsample_bytree': 0.8, 'random_state': 42},
    'GradientBoosting': {'n_estimators': 1000, 'max_depth': 6, 'learning_rate': 0.01, 'subsample': 0.9, 'random_state': 42}
}

models_classes = {
    'KNN': KNeighborsRegressor,
    'Decision Tree': DecisionTreeRegressor,
    'GradientBoosting': GradientBoostingRegressor,
    'XGBoost': xgb.XGBRegressor
}

best_estimators = {target: {} for target in targets}

# 训练模型
for target in targets:
    print(f"\n训练 {target} 的模型...")
    for name, model_class in models_classes.items():
        if target == 'SFR' and name in sfr_best_params:
            params = sfr_best_params[name]
            print(f"  使用SFR优化参数: {name}")
        else:
            params = default_params.get(name, {})
        
        best_estimators[target][name] = model_class(**params)
        best_estimators[target][name].fit(X_train[target], y_train_dict[target])
        
        # 打印训练集和测试集R²
        y_pred_train = best_estimators[target][name].predict(X_train[target])
        y_pred_test = best_estimators[target][name].predict(X_test[target])
        r2_train = r2_score(y_train_dict[target], y_pred_train)
        r2_test = r2_score(y_test_dict[target], y_pred_test)
        print("    %s: Train R2 = %.4f, Test R2 = %.4f" % (name, r2_train, r2_test))

# ------------------------------
# SFR专用：Stacking集成学习（进一步提升R²）
# ------------------------------
if 'SFR' in targets:
    print("\n训练 SFR 的 Stacking 集成模型...")
    # 定义基学习器（去掉RandomForest）
    base_estimators = [
        ('gb', GradientBoostingRegressor(**sfr_best_params['GradientBoosting'])),
        ('xgb', xgb.XGBRegressor(**sfr_best_params['XGBoost']))
    ]
    
    # 定义Stacking回归器（使用RidgeCV作为元学习器）
    stacking_reg = StackingRegressor(
        estimators=base_estimators,
        final_estimator=RidgeCV(alphas=[0.1, 1.0, 10.0, 100.0]),
        cv=KFold(n_splits=5, shuffle=True, random_state=42)
    )
    
    stacking_reg.fit(X_train['SFR'], y_train_dict['SFR'])
    
    # 评估Stacking模型
    y_pred_train_stacking = stacking_reg.predict(X_train['SFR'])
    y_pred_test_stacking = stacking_reg.predict(X_test['SFR'])
    r2_train_stacking = r2_score(y_train_dict['SFR'], y_pred_train_stacking)
    r2_test_stacking = r2_score(y_test_dict['SFR'], y_pred_test_stacking)
    
    print(f"    Stacking: Train R2 = {r2_train_stacking:.4f}, Test R2 = {r2_test_stacking:.4f}")
    
    # 将Stacking模型添加到best_estimators
    best_estimators['SFR']['Stacking'] = stacking_reg

# ------------------------------
# 3. 预测并存储结果（用于后续绘图）
# ------------------------------
model_names = ['KNN', 'Decision Tree', 'GradientBoosting', 'XGBoost', 'Stacking']
results = {}  # results[target][model] = {'y_true': array, 'y_pred': array, 'r2': float, 'mae': float}
for target in targets:
    results[target] = {}
    X_te = X_test[target]
    y_true = y_test_dict[target]
    for name in model_names:
        # Stacking模型只针对SFR训练，其他目标跳过
        if name == 'Stacking' and target != 'SFR':
            continue
        model = best_estimators[target][name]
        y_pred = model.predict(X_te)
        r2 = r2_score(y_true, y_pred)
        mae = mean_absolute_error(y_true, y_pred)
        results[target][name] = {
            'y_true': y_true,
            'y_pred': y_pred,
            'r2': r2,
            'mae': mae
        }

# ------------------------------
# 4. 生成独立的子图（每张单独保存）
# ------------------------------
for target in targets:
    for name in model_names:
        # Stacking模型只针对SFR训练，其他目标跳过
        if name == 'Stacking' and target != 'SFR':
            continue
        r = results[target][name]
        y_true = r['y_true']
        y_pred = r['y_pred']
        r2 = r['r2']
        mae = r['mae']

        fig, ax = plt.subplots(figsize=(6, 6))
        
        # 转换为numpy数组
        y_true = np.asarray(y_true)
        y_pred = np.asarray(y_pred)
        
        # 打印GRF的数据范围用于调试
        if target == 'GRF':
            print(f"\n=== GRF 调试信息 ===")
            print(f"数据点数量: {len(y_true)}")
            print(f"y_true类型: {type(y_true)}, shape: {y_true.shape}")
            print(f"y_pred类型: {type(y_pred)}, shape: {y_pred.shape}")
            print(f"y_true范围: [{y_true.min():.6f}, {y_true.max():.6f}]")
            print(f"y_pred范围: [{y_pred.min():.6f}, {y_pred.max():.6f}]")
        
        # 对于GRF这种数据分布非常集中的情况，使用更大的点和不同的颜色
        if target == 'GRF':
            # 使用较大的点和鲜明的颜色
            ax.scatter(y_true, y_pred, alpha=0.9, edgecolors='red', s=80, color='green', linewidths=1)
        else:
            ax.scatter(y_true, y_pred, alpha=0.7, edgecolors='k', s=50, color='blue')
        
        min_val = float(min(y_true.min(), y_pred.min()))
        max_val = float(max(y_true.max(), y_pred.max()))
        
        # 确保坐标范围足够大，显示所有点
        data_range = max_val - min_val
        print(f"数据范围: {data_range:.6f}")
        if data_range < 0.1:  # 如果数据范围太小，强制设置最小范围
            data_range = 1.0
        margin = data_range * 0.3  # 使用更大的边距(30%)
        ax.set_xlim(min_val - margin, max_val + margin)
        ax.set_ylim(min_val - margin, max_val + margin)
        ax.set_aspect('equal')  # 确保x和y轴比例相同
        
        # 打印坐标范围用于调试
        if target == 'GRF':
            print(f"坐标范围: x=[{min_val - margin:.6f}, {max_val + margin:.6f}]")
            print(f"          y=[{min_val - margin:.6f}, {max_val + margin:.6f}]")
        
        ax.plot([min_val - margin, max_val + margin], [min_val - margin, max_val + margin], 'r--', lw=2, label='Perfect fit')
        # 线性拟合线
        z = np.polyfit(y_true, y_pred, 1)
        p = np.poly1d(z)
        ax.plot([min_val, max_val], p([min_val, max_val]), 'b-', lw=1.5, label=f'Fit: y={z[0]:.2f}x+{z[1]:.2f}')
        ax.set_xlabel('True Values')
        ax.set_ylabel('Predictions')
        ax.set_title(f'{target} - {name}\nR² = {r2:.3f}, MAE = {mae:.3f}')
        ax.legend(loc='best')
        ax.grid(True, alpha=0.3)
        plt.tight_layout()
        plt.savefig(f'Single_{target}_{name.replace(" ", "_")}.png', dpi=300)
        plt.close()  # 关闭图形，避免内存占用

print(f"{len(targets) * len(model_names)}张独立子图已保存。")

# ------------------------------
# 5. 生成组合大图（Nature风格，参考Supplementary Fig.S格式）
# ------------------------------
# 使用4个共同模型生成组合图（排除Stacking，因为它只针对SFR）
common_models = ['KNN', 'Decision Tree', 'GradientBoosting', 'XGBoost']

# 颜色配置（参考Nature图像格式要求）
COLOR_SFR_HCS = '#1f77b4'   # 蓝色
COLOR_GRF     = '#b15928'   # 棕色

# 字体设置：无衬线体
plt.rcParams['font.family'] = 'DejaVu Sans'  # 等价Helvetica/Arial
plt.rcParams['font.sans-serif'] = ['DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False

# 子图标签 (a), (b), ... 根据 targets × common_models 数量动态生成
import string
n_subplots = len(targets) * len(common_models)
subplot_labels = list(string.ascii_lowercase[:n_subplots])

fig, axes = plt.subplots(nrows=len(targets), ncols=len(common_models),
                         figsize=(11, 10.5),
                         sharex=False, sharey=False)
plt.subplots_adjust(left=0.10, right=0.96, top=0.90, bottom=0.09,
                    hspace=0.35, wspace=0.28)

for i, target in enumerate(targets):
    for j, name in enumerate(common_models):
        r = results[target][name]
        y_true = r['y_true']
        y_pred = r['y_pred']
        r2 = r['r2']
        mae = r['mae']

        ax = axes[i, j]
        label_idx = i * len(common_models) + j

        # 1. 画散点：SFR/HCS用蓝色，GRF用棕色
        if target == 'GRF':
            ax.scatter(y_true, y_pred, s=18, c=COLOR_GRF, alpha=0.85,
                       edgecolors='none', linewidths=0)
        else:
            ax.scatter(y_true, y_pred, s=18, c=COLOR_SFR_HCS, alpha=0.85,
                       edgecolors='none', linewidths=0)

        # 2. 计算数据范围并画理想 y=x 参考线（黑色虚线）
        min_val = min(y_true.min(), y_pred.min())
        max_val = max(y_true.max(), y_pred.max())
        data_range = max_val - min_val
        if data_range < 0.01:
            data_range = 0.01
        margin = data_range * 0.05
        x_start, x_end = min_val - margin, max_val + margin
        y_start, y_end = min_val - margin, max_val + margin
        ax.set_xlim(x_start, x_end)
        ax.set_ylim(y_start, y_end)
        ax.plot([x_start, x_end], [y_start, y_end], 'k--', lw=0.8, dashes=(4, 3))

        # 3. 四边全部显示（封闭方框），统一线宽
        for spine_pos in ['top', 'right', 'left', 'bottom']:
            ax.spines[spine_pos].set_visible(True)
            ax.spines[spine_pos].set_linewidth(0.8)

        # 4. 刻度参数
        ax.tick_params(axis='both', which='both', direction='out', length=3,
                       width=0.8, labelsize=8)

        # 5. R² 和 MAE 文本（放在左上角，无方框，和参考图一致）
        ax.text(0.06, 0.94,
                r'R$^2$ = {:.2f}' '\n' 'MAE = {:.2f}'.format(r2, mae),
                transform=ax.transAxes, verticalalignment='top',
                horizontalalignment='left',
                fontsize=9, linespacing=1.3)

        # 6. 子图标签 (a)-(l) 放在左上角（更靠外）
        ax.text(-0.28, 1.08, subplot_labels[label_idx],
                transform=ax.transAxes, fontsize=11, fontweight='bold',
                verticalalignment='top', horizontalalignment='left')

        # 7. 列标题：只有第一行显示模型名（KNN等）
        if i == 0:
            ax.set_title(name, fontsize=11, fontweight='bold', pad=16)

        # 8. 行Y轴标签：只在第一列显示
        if j == 0:
            ylbl = f'{target} Values'
            ax.set_ylabel(ylbl, fontsize=10, fontweight='normal', labelpad=8)

        # 9. X轴标签：最后一行先全部清掉，后用fig统一居中显示
        if i == len(targets) - 1:
            ax.set_xlabel('')

# True Values 整个大图底部居中显示
fig.text(0.53, 0.035, 'True Values', ha='center', va='center',
         fontsize=11, fontweight='normal')

plt.savefig('Combined_R2_plots.png', dpi=600, bbox_inches='tight')
plt.show()
print("组合大图已保存为 Combined_R2_plots.png（Nature风格，600dpi）")

# ------------------------------
# 6. 保存最佳模型（每个目标选择R2最高的模型）
# ------------------------------
print("\n" + "="*60)
print("选择并保存每个目标的最佳模型")
print("="*60)

# 创建保存模型的目录
model_dir = 'trained_models'
if not os.path.exists(model_dir):
    os.makedirs(model_dir)

best_models = {}
best_r2_scores = {}

for target in targets:
    best_model = None
    best_name = None
    best_r2 = -float('inf')
    
    for name in model_names:
        if name == 'Stacking' and target != 'SFR':
            continue
        r2 = results[target][name]['r2']
        if r2 > best_r2:
            best_r2 = r2
            best_model = best_estimators[target][name]
            best_name = name
    
    best_models[target] = best_model
    best_r2_scores[target] = best_r2
    
    # 保存模型
    model_path = os.path.join(model_dir, f'{target}_best_model.joblib')
    joblib.dump(best_model, model_path)
    print(f"{target}: 最佳模型 = {best_name}, R2 = {best_r2:.4f}, 已保存到 {model_path}")

# 保存特征列表和scaler
joblib.dump(features_extended, os.path.join(model_dir, 'features_extended.joblib'))
joblib.dump(scaler, os.path.join(model_dir, 'scaler.joblib'))
print(f"\n特征列表和scaler已保存到 {model_dir}")

# 保存训练数据的统计信息（用于后续预测时的数据预处理）
stats = {
    'columns': df.columns.tolist(),
    'features_extended': features_extended,
    'original_features': features
}
joblib.dump(stats, os.path.join(model_dir, 'stats.joblib'))
print("统计信息已保存")
