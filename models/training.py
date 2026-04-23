import pandas as pd
import numpy as np
import warnings
import os
import joblib
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import MinMaxScaler
from lightgbm import LGBMClassifier
from sklearn.metrics import classification_report

warnings.filterwarnings('ignore')
plt.rcParams['font.sans-serif'] = ['SimHei']
plt.rcParams['axes.unicode_minus'] = False


def filter_cic_features(cic_csv_path):
    usable_features = [
        'Protocol', 'Flow Duration', 'Total Fwd Packets', 'Total Backward Packets',
        'Fwd Packets Length Total', 'Bwd Packets Length Total',
        'Flow Bytes/s', 'Flow Packets/s', 'ACK Flag Count', 'Packet Length Mean',
        'Label'
    ]
    df = pd.read_csv(cic_csv_path, encoding='utf-8')
    df.columns = df.columns.str.strip().str.lower()
    usable_features_lower = [f.lower() for f in usable_features]
    existing_features = [f for f in usable_features_lower if f in df.columns]
    df_filtered = df[existing_features].copy()

    def standardize_label(label):
        if label == 'Benign':
            return 0
        elif label == 'Syn':
            return 1
        elif label in ['UDP', 'UDPLag']:
            return 2
        elif label in ['Portmap', 'MSSQL', 'LDAP', 'NetBIOS']:
            return 3
        else:
            return 404

    df_filtered['label'] = df_filtered['label'].apply(standardize_label)
    df_filtered = df_filtered[df_filtered['label'] != 404].copy()
    print(f"字段裁剪完成！数据集形状：{df_filtered.shape}")
    return df_filtered


def derive_features(df, is_batch=False):
    eps = 1e-6
    df = df.copy()
    df['fwd_pkt_size_avg'] = df['fwd packets length total'] / (df['total fwd packets'] + eps)
    total_pkts = df['total fwd packets'] + df['total backward packets']
    total_bytes = df['fwd packets length total'] + df['bwd packets length total']
    df['pkt_size_avg'] = total_bytes / (total_pkts + eps)
    df['fwd_bwd_byte_ratio'] = df['fwd packets length total'] / (df['bwd packets length total'] + eps)

    df['dur_bin'] = pd.cut(df['flow duration'], bins=[-1, 1, 10, 100, 1000, 10000, np.inf], labels=False).fillna(-1)
    df['pkt_bin'] = pd.cut(df['total fwd packets'], bins=[-1, 1, 2, 5, 10, 50, np.inf], labels=False).fillna(-1)
    if not is_batch:
        df['batch_id'] = df.index // 1000
    else:
        df['batch_id'] = 0

    batch_total_flows = df.groupby('batch_id')['dur_bin'].transform('count')
    batch_total_bytes = df.groupby('batch_id')['fwd packets length total'].transform('sum')
    similar_flow_count = df.groupby(['batch_id', 'dur_bin', 'pkt_bin', 'ack flag count'])['dur_bin'].transform('count')
    similar_bytes_sum = df.groupby(['batch_id', 'dur_bin', 'pkt_bin'])['fwd packets length total'].transform('sum')

    df['ratio_similar_flows'] = similar_flow_count / (batch_total_flows + eps)
    df['ratio_similar_bytes'] = similar_bytes_sum / (batch_total_bytes + eps)

    df.drop(columns=['dur_bin', 'pkt_bin', 'batch_id'], inplace=True, errors='ignore')
    df.replace([np.inf, -np.inf], 0, inplace=True)
    df.fillna(0, inplace=True)
    return df


def select_final_features(df):
    final_features = [
        'flow duration', 'fwd packets length total', 'flow bytes/s',
        'fwd_pkt_size_avg', 'pkt_size_avg', 'fwd_bwd_byte_ratio',
        'ratio_similar_flows', 'ratio_similar_bytes'
    ]
    for col in final_features:
        if col not in df.columns: df[col] = 0
    return df[final_features]


def build_datasets(df_filtered):
    df_processed = derive_features(df_filtered, is_batch=False)
    X = select_final_features(df_processed)
    y_multi = df_filtered['label']
    y_binary = (y_multi > 0).astype(int)
    return X, y_binary, y_multi


def plot_and_save_importance(model, feature_names, model_name):
    importances = model.feature_importances_
    indices = np.argsort(importances)[::-1]
    print(f"\n===== {model_name} 特征重要度排名 =====")
    for f in range(len(feature_names)):
        print(f"{f + 1}. {feature_names[indices[f]]} ({importances[indices[f]]:.4f})")
    plt.figure(figsize=(10, 6))
    plt.title(f"{model_name} 特征重要度")
    plt.bar(range(len(feature_names)), importances[indices], align="center")
    plt.xticks(range(len(feature_names)), [feature_names[i] for i in indices], rotation=45)
    plt.tight_layout()
    if not os.path.exists('figures'): os.makedirs('figures')
    plt.savefig(f'figures/{model_name}_importance.png')
    plt.close()


def train_dual_models(X, y_binary, y_multi):
    if not os.path.exists('models'): os.makedirs('models')
    feature_names = X.columns.tolist()

    print("\n>>> 开始训练二分类模型")
    X_train_b, X_val_b, y_train_b, y_val_b = train_test_split(X, y_binary, test_size=0.2, random_state=42,
                                                              stratify=y_binary)
    scaler_binary = MinMaxScaler()
    X_train_b_scaled = pd.DataFrame(scaler_binary.fit_transform(X_train_b), columns=feature_names)
    X_val_b_scaled = pd.DataFrame(scaler_binary.transform(X_val_b), columns=feature_names)

    binary_model = LGBMClassifier(n_estimators=300, max_depth=15, is_unbalance=True, random_state=42, n_jobs=-1,
                                  verbose=-1)
    binary_model.fit(X_train_b_scaled, y_train_b)
    pred_b = binary_model.predict(X_val_b_scaled)
    print("\n===== 二分类 结果 =====")
    print(classification_report(y_val_b, pred_b, target_names=['Benign', 'Attack']))
    plot_and_save_importance(binary_model, feature_names, "LightGBM_Binary")

    print("\n>>> 开始训练多分类模型")
    X_attack = X[y_multi > 0]
    y_attack = y_multi[y_multi > 0]
    label_shift_map = {1: 0, 2: 1, 3: 2}
    y_attack_shifted = y_attack.map(label_shift_map)

    X_train_m, X_val_m, y_train_m, y_val_m = train_test_split(X_attack, y_attack_shifted, test_size=0.2,
                                                              random_state=42, stratify=y_attack_shifted)
    scaler_multi = MinMaxScaler()
    X_train_m_scaled = pd.DataFrame(scaler_multi.fit_transform(X_train_m), columns=feature_names)
    X_val_m_scaled = pd.DataFrame(scaler_multi.transform(X_val_m), columns=feature_names)

    multi_model = LGBMClassifier(n_estimators=300, max_depth=20, class_weight='balanced', random_state=42, n_jobs=-1,
                                 verbose=-1)
    multi_model.fit(X_train_m_scaled, y_train_m)
    LABEL_MAP_MULTI = ['Syn', 'UDP-Flood', 'UDP-Amplification']
    pred_m = multi_model.predict(X_val_m_scaled)
    print("\n===== 多分类 结果 =====")
    print(classification_report(y_val_m, pred_m, target_names=LABEL_MAP_MULTI))
    plot_and_save_importance(multi_model, feature_names, "LightGBM_Multi")

    joblib.dump(binary_model, 'models/lgbm_binary_model.pkl')
    joblib.dump(scaler_binary, 'models/scaler_binary.pkl')
    joblib.dump(multi_model, 'models/lgbm_multi_model.pkl')
    joblib.dump(scaler_multi, 'models/scaler_multi.pkl')
    print("\n✅ 双模型及归一化器已保存至 models/ 目录！")


if __name__ == "__main__":
    CIC_TRAIN_CSV = "mix_sample.csv"
    df_filtered = filter_cic_features(CIC_TRAIN_CSV)
    X, y_binary, y_multi = build_datasets(df_filtered)
    train_dual_models(X, y_binary, y_multi)