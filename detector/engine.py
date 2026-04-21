import pandas as pd
import numpy as np
import joblib
import os

class DDoSDetector:
    def __init__(self, model_dir='models/'):
        try:
            self.scaler_binary = joblib.load(os.path.join(model_dir, 'scaler_binary.pkl'))
            self.model_binary = joblib.load(os.path.join(model_dir, 'lgbm_binary_model.pkl'))
            self.scaler_multi = joblib.load(os.path.join(model_dir, 'scaler_multi.pkl'))
            self.model_multi = joblib.load(os.path.join(model_dir, 'lgbm_multi_model.pkl'))
            print("✅ 双模型引擎加载成功！")
        except FileNotFoundError as e:
            print(f"❌ 找不到模型文件: {e}")
            exit(1)
            
        self.label_map_multi = {0: 'Syn', 1: 'UDP-Flood', 2: 'UDP-Amplification'}
        self.CONFIRM_THRESHOLD = 0.75
        self.SUSPECT_THRESHOLD = 0.55
        
        self.final_feature_names = [
            'flow duration', 'fwd packets length total', 'flow bytes/s', 
            'fwd_pkt_size_avg', 'pkt_size_avg', 'fwd_bwd_byte_ratio',
            'ratio_similar_flows', 'ratio_similar_bytes'
        ]

    def _process_nfdump_features(self, df):
        eps = 1e-6
        df = df.copy()
        
        # 强制类型转换与正则清洗，防止 nfdump 带单位(如 M/K)或特殊字符导致崩溃
        for col in ['td', 'ipkt', 'opkt', 'ibyt', 'obyt']:
            if col in df.columns:
                df[col] = pd.to_numeric(df[col].astype(str).str.replace(r'[^\d.]', '', regex=True), errors='coerce').fillna(0)
            else:
                df[col] = 0.0
        
        df['flow duration'] = df['td'] * 1000000.0  
        df['total fwd packets'] = df['ipkt']
        df['total backward packets'] = df['opkt']
        df['fwd packets length total'] = df['ibyt']
        df['bwd packets length total'] = df['obyt']
        
        if 'flg' in df.columns:
            df['ack flag count'] = df['flg'].apply(lambda x: 1 if 'A' in str(x) else 0)
        else:
            df['ack flag count'] = 0
            
        safe_sec = df['td'].apply(lambda x: max(x, 0.1))
        df['flow bytes/s'] = (df['fwd packets length total'] + df['bwd packets length total']) / safe_sec
        df['flow packets/s'] = (df['total fwd packets'] + df['total backward packets']) / safe_sec
        
        df['fwd_pkt_size_avg'] = df['fwd packets length total'] / (df['total fwd packets'] + eps)
        total_pkts = df['total fwd packets'] + df['total backward packets']
        total_bytes = df['fwd packets length total'] + df['bwd packets length total']
        df['pkt_size_avg'] = total_bytes / (total_pkts + eps)
        df['fwd_bwd_byte_ratio'] = df['fwd packets length total'] / (df['bwd packets length total'] + eps)
        
        df['dur_bin'] = pd.cut(df['flow duration'], bins=[-1, 1, 10, 100, 1000, 10000, np.inf], labels=False).fillna(-1)
        df['pkt_bin'] = pd.cut(df['total fwd packets'], bins=[-1, 1, 2, 5, 10, 50, np.inf], labels=False).fillna(-1)
        df['batch_id'] = 0
        
        batch_total_flows = df.groupby('batch_id')['dur_bin'].transform('count')
        batch_total_bytes = df.groupby('batch_id')['fwd packets length total'].transform('sum')
        similar_flow_count = df.groupby(['batch_id', 'dur_bin', 'pkt_bin', 'ack flag count'])['dur_bin'].transform('count')
        similar_bytes_sum = df.groupby(['batch_id', 'dur_bin', 'pkt_bin'])['fwd packets length total'].transform('sum')
        
        df['ratio_similar_flows'] = similar_flow_count / (batch_total_flows + eps)
        df['ratio_similar_bytes'] = similar_bytes_sum / (batch_total_bytes + eps)
        
        df.replace([np.inf, -np.inf], 0, inplace=True)
        df.fillna(0, inplace=True)
        for col in self.final_feature_names:
            if col not in df.columns: df[col] = 0
        return df[self.final_feature_names]

    def _process_cic_features(self, df):
        eps = 1e-6
        df = df.copy()
        df.columns = df.columns.str.strip().str.lower()
        if 'flow bytes/s' not in df.columns: df['flow bytes/s'] = (df['fwd packets length total'] + df['bwd packets length total']) / (df['flow duration'] + eps)
        if 'flow packets/s' not in df.columns: df['flow packets/s'] = (df['total fwd packets'] + df['total backward packets']) / (df['flow duration'] + eps)
        if 'ack flag count' not in df.columns: df['ack flag count'] = 0
        
        df['fwd_pkt_size_avg'] = df['fwd packets length total'] / (df['total fwd packets'] + eps)
        total_pkts = df['total fwd packets'] + df['total backward packets']
        total_bytes = df['fwd packets length total'] + df['bwd packets length total']
        df['pkt_size_avg'] = total_bytes / (total_pkts + eps)
        df['fwd_bwd_byte_ratio'] = df['fwd packets length total'] / (df['bwd packets length total'] + eps)
        
        df['dur_bin'] = pd.cut(df['flow duration'], bins=[-1, 1, 10, 100, 1000, 10000, np.inf], labels=False).fillna(-1)
        df['pkt_bin'] = pd.cut(df['total fwd packets'], bins=[-1, 1, 2, 5, 10, 50, np.inf], labels=False).fillna(-1)
        df['batch_id'] = 0
        
        batch_total_flows = df.groupby('batch_id')['dur_bin'].transform('count')
        batch_total_bytes = df.groupby('batch_id')['fwd packets length total'].transform('sum')
        similar_flow_count = df.groupby(['batch_id', 'dur_bin', 'pkt_bin', 'ack flag count'])['dur_bin'].transform('count')
        similar_bytes_sum = df.groupby(['batch_id', 'dur_bin', 'pkt_bin'])['fwd packets length total'].transform('sum')
        
        df['ratio_similar_flows'] = similar_flow_count / (batch_total_flows + eps)
        df['ratio_similar_bytes'] = similar_bytes_sum / (batch_total_bytes + eps)
        
        df.replace([np.inf, -np.inf], 0, inplace=True)
        df.fillna(0, inplace=True)
        df.drop(columns=['dur_bin', 'pkt_bin', 'batch_id'], inplace=True, errors='ignore')
        
        for col in self.final_feature_names:
            if col not in df.columns: df[col] = 0
        return df[self.final_feature_names]

    def predict(self, df, data_type='nfdump'):
        original_df = df.copy()
        
        if data_type == 'nfdump':
            # 🚨 终极防线 1：物理销毁无效行 (nfdump 的尾部 Summary 废话行或空行直接丢弃)
            original_df = original_df.dropna(subset=['td', 'ipkt', 'ibyt'])
            if original_df.empty: 
                return pd.DataFrame()

            # 🚨 终极防线 2：强制类型转换与正则清洗
            for col in ['td', 'ipkt', 'opkt', 'ibyt', 'obyt']:
                if col in original_df.columns:
                    original_df[col] = pd.to_numeric(original_df[col].astype(str).str.replace(r'[^\d.]', '', regex=True), errors='coerce').fillna(0)
                else:
                    original_df[col] = 0.0
            
            # 终极物理拦截：包数<3 或 字节<100，绝对不是洪水，直接放行
            total_pkts = original_df['ipkt'] + original_df['opkt']
            total_bytes = original_df['ibyt'] + original_df['obyt']
            
            is_physically_benign = (total_pkts < 3) | (total_bytes < 100)
            
            suspicious_df = original_df[~is_physically_benign].copy()
            benign_df = original_df[is_physically_benign].copy()
            
            benign_df['attack_type'] = 'Benign'; benign_df['is_attack'] = 0; benign_df['alert_level'] = 'Normal'; benign_df['confidence'] = 1.0
            
            if suspicious_df.empty: 
                return benign_df
                
            X_model = self._process_nfdump_features(suspicious_df)
        else:
            suspicious_df = original_df
            benign_df = pd.DataFrame()
            X_model = self._process_cic_features(suspicious_df)
            
        if suspicious_df.empty: return benign_df
        
        X_scaled_binary = pd.DataFrame(self.scaler_binary.transform(X_model), columns=self.final_feature_names)
        binary_attack_prob = self.model_binary.predict_proba(X_scaled_binary)[:, 1]
        
        confirmed_attack_idx = np.where(binary_attack_prob >= self.CONFIRM_THRESHOLD)[0]
        suspected_idx = np.where((binary_attack_prob >= self.SUSPECT_THRESHOLD) & (binary_attack_prob < self.CONFIRM_THRESHOLD))[0]
        benign_idx = np.where(binary_attack_prob < self.SUSPECT_THRESHOLD)[0]
        
        results = [None] * len(binary_attack_prob)
        for i in benign_idx: results[i] = {'attack_type': 'Benign', 'is_attack': 0, 'alert_level': 'Normal', 'confidence': round(1 - binary_attack_prob[i], 4)}
        for i in suspected_idx: results[i] = {'attack_type': 'Suspected', 'is_attack': 0, 'alert_level': 'Suspected', 'confidence': round(binary_attack_prob[i], 4)}
        
        if len(confirmed_attack_idx) > 0:
            X_confirmed = X_model.iloc[confirmed_attack_idx]
            X_scaled_multi = pd.DataFrame(self.scaler_multi.transform(X_confirmed), columns=self.final_feature_names)
            multi_preds = self.model_multi.predict(X_scaled_multi)
            multi_probs = self.model_multi.predict_proba(X_scaled_multi)
            
            for j, idx in enumerate(confirmed_attack_idx):
                max_multi_idx = multi_preds[j]; max_multi_prob = multi_probs[j][max_multi_idx]
                attack_name = self.label_map_multi[max_multi_idx]
                if max_multi_prob > 0.6:
                    results[idx] = {'attack_type': attack_name, 'is_attack': 1, 'alert_level': 'Confirmed', 'confidence': round(max_multi_prob, 4)}
                else:
                    results[idx] = {'attack_type': 'Suspected', 'is_attack': 0, 'alert_level': 'Suspected', 'confidence': round(max_multi_prob, 4)}
                    
        result_df = pd.DataFrame(results)
        suspicious_df = suspicious_df.reset_index(drop=True)
        suspicious_df = pd.concat([suspicious_df, result_df], axis=1)
        return pd.concat([benign_df, suspicious_df], ignore_index=True)
