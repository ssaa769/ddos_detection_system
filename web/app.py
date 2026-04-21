from flask import Flask, render_template, request, jsonify
import pandas as pd
import numpy as np
import os, glob, subprocess, threading, time, sqlite3, sys
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from detector.engine import DDoSDetector

app = Flask(__name__)
detector = DDoSDetector(model_dir='../models/')
DB_NAME = "ddos_monitor.db"

MONITOR_STATE = {"status": "INIT", "last_check": 0} 

def init_db():
    conn = sqlite3.connect(DB_NAME)
    conn.execute('''CREATE TABLE IF NOT EXISTS alerts
                 (id INTEGER PRIMARY KEY AUTOINCREMENT, src_ip TEXT, dst_ip TEXT, protocol TEXT, bytes INTEGER,
                 attack_type TEXT, alert_level TEXT, confidence REAL, timestamp DATETIME DEFAULT CURRENT_TIMESTAMP)''')
    conn.commit(); conn.close()

def insert_alerts(alerts_list):
    if not alerts_list: return
    conn = sqlite3.connect(DB_NAME)
    conn.executemany('INSERT INTO alerts (src_ip, dst_ip, protocol, bytes, attack_type, alert_level, confidence) VALUES (?, ?, ?, ?, ?, ?, ?)', alerts_list)
    conn.commit(); conn.close()

# 🚨 核心修复：真正加上了 minutes=5 的时间窗口限制！
def get_recent_alerts(limit=50, minutes=5):
    conn = sqlite3.connect(DB_NAME)
    sql = f"SELECT src_ip, dst_ip, protocol, bytes, attack_type, alert_level, confidence, strftime('%H:%M:%S', timestamp) FROM alerts WHERE timestamp >= datetime('now', '-{minutes} minutes') ORDER BY id DESC LIMIT {limit}"
    rows = conn.execute(sql).fetchall()
    conn.close()
    return [{'src': r[0], 'dst': r[1], 'proto': r[2], 'bytes': r[3], 'type': r[4], 'level': r[5], 'confidence': r[6], 'time': r[7]} for r in rows]

def get_stats(minutes=10):
    conn = sqlite3.connect(DB_NAME)
    rows = conn.execute(f"SELECT attack_type, COUNT(*) FROM alerts WHERE timestamp >= datetime('now', '-{minutes} minutes') GROUP BY attack_type").fetchall()
    conn.close()
    stats = {'Benign': 0, 'Syn': 0, 'UDP-Flood': 0, 'UDP-Amplification': 0, 'Suspected': 0}
    for r in rows:
        if r[0] in stats: stats[r[0]] = r[1]
    return stats

def capture_and_detect_loop():
    global MONITOR_STATE
    NF_DIR = "/tmp/nf_data"
    while True:
        try:
            files = glob.glob(f"{NF_DIR}/**/nfcapd.*", recursive=True)
            history_files = [f for f in files if '.pid' not in f and '.current' not in f]
        except Exception as e:
            time.sleep(15); continue
            
        for file_path in history_files:
            try:
                result = subprocess.run(f"nfdump -r {file_path} -o csv", shell=True, capture_output=True, text=True, timeout=30)
                if result.returncode != 0: os.remove(file_path); continue
                
                if result.stdout and len(result.stdout.strip().split('\n')) > 1:
                    from io import StringIO
                    df = pd.read_csv(StringIO(result.stdout), skipfooter=3, engine='python')
                    df.columns = df.columns.str.strip().str.lower()
                    if not df.empty:
                        print(f"📊 解析到 {len(df)} 条 NetFlow 流量，送入引擎检测...")
                        detected_df = detector.predict(df, data_type='nfdump')
                        alerts = detected_df[detected_df['alert_level'].isin(['Confirmed', 'Suspected'])]
                        
                        if not alerts.empty:
                            print(f"🚨 发现 {len(alerts)} 条威胁告警！写入数据库...")
                            db_records = [(row.get('sa', 'N/A'), row.get('da', 'N/A'), row.get('pr', 'N/A'), row.get('ibyt', 0), row['attack_type'], row['alert_level'], row['confidence']) for _, row in alerts.iterrows()]
                            insert_alerts(db_records)
                            MONITOR_STATE["status"] = "ALERT"
                            MONITOR_STATE["last_check"] = time.time()
                        else:
                            print("✅ 本批次流量安全。")
                            MONITOR_STATE["status"] = "SAFE"
                            MONITOR_STATE["last_check"] = time.time()
                    else:
                        MONITOR_STATE["status"] = "SAFE" 
                else:
                    MONITOR_STATE["status"] = "SAFE"
                    
                os.remove(file_path)
            except Exception as e:
                print(f"⚠️ 处理文件出错: {e}")
                try: os.remove(file_path)
                except: pass
        time.sleep(15)

@app.route('/')
def index(): return render_template('index.html')

@app.route('/api/dashboard_data')
def api_dashboard_data(): 
    return jsonify({
        "monitor_status": MONITOR_STATE["status"], 
        "attacks": get_recent_alerts(50, 5), # 🚨 严格限制只拉取5分钟内数据
        "stats": get_stats(10)
    })

@app.route('/api/upload_csv', methods=['POST'])
def api_upload_csv():
    try:
        df = pd.read_csv(request.files['file'])
        result_df = detector.predict(df, data_type='cic')
        offline_stats = result_df['attack_type'].value_counts().to_dict()
        offline_attacks = []
        for _, row in result_df[result_df['is_attack'] == 1].head(50).iterrows():
            offline_attacks.append({
                'src': row.get('source ip', row.get('src ip', row.get('sa', 'N/A'))), 
                'dst': row.get('destination ip', row.get('dst ip', row.get('da', 'N/A'))),
                'proto': row.get('protocol', row.get('pr', 'N/A')), 
                'bytes': row.get('fwd packets length total', row.get('ibyt', 0)),
                'type': row['attack_type'], 'level': row['alert_level'], 'confidence': row['confidence'], 'time': 'Offline'
            })
        return jsonify({"total": len(result_df), "stats": offline_stats, "attacks": offline_attacks})
    except Exception as e:
        return jsonify({"error": str(e)}), 500

if __name__ == '__main__':
    init_db()
    threading.Thread(target=capture_and_detect_loop, daemon=True).start()
    print("✅ 后台流量采集与检测线程已启动！")
    app.run(host='0.0.0.0', port=5000, debug=False)
