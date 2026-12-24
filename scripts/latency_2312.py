"""Do latency cau hinh API hien tai (V-B + M1 + M2, audio v2c, khop moi). Cung 22 video, cung thu tu, bo 2 warm-up nhu lan do 20/11
(reports/latency_docker_cpu_2011.csv). Khac 20/11: chay truc tiep bang uvicorn (khong Docker), CPU, ghim 4 loi (taskset), khong gioi han RAM.
Chi do thoi gian, khong in/khong luu diem.   .venv/bin/python scripts/latency_2312.py"""
import glob, os, signal, subprocess, sys, time
import numpy as np, pandas as pd
P = 8011; ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); os.chdir(ROOT)
fs = sorted(glob.glob('/mnt/d/datasets/socialdf/real/*.mp4')); rng = np.random.default_rng(0); fs = [fs[i] for i in rng.choice(len(fs), 22, replace=False)]
env = dict(os.environ, CUDA_VISIBLE_DEVICES='', HF_HUB_OFFLINE='1')
srv = subprocess.Popen(['taskset', '-c', '0-3', sys.executable, '-W', 'ignore', '-m', 'uvicorn', '--app-dir', 'src', 'api:app', '--host', '127.0.0.1', '--port', str(P)],
                       env=env, stdout=open('reports/latency_2312_server.log', 'w'), stderr=subprocess.STDOUT, start_new_session=True)
try:
    for _ in range(90):
        if subprocess.run(['curl', '-s', '-m', '2', '-o', '/dev/null', f'127.0.0.1:{P}/health']).returncode == 0: break
        time.sleep(2)
    else: sys.exit('API khong len')
    res = []
    for k, f in enumerate(fs):
        row = {}
        for ep, q in [('predict', '?heatmap=true'), ('predict_audio', ''), ('predict_sync', '')]:
            t = time.time(); r = subprocess.run(['curl', '-s', '-o', '/dev/null', '-w', '%{http_code}', '-F', f'file=@{f}', f'127.0.0.1:{P}/{ep}{q}'], capture_output=True, text=True)
            row[ep] = time.time() - t; row[ep + '_http'] = r.stdout
        if k >= 2: res.append(row)
    d = pd.DataFrame(res); d.to_csv('reports/latency_cpu_2312.csv', index=False); n = d[['predict', 'predict_audio', 'predict_sync']]
    print(n.describe().loc[['count', 'mean', '50%', 'max']].round(2).to_string()); print('p95', n.quantile(.95).round(2).to_dict())
    print({c: d[c].value_counts().to_dict() for c in d if c.endswith('_http')})
    print('RAM dinh (VmHWM):', [l.split()[1] for l in open(f'/proc/{srv.pid}/status') if l.startswith('VmHWM')], 'kB')
finally:
    os.killpg(srv.pid, signal.SIGTERM)
