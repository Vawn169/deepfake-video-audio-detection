"""Phan A muc 2026-12-12: API audio v4 (GPU) cham file video goc cua 4.535 video val (dung danh sach combo_parity_gpu.csv).
  .venv/bin/python scripts/audio_val_scores.py [--limit N] -> reports/improve/audio_val_scores.csv (ghi dan, chay tiep duoc)"""
import argparse, os, sys, time
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); sys.path.insert(0, os.path.join(ROOT, 'src'))
IMP = os.path.join(ROOT, 'reports', 'improve')

if __name__ == '__main__':
    ap = argparse.ArgumentParser(); ap.add_argument('--limit', type=int, default=0); a = ap.parse_args()
    from audio_core import AudioEngineV4
    paths = pd.read_csv(os.path.join(IMP, 'combo_parity_gpu.csv')).path.tolist()
    dst = os.path.join(IMP, 'audio_val_scores_try.csv' if a.limit else 'audio_val_scores.csv')
    if a.limit:
        paths = paths[:a.limit] + paths[-a.limit:]
        if os.path.exists(dst):
            os.remove(dst)
    done = set(pd.read_csv(dst).path) if os.path.exists(dst) else set()
    todo = [p for p in paths if p not in done]; eng = AudioEngineV4('cuda'); buf, t0 = [], time.time()
    print(f'{len(todo)} video can cham ({len(done)} da xong)', flush=True)
    for k, p in enumerate(todo):
        try:
            j = eng.predict(p, os.path.splitext(p)[1].lower()); r = dict(path=p, a_status=j['status'], a_logit=j.get('logit'))
        except ValueError as e:   # ffprobe/ffmpeg khong doc duoc tieng -> nhu API tra 422; tinh la khong co tieng
            r = dict(path=p, a_status='unreadable', a_logit=None)
        buf.append(r)
        if len(buf) >= 200 or k + 1 == len(todo):
            pd.DataFrame(buf).to_csv(dst, mode='a', header=not os.path.exists(dst), index=False); buf = []
            print(f'  {k + 1}/{len(todo)}  {(k + 1) / (time.time() - t0):.1f} video/s', flush=True)
    d = pd.read_csv(dst); print(d.a_status.value_counts().to_dict())
