"""Thu nghiem phu Gemini (docs/protocol.md muc 2026-12-18). Phan chay bang .venv (khong goi Gemini):
  manifest -> configs/gemini_pilot_manifest.csv (150 that + 11 gia Commons, ma trung tinh g000.., thu tu xao seed 42)
  api      -> phan hinh API khoa 2a7cb5d (combo_core) tren cac file do -> reports/improve/gemini_pilot_api.csv
  report   -> ghep voi reports/improve/gemini_pilot_gemini.csv -> reports/improve/gemini_pilot_ket_qua.json"""
import json, os, sys, time
import numpy as np, pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, 'src'))
MAN = os.path.join(ROOT, 'configs', 'gemini_pilot_manifest.csv')
IMP = os.path.join(ROOT, 'reports', 'improve')
R1 = '/mnt/d/realworld/R1'
CAI = '/mnt/d/datasets/commons_ai'
FAKE = ['c1', 'c2', 'c3', 'c4', 'c5', 'c6', 'c7', 'c8', 'fs1', 'fs2_after', 'caragiale']


def manifest():
    rows = [(os.path.join(R1, f), 0, 'R1') for f in sorted(os.listdir(R1)) if f.endswith('.mp4')]
    rows.append((os.path.join(CAI, 'fs2_raw.webm'), 0, 'commons_goc'))
    rows += [(os.path.join(CAI, f + '.webm'), 1, 'commons_ai') for f in FAKE]
    d = pd.DataFrame(rows, columns=['path', 'label', 'source']).sample(frac=1, random_state=42).reset_index(drop=True)
    d.insert(0, 'id', [f'g{i:03d}' for i in range(len(d))])
    assert d.path.map(os.path.exists).all() and (d.label == 0).sum() == 150 and (d.label == 1).sum() == 11
    d.to_csv(MAN, index=False); print(d.label.value_counts().to_dict(), '->', MAN)


DET = None


def prep(path):
    """Chay trong process con: neu het RAM chi process con bi dung."""
    global DET
    import combo_core as C
    from preprocess import make_detector
    if DET is None:
        DET = make_detector(os.path.join(ROOT, 'models', 'blaze_face_short_range.tflite'))
    return C.inputs(path, DET)


def shrink(path, tmpdir):
    import subprocess
    dst = os.path.join(tmpdir, os.path.basename(path).rsplit('.', 1)[0] + '_720.mp4')
    subprocess.run(['ffmpeg', '-v', 'error', '-y', '-t', '20', '-i', path, '-vf', 'scale=-2:720', '-c:v', 'libx264', '-crf', '18',
                    '-c:a', 'aac', dst], check=True)
    return dst


def api():
    import tempfile
    from concurrent.futures import ProcessPoolExecutor
    from concurrent.futures.process import BrokenProcessPool
    import combo_core as C
    cb = C.Combo('cuda'); man = pd.read_csv(MAN); rows = []; t0 = time.time(); tmp = tempfile.mkdtemp()
    ex = ProcessPoolExecutor(1)
    for r in man.itertuples():
        note = ''
        try:
            res = ex.submit(prep, r.path).result()
        except BrokenProcessPool:
            ex = ProcessPoolExecutor(1); note = 'het_ram,thu_nho'
            res = ex.submit(prep, shrink(r.path, tmp)).result()
        faces, mouth, info = res
        o = dict(id=r.id, api_status=info['status'], api_note=note)
        if info['status'] == 'ok':
            s = cb.score(faces, mouth); c = C.Combo.decide(s)
            o.update(api_vb=s['vb'], api_m1=s['m1'], api_m2=s['m2'], api_new=c['new_score'], api_fake=c['fake'])
        else:
            o['api_fake'] = False
        rows.append(o); print(r.id, o['api_status'], note, flush=True)
    ex.shutdown()
    pd.DataFrame(rows).to_csv(os.path.join(IMP, 'gemini_pilot_api.csv'), index=False)
    print(f'XONG {len(rows)} video, {time.time() - t0:.0f}s')


def wilson(k, n, z=1.96):
    if n == 0:
        return [float('nan')] * 3
    p = k / n; den = 1 + z * z / n; c = (p + z * z / (2 * n)) / den
    h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return [p, max(0.0, c - h), min(1.0, c + h)]


def report():
    from sklearn.metrics import roc_auc_score
    man = pd.read_csv(MAN)
    d = man.merge(pd.read_csv(os.path.join(IMP, 'gemini_pilot_api.csv')), on='id').merge(
        pd.read_csv(os.path.join(IMP, 'gemini_pilot_gemini.csv')), on='id')
    g_ok = d.g_status == 'ok'
    d['g_fake'] = g_ok & (d.p_fake >= 0.5)
    d['hoac'] = d.api_fake.astype(bool) | d.g_fake
    d['va'] = d.api_fake.astype(bool) & d.g_fake
    out = dict(n_that=int((d.label == 0).sum()), n_gia=int((d.label == 1).sum()),
               api_thu_nho=d.api_note.fillna('').str.contains('thu_nho').sum().item(),
               gemini_loi=int((~g_ok).sum()), api_khong_cham=int((d.api_status != 'ok').sum()),
               model=sorted(d.g_model.dropna().unique().tolist()))
    for k in ['api_fake', 'g_fake', 'hoac', 'va']:
        f = d[k].astype(bool)
        out[k] = dict(bao_nham=wilson(int(f[d.label == 0].sum()), int((d.label == 0).sum())),
                      bat=wilson(int(f[d.label == 1].sum()), int((d.label == 1).sum())))
    if g_ok.sum() and d[g_ok].label.nunique() == 2:
        out['auc_gemini_p_fake'] = float(roc_auc_score(d[g_ok].label, d[g_ok].p_fake))
    out['gia_chi_tiet'] = d[d.label == 1][['id', 'path', 'api_fake', 'api_vb', 'p_fake', 'reason']].to_dict('records')
    json.dump(out, open(os.path.join(IMP, 'gemini_pilot_ket_qua.json'), 'w'), ensure_ascii=False, indent=1, default=str)
    print(json.dumps({k: v for k, v in out.items() if k != 'gia_chi_tiet'}, ensure_ascii=False, indent=1))


if __name__ == '__main__':
    {'manifest': manifest, 'api': api, 'report': report}[sys.argv[1]]()
