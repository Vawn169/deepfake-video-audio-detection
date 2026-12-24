"""Audio v4 vao API (docs/protocol.md muc 2026-12-11).
  thr   tinh nguong ensemble tu dac trung val da luu -> configs/audio_api.json
  gpu   cho API (GPU) cham lai cac clip val con file goc -> reports/improve/audio_parity_gpu.csv (ghi dan, chay tiep duoc)
        roi so voi moc -> reports/improve/audio_parity.json
  cpu   40 clip, API tren CPU so voi ban GPU -> reports/improve/audio_parity_cpu.csv
  --limit N: chay thu N clip moi tap, khong ghi ket qua chinh"""
import argparse, json, os, sys, tempfile, time
from concurrent.futures import ThreadPoolExecutor
import numpy as np, pandas as pd, soundfile as sf, torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, 'src'))
from audio_v2 import FD, eer_thr, feat_path, items as asv_items
from audio_common import SR
from eval_de24 import mlp_logit

IMP = os.path.join(ROOT, 'reports', 'improve')
CFG = os.path.join(ROOT, 'configs', 'audio_api.json')
GPU_CSV, CPU_CSV, OUT = (os.path.join(IMP, f) for f in ('audio_parity_gpu.csv', 'audio_parity_cpu.csv', 'audio_parity.json'))
SETS = ['asv_dev', 'mavos_val', 'lavdf_dev', 'ds_val']


def cks():
    return [torch.load(os.path.join(ROOT, f'checkpoints_audio_v4_s{s}', 'best_mlp.pt'), map_location='cpu', weights_only=False) for s in (42, 43, 44)]


def ens(C, X):
    return np.mean([mlp_logit(c, X) for c in C], axis=0)


def thr():
    import audio_v4
    C = cks(); S = audio_v4.val_sets()
    L = {k: ens(C, X) for k, (X, _) in S.items()}
    T_label = float(eer_thr(np.concatenate([S[k][1] for k in S]), np.concatenate([L[k] for k in S]))[1])
    bona = np.concatenate([L[k][S[k][1] == 0] for k in ('asv_dev', 'asv_dev_aug')])
    T_fpr5 = float(np.percentile(bona, 95))
    # kiem tra cach tinh: v2c_s44 phai ra lai 7,4202 (api_core.AUDIO_THRESH_FPR5)
    c2 = torch.load(os.path.join(ROOT, 'checkpoints_audio_v2c_s44', 'best_mlp.pt'), map_location='cpu', weights_only=False)
    chk = float(np.percentile(np.concatenate([mlp_logit(c2, X)[y == 0] for X, y in (S['asv_dev'], S['asv_dev_aug'])]), 95))
    print(f'kiem tra v2c_s44: {chk:.4f} (can 7.4202)'); assert abs(chk - 7.4202) < 5e-4
    val = {k: dict(n=int(len(y)), gia=int(y.sum()), eer=float(eer_thr(y, L[k])[0]),
                   fpr_T_fpr5=float((L[k][y == 0] >= T_fpr5).mean()), tpr_T_fpr5=float((L[k][y == 1] >= T_fpr5).mean()))
           for k, (_, y) in S.items()}
    cfg = dict(checkpoints=[f'checkpoints_audio_v4_s{s}/best_mlp.pt' for s in (42, 43, 44)], layer=int(C[0]['layer']),
               combine='mean logit 3 seed', T_label=T_label, T_fpr5=T_fpr5, n_bona_fpr5=int(len(bona)),
               rule_label='EER logit ensemble tren 5 tap val gop', rule_fpr5='phan vi 95 bona fide ASVspoof dev sach + nhieu', val=val)
    json.dump(cfg, open(CFG, 'w'), indent=1, ensure_ascii=False)
    print(json.dumps(cfg, indent=1, ensure_ascii=False))


def ref_items():
    """(set, id, nhan, nguon, cach, ref_logit, window): moc = logit ensemble tu dac trung val da luu."""
    import audio_v4
    from audio_v2c import items as vc_items
    from ds_data import ds_videos
    C = cks(); rows = []
    with np.load(feat_path('dev', False)) as z:
        X, y, ids = z['X'], z['y'], z['ids']
    path = {i: p for p, i, _ in asv_items('dev')}; r = ens(C, X.astype(np.float16))
    rows += [('asv_dev', str(i), int(l), path[str(i)], 'file', float(s), False) for i, l, s in zip(ids, y, r)]
    for name in ('mavos_val', 'lavdf_dev'):
        its = {it[1]: it for it in vc_items(name)}
        with np.load(os.path.join(FD, f'vc_{name}.npz')) as z:
            X, y, ids = z['X'], z['y'], z['ids']
        r = ens(C, X.astype(np.float16))
        rows += [(name, str(i), int(l), its[str(i)][0], 'file', float(s), its[str(i)][3] is not None) for i, l, s in zip(ids, y, r)]
    X, y = audio_v4.ds_rc('val')
    st = pd.read_csv(os.path.join(IMP, 'ds_rc_stats_val.csv')); stems = st.stem.astype(str)[(st.dur_trim >= 4.0).to_numpy()].tolist()
    d = ds_videos(); dirs = dict(zip(d.stem.astype(str), d.dir)); r = ens(C, X)
    rows += [('ds_val', s, int(l), os.path.join(dirs[s], 'audio.flac'), 'recode', float(v), False) for s, l, v in zip(stems, y, r)]
    return pd.DataFrame(rows, columns=['tap', 'id', 'label', 'src', 'cach', 'ref', 'window'])


def prep(row, td):
    """-> (duong dan dua vao API, ext)."""
    if row.cach == 'file':
        return row.src, os.path.splitext(row.src)[1].lower()
    from audio_v3_rc import recode
    w, _, _ = recode(row.src, row.id)
    p = os.path.join(td, f'{row.id}.wav'); sf.write(p, w, SR, subtype='FLOAT')
    return p, '.wav'


def run(R, device, dst, resume=True):
    from audio_core import AudioEngineV4
    eng = AudioEngineV4(device)
    done = set()
    if resume and os.path.exists(dst):
        o = pd.read_csv(dst, dtype={'id': str}); done = set(zip(o.tap, o.id))
    todo = [r for r in R.itertuples() if (r.tap, r.id) not in done]
    print(f'{device}: {len(todo)} clip can cham ({len(done)} da xong)', flush=True)
    buf, t0, head = [], time.time(), not (resume and os.path.exists(dst))
    with tempfile.TemporaryDirectory() as td, ThreadPoolExecutor(4) as ex:
        from ds_data import bounded_map
        for k, (r, (p, ext)) in enumerate(zip(todo, bounded_map(ex, lambda x: prep(x, td), todo, depth=16))):
            j = eng.predict(p, ext)
            if r.cach == 'recode':
                os.remove(p)
            buf.append(dict(tap=r.tap, id=r.id, status=j['status'], logit=j.get('logit_raw', j.get('logit')),
                            seeds=json.dumps(j.get('logit_seeds')), label_api=j['label'], verdict=j['verdict']))
            if len(buf) >= 500 or k + 1 == len(todo):
                pd.DataFrame(buf).to_csv(dst, mode='a', header=head, index=False); head = False; buf = []
                print(f'  {k + 1}/{len(todo)}  {(k + 1) / (time.time() - t0):.1f} clip/s', flush=True)


def report():
    cfg = json.load(open(CFG)); Tl, Tf = cfg['T_label'], cfg['T_fpr5']
    R = ref_items(); A = pd.read_csv(GPU_CSV, dtype={'id': str})
    M = R.merge(A, on=['tap', 'id'], how='left'); assert M.status.notna().all(), 'thieu clip'
    M['api'] = [float(np.mean(json.loads(s))) if isinstance(s, str) and s != 'null' else np.nan for s in M.seeds]
    out = dict(n=int(len(M)), T_label=Tl, T_fpr5=Tf, tap={})
    for name, g in [(t, M[(M.tap == t) & ~M.window]) for t in SETS] + [('lavdf_dev_cua_so_gia', M[M.window])]:
        ok = g[g.status == 'ok']
        e_api = float(eer_thr(ok.label.to_numpy(), ok.api.to_numpy())[0]) if ok.label.nunique() == 2 else None
        e_ref = float(eer_thr(g.label.to_numpy(), g.ref.to_numpy())[0]) if g.label.nunique() == 2 else None
        out['tap'][name] = dict(n=int(len(g)), ok=int(len(ok)), lech_max=float((g.api - g.ref).abs().max()),
                                trung_nhan=float(((g.api >= Tl) == (g.ref >= Tl)).mean()),
                                trung_nghi_ngo=float(((g.api >= Tf) == (g.ref >= Tf)).mean()),
                                eer_api=e_api, eer_ref=e_ref, lech_eer=None if e_api is None else abs(e_api - e_ref))
    K = M[~M.window]
    out['trung_nhan'] = float(((K.api >= Tl) == (K.ref >= Tl)).mean()); out['trung_nghi_ngo'] = float(((K.api >= Tf) == (K.ref >= Tf)).mean())
    out['status_ok'] = float((K.status == 'ok').mean())
    out['dk1'] = out['trung_nhan'] >= 0.995 and out['trung_nghi_ngo'] >= 0.995
    # 11/12, sau lan chay dau: tap chi co mot lop (LAV-DF dev phan kiem tra = 400 clip tieng that) khong co EER -> khong ap dung
    out['dk2_khong_ap_dung'] = [k for k, v in out['tap'].items() if k in SETS and v['lech_eer'] is None]
    out['dk2'] = all(v['lech_eer'] <= 0.003 for k, v in out['tap'].items() if k in SETS and v['lech_eer'] is not None)
    out['dk3'] = out['status_ok'] == 1.0
    out['dat'] = out['dk1'] and out['dk2'] and out['dk3']
    json.dump(out, open(OUT, 'w'), indent=1); print(json.dumps(out, indent=1))
    print('KET LUAN:', 'DAT -> API audio v4 khop val' if out['dat'] else 'KHONG DAT -> tim loi code, khong doi nguong')


def cpu():
    from audio_core import AudioEngineV4
    R = ref_items(); R = R[~R.window]
    pick = pd.concat([g.iloc[np.linspace(0, len(g) - 1, 10).astype(int)] for _, g in R.groupby('tap', sort=False)])
    if os.path.exists(CPU_CSV):
        os.remove(CPU_CSV)
    run(pick, 'cpu', CPU_CSV, resume=False)
    c = pd.read_csv(CPU_CSV, dtype={'id': str}); g = pd.read_csv(GPU_CSV, dtype={'id': str})
    m = c.merge(g, on=['tap', 'id'], suffixes=('_cpu', '_gpu'))
    cfg = json.load(open(CFG))
    print(f'CPU vs GPU ({len(m)} clip): lech logit max {(m.logit_cpu - m.logit_gpu).abs().max():.4f}; '
          f'trung nhan {(m.label_api_cpu == m.label_api_gpu).mean():.4f}; trung nghi ngo {(m.verdict_cpu == m.verdict_gpu).mean():.4f}')


if __name__ == '__main__':
    ap = argparse.ArgumentParser(); ap.add_argument('cmd', choices=['thr', 'gpu', 'cpu', 'report'])
    ap.add_argument('--limit', type=int, default=0)
    a = ap.parse_args()
    if a.cmd == 'thr':
        thr()
    elif a.cmd == 'gpu' and a.limit:
        R = ref_items(); R = pd.concat([g.head(a.limit) for _, g in R.groupby('tap', sort=False)] + [R[R.window].head(a.limit)]).drop_duplicates(['tap', 'id'])
        dst = os.path.join(IMP, 'audio_parity_try.csv')
        if os.path.exists(dst):
            os.remove(dst)
        run(R, 'cuda', dst, resume=False)
        A = pd.read_csv(dst, dtype={'id': str}).merge(R, on=['tap', 'id'])
        A['api'] = [float(np.mean(json.loads(s))) if s != 'null' else np.nan for s in A.seeds]
        print(A[['tap', 'id', 'status', 'window', 'ref', 'api']].assign(lech=lambda d: (d.api - d.ref).abs()).to_string())
    elif a.cmd == 'gpu':
        run(ref_items(), 'cuda', GPU_CSV); report()
    else:
        globals()[a.cmd]()
