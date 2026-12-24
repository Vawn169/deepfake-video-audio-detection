"""Test cuoi (docs/protocol_test_cuoi.md, docs/protocol_test_cuoi_audio.md). Chay MOT lan; log khong in diem.
  video   API hinh (combo_core, GPU) tren 3.285 video DeepSpeak test -> reports/final/video.csv
  audio   v2c_s44 va v4 (CPU, nhu API) tren DS test + R1 + R2          -> reports/final/audio.csv
  report  chi chay khi du diem -> reports/final/ket_qua.json
  try     chay thu duong ong tren VAL (so voi diem da luu), khong dung test
Chay tiep duoc: file da co dong trong csv thi bo qua."""
import argparse, collections, csv, datetime, glob, json, os, sys, time
from concurrent.futures import ProcessPoolExecutor
import numpy as np, pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); sys.path.insert(0, os.path.join(ROOT, 'src'))
OUT = os.path.join(ROOT, 'reports', 'final'); IMP = os.path.join(ROOT, 'reports', 'improve')
VCSV, ACSV, RES = (os.path.join(OUT, f) for f in ('video.csv', 'audio.csv', 'ket_qua.json'))
T = '/mnt/d/datasets/deepspeak_v2/test_raw'
KIND = {'facefusion': 'doi mat', 'diff2lip': 'chinh khau hinh', 'latentsync': 'chinh khau hinh', 'hellomeme': 'avatar', 'liveportrait': 'avatar', 'memo': 'avatar'}
T_OLD, A_OLD, A_NEW = 0.7976, 7.4202, 6.206526756286621
TTS = ('elevenlabs', 'playht', 'speechify')
B, SEED = 2000, 2026
_det = None


def prep(path):
    global _det
    import combo_core as C
    if _det is None:
        from preprocess import make_detector
        _det = make_detector(os.path.join(ROOT, 'models', 'blaze_face_short_range.tflite'))
    t = time.time()
    try:
        return path, C.inputs(path, _det), '', time.time() - t
    except Exception as e:
        return path, None, repr(e)[:200], time.time() - t


def todo_of(paths, dst):
    done = set(pd.read_csv(dst).path) if os.path.exists(dst) else set()
    print(f'{len(paths)} file, da xong {len(done)}', flush=True)
    return [p for p in paths if p not in done]


def append(dst, rows):
    pd.DataFrame(rows).to_csv(dst, mode='a', header=not os.path.exists(dst), index=False)


def run_video(paths, dst, workers):
    import combo_core as C
    paths = todo_of(paths, dst); cb = C.Combo('cuda'); buf = []; t0 = time.time(); it = iter(paths); q = collections.deque(); k = 0
    with ProcessPoolExecutor(workers, max_tasks_per_child=40) as ex:
        for p in it:
            q.append(ex.submit(prep, p))
            if len(q) < 2 * workers:
                continue
            k += 1; buf.append(one(cb, q.popleft().result())); buf = flush(dst, buf, k, len(paths), t0)
        while q:
            k += 1; buf.append(one(cb, q.popleft().result())); buf = flush(dst, buf, k, len(paths), t0)
    if buf: append(dst, buf)
    print('XONG video', flush=True)


def flush(dst, buf, k, n, t0):
    if len(buf) < 50: return buf
    append(dst, buf); print(f'  {k}/{n}  {k / (time.time() - t0):.2f} video/s', flush=True); return []


def one(cb, r):
    path, res, err, tp = r; t = time.time()
    d = dict(path=path, status='error' if res is None else res[2]['status'], vb=np.nan, m1=np.nan, m2=np.nan, new=np.nan, fake=False, trig='', t_prep=tp, t_score=np.nan, error=err)
    if res is not None and d['status'] == 'ok':
        s = cb.score(res[0], res[1]); c = cb.decide(s)
        d.update(vb=s['vb'], m1=s['m1'], m2=s['m2'], new=c['new_score'], fake=c['fake'], trig='+'.join(c['triggered_by']), t_score=time.time() - t)
    return d


def run_audio(paths, dst):
    import torch
    from api_core import AudioEngine
    from audio_core import AudioEngineV4
    torch.set_num_threads(6)
    paths = todo_of(paths, dst); E = dict(old=AudioEngine(), new=AudioEngineV4('cpu')); buf = []; t0 = time.time()
    for k, p in enumerate(paths, 1):
        d = dict(path=p)
        for n, e in E.items():
            try:
                j = e.predict(p, os.path.splitext(p)[1].lower())
            except ValueError as x:      # API tra 422
                j = dict(status='unreadable', verdict='inconclusive', label=None, note=str(x))
            d.update({f'{n}_status': j['status'], f'{n}_logit': j.get('logit'), f'{n}_flag': j['verdict'] == 'high_suspicion', f'{n}_spoof': j['label'] == 'spoof'})
        buf.append(d)
        if len(buf) >= 100 or k == len(paths):
            append(dst, buf); buf = []; print(f'  {k}/{len(paths)}  {k / (time.time() - t0):.2f} file/s', flush=True)
    print('XONG audio', flush=True)


def ds_test():
    from segment_scores import ds_annotations
    F, R = ds_annotations(); k3 = lambda f: '-'.join(f.replace('.mp4', '').split('-')[:3])
    d = pd.DataFrame(dict(path=sorted(glob.glob(T + '/*/*.mp4')))); d['g'] = d.path.str.split('/').str[-2]; d['f'] = d.path.map(os.path.basename); d['yv'] = (d.g != 'real').astype(int)
    fid, rid = dict(zip(F['video-file'], F['identity-target'])), dict(zip(R['video-file'], R['identity']))
    cfg = dict(zip(F['video-file'], F['audio-config'])); H = F[F.engine == 'hellomeme']; hm = dict(zip(H['video-file'].map(k3), H['audio-config']))
    d['cl'] = [str(rid[f]) if g == 'real' else str(fid[f]) if f in fid else 'v:' + f for f, g in zip(d.f, d.g)]
    d['acfg'] = ['that' if g == 'real' else cfg.get(f) or hm[k3(f)] for f, g in zip(d.f, d.g)]
    d['ya'] = d.acfg.isin(TTS).astype(int)
    assert len(d) == 3285 and d.yv.sum() == 1422 and d.ya.sum() == 476 and d.cl.str.startswith('v:').sum() == 6 and d.cl[~d.cl.str.startswith('v:')].nunique() == 56
    return d


def rset(n):
    m = pd.read_csv(os.path.join(ROOT, 'configs', f'realworld_{n}.manifest.csv')); m = m[m.modality == 'audio']; assert (m.label == 0).all() and len(m) == 149
    return m.path.tolist()


def wil(x):
    k, n = int(np.sum(x)), len(x); z = 1.96; p = k / n; c = p + z * z / (2 * n); h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)); q = 1 + z * z / n
    return dict(k=k, n=n, p=p, lo=(c - h) / q, hi=(c + h) / q)


def boot(cl, new, old):
    """Hieu ti le (moi - cu), lay mau lai theo cum danh tinh."""
    u, i = np.unique(np.asarray(cl), return_inverse=True); n = np.bincount(i); a = np.bincount(i, new.astype(float)); b = np.bincount(i, old.astype(float))
    w = np.random.default_rng(SEED).multinomial(len(u), np.ones(len(u)) / len(u), size=B); N = w @ n; ok = N > 0
    s = ((w @ a - w @ b)[ok] / N[ok]); return dict(diff=float(new.mean() - old.mean()), lo=float(np.percentile(s, 2.5)), hi=float(np.percentile(s, 97.5)), cum=len(u))


def auc(y, s):
    from sklearn.metrics import roc_auc_score
    y, s = np.asarray(y), np.asarray(s, float); ok = np.isfinite(s); return float(roc_auc_score(y[ok], s[ok]))


def rep_video(d):
    new = d.fake.astype(bool).values; old = (d.vb >= T_OLD).values; g, r = (d.yv == 1).values, (d.yv == 0).values
    o = dict(status=d.status.value_counts().to_dict(), status_gia=d[g].status.value_counts().to_dict(),
             tpr=dict(new=wil(new[g]), old=wil(old[g])), fpr=dict(new=wil(new[r]), old=wil(old[r])),
             d_tpr=boot(d.cl[g], new[g], old[g]), d_fpr=boot(d.cl[r], new[r], old[r]),
             auc={k: auc(d.yv, d[k]) for k in ('vb', 'm1', 'm2', 'new')})
    kd = d.g.map(KIND)
    o['loai'] = {k: dict(new=wil(new[(kd == k).values]), old=wil(old[(kd == k).values]), auc={c: auc(d.yv[(kd == k) | r], d[c][(kd == k) | r]) for c in ('vb', 'm1', 'm2', 'new')}) for k in dict.fromkeys(KIND.values())}
    o['cong_cu'] = {k: dict(new=wil(new[(d.g == k).values]), old=wil(old[(d.g == k).values])) for k in KIND}
    o['kich_hoat'] = {n: d[m & new].trig.value_counts().to_dict() for n, m in (('gia', g), ('that', r))}
    t = (d.t_prep + d.t_score).dropna(); o['giay_moi_video'] = dict(tb=float(t.mean()), trung_vi=float(t.median()), p95=float(t.quantile(.95)), prep_tb=float(d.t_prep.mean()), score_tb=float(d.t_score.mean()))
    o['dk_tpr'], o['dk_fpr'] = o['d_tpr']['lo'] > 0, o['d_fpr']['hi'] <= .03; o['dat'] = bool(o['dk_tpr'] and o['dk_fpr']); return o


def rep_audio(d, R, L_itw, y_itw):
    from audio_v2 import eer_thr
    y = d.ya.values == 1; n, l = d.new_flag.astype(bool).values, d.old_flag.astype(bool).values; o = {}
    o['status'] = {k: d[k + '_status'].value_counts().to_dict() for k in ('new', 'old')}; o['status_tts'] = {k: d[y][k + '_status'].value_counts().to_dict() for k in ('new', 'old')}
    o['tpr'] = dict(new=wil(n[y]), old=wil(l[y])); o['d_tpr'] = boot(d.cl[y], n[y], l[y])
    o['nha_cung_cap'] = {k: dict(new=wil(n[(d.acfg == k).values]), old=wil(l[(d.acfg == k).values])) for k in TTS}
    o['auc'] = {k: auc(d.ya, d[k + '_logit']) for k in ('new', 'old')}
    F = {'ds_that': (n[~y], l[~y]), **{k: (v.new_flag.astype(bool).values, v.old_flag.astype(bool).values) for k, v in R.items()}}
    F2 = {'ds_video_that': (d.yv == 0).values, 'ds_hinh_gia_tieng_that': ((d.yv == 1) & (d.ya == 0)).values}
    o['fpr'] = {k: dict(new=wil(a), old=wil(b), diff=float(a.mean() - b.mean())) for k, (a, b) in F.items()}; o['fpr_tach'] = {k: dict(new=wil(n[m]), old=wil(l[m])) for k, m in F2.items()}
    o['nhan_eer'] = {k: dict(tpr=wil(d[k + '_spoof'].astype(bool).values[y]), fpr=wil(d[k + '_spoof'].astype(bool).values[~y])) for k in ('new', 'old')}
    o['r_status'] = {k: v.new_status.value_counts().to_dict() for k, v in R.items()}
    o['itw'] = {k: dict(eer=eer_thr(y_itw, s)[0], auc=auc(y_itw, s)) for k, s in L_itw.items()}; o['itw_d_eer'] = o['itw']['new']['eer'] - o['itw']['old']['eer']
    o['dk_a'] = o['d_tpr']['diff'] >= .10; o['dk_b'] = all(v['diff'] <= .03 for v in o['fpr'].values()); o['dk_c'] = o['itw_d_eer'] <= .01; o['dat'] = bool(o['dk_a'] and o['dk_b'] and o['dk_c']); return o


def itw():
    import torch
    from eval_de24 import mlp_logit
    ck = lambda p: torch.load(os.path.join(ROOT, p, 'best_mlp.pt'), map_location='cpu', weights_only=False)
    with np.load('/mnt/d/audio_feats_v2/itw_trim.npz') as z: X, y = z['X'], z['y']
    return dict(new=np.mean([mlp_logit(ck(f'checkpoints_audio_v4_s{s}'), X) for s in (42, 43, 44)], axis=0), old=mlp_logit(ck('checkpoints_audio_v2c_s44'), X)), y


def report():
    assert not os.path.exists(RES), 'da co ket qua, khong tinh lai'
    d = ds_test(); v = pd.read_csv(VCSV); a = pd.read_csv(ACSV); assert v.path.is_unique and a.path.is_unique
    v = d.merge(v, on='path', how='left'); assert v.status.notna().all()
    s = d.merge(a, on='path', how='left'); R = {n: pd.DataFrame(dict(path=rset(n))).merge(a, on='path', how='left') for n in ('R1', 'R2')}
    assert s.new_status.notna().all() and all(x.new_status.notna().all() for x in R.values())
    L, y = itw(); o = dict(luc=str(datetime.datetime.now())[:19], video=rep_video(v), audio=rep_audio(s, R, L, y))
    g, r = (d.yv == 1).values, (d.yv == 0).values; f, u = v.fake.astype(bool).values, v.fake.astype(bool).values | s.new_flag.astype(bool).values
    o['gop_mo_ta'] = dict(tpr=wil(u[g]), fpr=wil(u[r]), tpr_hinh=wil(f[g]), fpr_hinh=wil(f[r]))
    json.dump(o, open(RES, 'w'), indent=1, default=lambda x: x.item()); now = o['luc']
    with open(os.path.join(ROOT, 'reports', 'eval_ledger.csv'), 'a', newline='') as fh:
        w = csv.writer(fh)
        for k, n in (('vb', 'V-B ens3'), ('m1', 'M1 ens3'), ('m2', 'M2 ens3'), ('new', 'TB z M1+M2')): w.writerow([now, n, 'DeepSpeak test hinh (test cuoi)', f"{o['video']['auc'][k]:.4f}"])
        for k, n in (('new', 'audio_v4 ens3'), ('old', 'audio_v2c_s44')):
            w.writerow([now, n, 'DeepSpeak test tieng AUC (test cuoi)', f"{o['audio']['auc'][k]:.4f}"]); w.writerow([now, n, 'In-the-Wild EER (test cuoi)', f"{o['audio']['itw'][k]['eer']:.4f}"])
    print(json.dumps(o, indent=1, default=lambda x: x.item()))


def tryrun(part):
    """Chi dung VAL."""
    tmp = os.path.join(OUT, f'try_{part}.csv')
    if os.path.exists(tmp): os.remove(tmp)
    if part == 'video':
        g = pd.read_csv(os.path.join(IMP, 'combo_parity_gpu.csv')); g = g[g.path.str.contains('deepspeak')].iloc[::150].head(8); run_video(g.path.tolist(), tmp, 3)
        m = g.merge(pd.read_csv(tmp), on='path'); print('lech max', {k: float((m[k] - m['api_' + k]).abs().max()) for k in ('vb', 'm1', 'm2', 'new')}, 'co trung', (m.fake == m.api_fake.fillna(False)).all(), m.status.tolist())
    else:
        g = pd.read_csv(os.path.join(IMP, 'audio_val_scores.csv')); g = g[g.path.str.contains('deepspeak')].iloc[::60].head(16); run_audio(g.path.tolist(), tmp)
        m = g.merge(pd.read_csv(tmp), on='path'); print('v4 lech max', float((m.new_logit - m.a_logit).abs().max()), 'status trung', (m.new_status == m.a_status).all(), len(m))


if __name__ == '__main__':
    ap = argparse.ArgumentParser(); ap.add_argument('cmd', choices=['video', 'audio', 'report', 'try']); ap.add_argument('--part', default='video'); ap.add_argument('--workers', type=int, default=3); a = ap.parse_args()
    os.makedirs(OUT, exist_ok=True)
    if a.cmd == 'video': run_video(ds_test().path.tolist(), VCSV, a.workers)
    elif a.cmd == 'audio': run_audio(ds_test().path.tolist() + rset('R1') + rset('R2'), ACSV)
    elif a.cmd == 'report': report()
    else: tryrun(a.part)
