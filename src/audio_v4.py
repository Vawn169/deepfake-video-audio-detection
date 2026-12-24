"""Audio v4 (docs/protocol.md muc 2026-11-30 "Audio v4"): cong thuc v3 + ASVspoof 5 train (tan cong A01-A08). ASVspoof 5 dev chia hai phan
khong chung nguoi noi va khong chung kieu tan cong: 'sel' (A09-A12, chon tang/epoch/nguong) va 'cmp' (A13-A16, chi de so v4 voi v3).
Chi file co >= 4 s loi noi sau cat khoang lang (nhu v3). Khong dung eval, khong cham test. Doc tar theo luong, khong giai nen ra dia.
  plan      in so file duoc chon (chi dung nhan)
  feats     cho tung phan tai xong (audio_v4_dl.py) -> /mnt/d/audio_feats_v2/vc_a5_<phan>.npz + reports/improve/a5_stats_<phan>.csv, roi xoa tar
  shortcut  reports/improve/a5_shortcut.csv; ma thoat 3 neu khong dat (khong train)
  train     checkpoints_audio_v4_s{42,43,44}/best_mlp.pt, reports/audio_v4_*.csv
  compare   reports/audio_v4_vs_v3.csv"""
import csv, hashlib, io, os, sys, tarfile, time
from concurrent.futures import ThreadPoolExecutor
import numpy as np, pandas as pd, torch, torch.nn as nn

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from audio_common import SR, MAXLEN, trim
from audio_v2 import ROOT, FD, EPOCHS, BATCH, LR, eer_thr, feat_path

D = '/mnt/d/datasets/asvspoof5'
IMP = os.path.join(ROOT, 'reports', 'improve')
PARTS = ['T_aa', 'T_ab', 'T_ac', 'T_ad', 'T_ae', 'D_aa', 'D_ab', 'D_ac']
SEL_ATT, CMP_ATT = ['A09', 'A10', 'A11', 'A12'], ['A13', 'A14', 'A15', 'A16']
DEV_BONA, DEV_SPOOF = 4000, 1000          # toi da moi phan dev: 4.000 that, 1.000 moi kieu tan cong
GATE = ['hf_ratio', 'rolloff95', 'flatness']   # tinh tren dung 4 s mo hinh nghe
DESC = ['dur', 'mod20']                        # mo hinh khong thay (moi file deu cat con 4 s), chi bao mo ta
SEEDS = (42, 43, 44)


def h(s):
    return int(hashlib.sha256(f'a5:{s}'.encode()).hexdigest(), 16)


def plan():
    """Chon file chi bang nhan va SHA-256 cua ten: cot id, speaker, attack, label (1 = gia), role."""
    def tsv(f):
        d = pd.read_csv(os.path.join(D, 'protocols', f), sep=r'\s+', header=None, dtype=str, keep_default_na=False)
        d = pd.DataFrame(dict(speaker=d[0], id=d[1], attack=d[7], label=(d[8] == 'spoof').astype(int)))
        assert d.id.is_unique and ((d.attack == 'bonafide') == (d.label == 0)).all()
        d['h'] = [h(i) for i in d.id]; return d.sort_values('h', kind='stable')
    t, v = tsv('ASVspoof5.train.tsv'), tsv('ASVspoof5.dev.track_1.tsv')
    assert not set(t.speaker) & set(v.speaker) and not (set(t.attack) & set(v.attack)) - {'bonafide'}
    b = t[t.label == 0]; n = 2 * len(b) // t[t.label == 1].attack.nunique()
    out = [b.assign(role='train'), t[t.label == 1].groupby('attack').head(n).assign(role='train')]
    half = v.speaker.map(lambda s: h('spk:' + s) % 2)
    for role, k, att in (('sel', 0, SEL_ATT), ('cmp', 1, CMP_ATT)):
        x = v[half == k]
        out += [x[x.label == 0].head(DEV_BONA).assign(role=role), x[x.attack.isin(att)].groupby('attack').head(DEV_SPOOF).assign(role=role)]
    return pd.concat(out, ignore_index=True).drop(columns='h')


def decode(it):
    import soundfile as sf
    i, b = it
    w, sr = sf.read(io.BytesIO(b), dtype='float32')
    assert sr == SR and w.ndim == 1, (i, sr, w.shape)
    return i, w


def members(path, want):
    with tarfile.open(path, 'r|') as t:   # doc theo luong, khong ghi ra dia
        for m in t:
            i = os.path.splitext(os.path.basename(m.name))[0]
            if m.isfile() and i in want:
                yield i, t.extractfile(m).read()


def process(path, want, model, limit=0):
    """want: id -> (role, label, attack). Tra ve X, y, ids (chi file >= 4 s loi noi) va bang thong ke moi file duoc chon."""
    from audio_v3_rc import stats
    from eval_de24 import w2v_layers
    from ds_data import bounded_map
    X, y, ids, rows, t0 = [], [], [], [], time.time()
    with ThreadPoolExecutor(4) as ex:
        for k, (i, w) in enumerate(bounded_map(ex, decode, members(path, want), depth=32)):
            role, label, attack = want[i]; t = trim(w)
            r = dict(id=i, role=role, label=label, attack=attack, dur=len(w) / SR, dur_trim=len(t) / SR)
            if len(t) >= MAXLEN:
                s = stats(t[:MAXLEN]); r.update({c: s[c] for c in GATE}, mod20=int(round(len(w) / SR * 1000)) % 20)
                X.append(w2v_layers(model, w, True, 'cuda').astype(np.float16)); y.append(label); ids.append(i)
            rows.append(r)
            if (k + 1) % 2000 == 0:
                print(f'  {k + 1} file  {(k + 1) / (time.time() - t0):.1f} file/s', flush=True)
            if limit and k + 1 >= limit:
                break
    return X, y, ids, pd.DataFrame(rows)


def feats():
    from transformers import Wav2Vec2Model
    P = plan(); want = {i: (r, l, a) for i, r, l, a in zip(P.id, P.role, P.label, P.attack)}
    model = None
    for p in PARTS:
        tar = os.path.join(D, f'flac_{p}.tar'); npz = os.path.join(FD, f'vc_a5_{p}.npz'); st = os.path.join(IMP, f'a5_stats_{p}.csv')
        if not os.path.exists(npz):
            while not os.path.exists(tar + '.ok'):
                if os.path.exists(tar + '.fail'):
                    sys.exit(f'tai {p} that bai')
                time.sleep(20)
            if model is None:
                model = Wav2Vec2Model.from_pretrained(os.path.join(ROOT, 'models', 'wav2vec2-base')).to('cuda').eval()
            t0 = time.time(); print(f'{p}: bat dau trich', flush=True)
            X, y, ids, s = process(tar, want, model)
            s.to_csv(st + '.tmp', index=False); os.replace(st + '.tmp', st)
            np.savez(npz + '.tmp.npz', X=np.stack(X), y=np.array(y, np.int8), ids=np.array(ids)); os.replace(npz + '.tmp.npz', npz)
            print(f'XONG {p}: chon {len(s)} file, {len(ids)} file >= 4 s (gia {int(np.sum(y))}), {time.time() - t0:.0f}s', flush=True)
        with np.load(npz) as z:   # kiem tra lai ban da luu roi moi xoa tar
            n = len(z['ids']); ok = z['X'].shape == (n, 13, 768) and len(z['y']) == n and np.isfinite(z['X'][::50]).all()
        if not ok or n != int((pd.read_csv(st).dur_trim * SR >= MAXLEN - 0.5).sum()):
            sys.exit(f'{p}: ban luu khong khop thong ke, giu tar')
        for f in (tar, tar + '.ok'):
            if os.path.exists(f):
                os.remove(f)
    s = load_stats()
    assert set(s.id) == set(P.id) and s.id.is_unique, f'thieu file: {len(set(P.id) - set(s.id))}'
    print('DU FILE:', s.groupby(['role', 'label']).agg(chon=('id', 'size'), du_4s=('dur_trim', lambda x: int((x * SR >= MAXLEN - 0.5).sum()))).to_dict('index'), flush=True)


def load_stats():
    return pd.concat([pd.read_csv(os.path.join(IMP, f'a5_stats_{p}.csv')) for p in PARTS], ignore_index=True)


def raw(path, mask=None):
    with np.load(path) as z:
        X, y = z['X'], z['y']
    X = X.astype(np.float16, copy=False)
    return (X, y) if mask is None else (X[mask], y[mask])


def a5(role):
    ids = set(load_stats().query('role == @role').id); out = []
    for p in PARTS:
        f = os.path.join(FD, f'vc_a5_{p}.npz')
        with np.load(f) as z:
            m = np.isin(z['ids'], list(ids))
        if m.any():
            out.append(raw(f, m))
    return np.concatenate([o[0] for o in out]), np.concatenate([o[1] for o in out])


def ds_rc(role):
    """Nhu audio_v3.load_ds_rc nhung giu float16 (tiet kiem RAM)."""
    f = os.path.join(FD, f'vc_ds_rc_{role}.npz'); st = pd.read_csv(os.path.join(IMP, f'ds_rc_stats_{role}.csv'))
    with np.load(f) as z:
        assert list(st.stem.astype(str)) == [str(i) for i in z['ids']]
    return raw(f, (st.dur_trim >= 4.0).to_numpy())


def vc(name):
    return raw(os.path.join(FD, f'vc_{name}.npz'))


def val_sets():
    a, b = vc('mavos_val'), vc('lavdf_dev')
    return {'asv_dev': raw(feat_path('dev', False)), 'asv_dev_aug': raw(feat_path('dev', True)),
            'new_val': (np.concatenate([a[0], b[0]]), np.concatenate([a[1], b[1]])), 'ds_val': ds_rc('val'), 'a5_sel': a5('sel')}


def layer(X, l):
    return X[:, l].astype(np.float32)


def shortcut():
    from sklearn.ensemble import RandomForestClassifier
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import roc_auc_score
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    s = load_stats(); s = s[s.dur_trim * SR >= MAXLEN - 0.5]; tr, va = s[s.role == 'train'], s[s.role != 'train']
    rows = []
    for name, mk in [('logistic', lambda: make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000))),
                     ('random_forest', lambda: RandomForestClassifier(300, min_samples_leaf=5, random_state=0, n_jobs=4))]:
        for cols, gate in [(GATE, True)] + [([c], True) for c in GATE] + [([c], False) for c in DESC]:
            p = mk().fit(tr[cols], tr.label).predict_proba(va[cols])[:, 1]
            rows.append(dict(model=name, features='+'.join(cols), dieu_kien=gate, val_auc=roc_auc_score(va.label, p)))
    out = pd.DataFrame(rows); out.round(4).to_csv(os.path.join(IMP, 'a5_shortcut.csv'), index=False)
    print(f'train {len(tr)} (gia {int(tr.label.sum())}), dev {len(va)} (gia {int(va.label.sum())})'); print(out.round(4).to_string(index=False))
    mx = out[out.dieu_kien].val_auc.max()
    print('KET LUAN:', f'AUC cao nhat {mx:.4f}', '>= 0,75 -> KHONG train, hoi nguoi dung' if mx >= 0.75 else '< 0,75 -> duoc train audio v4')
    if mx >= 0.75:
        sys.exit(3)


def train():
    from sklearn.linear_model import LogisticRegression
    parts = [raw(feat_path('train', False)), raw(feat_path('train', True)), vc('mavos_train'), vc('lavdf_train'), ds_rc('train'), a5('train')]
    ya = np.concatenate([p[1] for p in parts]); Xs = [p[0] for p in parts]
    vals = list(val_sets().values()); yv = [v[1] for v in vals]

    def tr_layer(l):
        return np.concatenate([layer(X, l) for X in Xs])
    print(f'v4: train {[len(x) for x in Xs]} = {len(ya)} (that {int((ya == 0).sum())}, gia {int(ya.sum())}); val {[len(y) for y in yv]}', flush=True)
    rows = []
    for l in range(13):
        A = tr_layer(l); mu, sd = A.mean(0), A.std(0) + 1e-6
        clf = LogisticRegression(class_weight='balanced', max_iter=300).fit((A - mu) / sd, ya)
        es = [eer_thr(y, clf.decision_function((layer(X, l) - mu) / sd))[0] for X, y in vals]
        rows.append((l, *es, float(np.mean(es)))); print(f'tang {l:2d}: ' + '  '.join(f'{e * 100:.2f}%' for e in es), flush=True)
    cols = ['asv_dev_eer', 'asv_dev_aug_eer', 'new_val_eer', 'ds_val_eer', 'a5_sel_eer']
    with open(os.path.join(ROOT, 'reports', 'audio_v4_layer_selection.csv'), 'w', newline='') as fh:
        w = csv.writer(fh); w.writerow(['layer', *cols, 'mean']); w.writerows(rows)
    L = min(rows, key=lambda r: r[-1])[0]; print('=> chon tang', L, flush=True)
    A = tr_layer(L); mean, std = A.mean(0), A.std(0) + 1e-6
    A = torch.from_numpy((A - mean) / std); B = torch.from_numpy(ya.astype('float32'))
    V = [torch.from_numpy((layer(X, L) - mean) / std) for X, _ in vals]
    pw = torch.tensor((ya == 0).sum() / (ya == 1).sum(), dtype=torch.float32); res = []
    for seed in SEEDS:   # giong audio_v3.train
        torch.manual_seed(seed); np.random.seed(seed)
        net = nn.Sequential(nn.Linear(768, 256), nn.ReLU(), nn.Linear(256, 1))
        opt = torch.optim.Adam(net.parameters(), lr=LR); lossf = nn.BCEWithLogitsLoss(pos_weight=pw)
        g = torch.Generator().manual_seed(seed); best = None
        for ep in range(1, EPOCHS + 1):
            net.train(); perm = torch.randperm(len(A), generator=g)
            for i in range(0, len(A), BATCH):
                idx = perm[i:i + BATCH]
                opt.zero_grad(); lossf(net(A[idx]).squeeze(1), B[idx]).backward(); opt.step()
            net.eval()
            with torch.no_grad():
                ss = [net(x).squeeze(1).numpy() for x in V]
            es = [eer_thr(y, s)[0] for y, s in zip(yv, ss)]
            if best is None or np.mean(es) < best[0]:
                _, thr = eer_thr(np.concatenate(yv), np.concatenate(ss))
                best = (float(np.mean(es)), thr, ep, es, {k: v.clone() for k, v in net.state_dict().items()})
        d = os.path.join(ROOT, f'checkpoints_audio_v4_s{seed}'); os.makedirs(d, exist_ok=True)
        torch.save({'state': best[4], 'layer': L, 'mean': mean, 'std': std, 'threshold': best[1], 'epoch': best[2],
                    'trim': True, 'config': 'v4'}, os.path.join(d, 'best_mlp.pt'))
        res.append((seed, best[2], *best[3], best[1]))
        print(f'seed {seed}: epoch {best[2]}, EER ' + ' / '.join(f'{e * 100:.2f}%' for e in best[3]) + f', nguong {best[1]:.4f}', flush=True)
    with open(os.path.join(ROOT, 'reports', 'audio_v4_dev_results.csv'), 'w', newline='') as fh:
        w = csv.writer(fh); w.writerow(['seed', 'epoch', *cols, 'threshold']); w.writerows(res)


def compare():
    from sklearn.metrics import roc_auc_score
    from eval_de24 import mlp_logit
    S = val_sets(); S['a5_cmp'] = a5('cmp'); rows = []
    for ver in ('v3', 'v4'):
        for seed in SEEDS:
            ck = torch.load(os.path.join(ROOT, f'checkpoints_audio_{ver}_s{seed}', 'best_mlp.pt'), map_location='cpu', weights_only=False)
            for n, (X, y) in S.items():
                s = mlp_logit(ck, X); rows.append(dict(ver=ver, seed=seed, tap=n, n=len(y), gia=int(y.sum()), eer=eer_thr(y, s)[0], auc=roc_auc_score(y, s)))
    out = pd.DataFrame(rows); out.round(5).to_csv(os.path.join(ROOT, 'reports', 'audio_v4_vs_v3.csv'), index=False)
    m = out.pivot_table(index='tap', columns='ver', values=['eer', 'auc'], sort=False); show = m.round(4)
    show.columns = [f'{a}_{b}' for a, b in show.columns]; print(out.groupby('tap', sort=False)[['n', 'gia']].first().join(show).to_string())
    e = m['eer']; old = ['asv_dev', 'asv_dev_aug', 'new_val', 'ds_val']
    a = e.loc['a5_cmp', 'v3'] - e.loc['a5_cmp', 'v4'] >= 0.05; b = bool((e.loc[old, 'v4'] <= e.loc[old, 'v3'] + 0.01).all())
    print(f'DIEU KIEN (trung binh 3 seed): (1) EER a5_cmp giam >= 5 diem: {a} | (2) 4 tap cu EER tang <= 1 diem: {b}')
    print('KET LUAN:', 'v4 thay v3 lam ung vien audio (chua dua vao API)' if a and b else 'giu v3, v4 la ket qua am tinh')


if __name__ == '__main__':
    cmd = sys.argv[1] if len(sys.argv) > 1 else ''
    if cmd == 'plan':
        print(plan().groupby(['role', 'attack']).agg(file=('id', 'size'), nguoi=('speaker', 'nunique')).to_string())
    elif cmd in ('feats', 'shortcut', 'train', 'compare'):
        globals()[cmd]()
    else:
        sys.exit(__doc__)
