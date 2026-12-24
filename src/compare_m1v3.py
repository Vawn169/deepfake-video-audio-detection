"""So M1 v3 voi M1 tren kiem dinh, 3 dieu kien dat truoc (docs/protocol.md muc 2026-12-06 "M1 v3"). Khong cham test, khong doi API.
  score    cham M1 v3 tren video cua combo_val_scores.csv; ca M1 lan M1 v3 tren df40_cmp va cdfpp_sel (can GPU)
           -> reports/improve/m1v3_val_scores.csv, m1v3_extra_scores.csv
  decide   ap dung 3 dieu kien (CPU) -> reports/improve/m1v3_compare.csv, m1v3_combo_selection.csv, m1v3_decision.json
  .venv/bin/python src/compare_m1v3.py score && .venv/bin/python src/compare_m1v3.py decide"""
import json, os, sys
from concurrent.futures import ThreadPoolExecutor
import numpy as np, pandas as pd
from sklearn.metrics import roc_auc_score

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import df40
import cdfpp
import select_combo as SC

ROOT, IMP, SEEDS = df40.ROOT, df40.IMP, (42, 43, 44)
BASE = os.path.join(ROOT, 'reports', 'improve', 'combo_val_scores.csv')
F_VAL, F_CMP = os.path.join(IMP, 'm1v3_val_scores.csv'), os.path.join(IMP, 'm1v3_extra_scores.csv')
MIN_OOD, MAX_OOD_DROP, MAX_DS_DROP, MIN_DS_CATCH, EPS = 0.02, 0.01, 0.01, 0.601, 1e-9
NBOOT = 1000


def nets(pattern, dev):
    import torch
    from model import build_model
    out = []
    for s in SEEDS:
        m = build_model(pretrained=False); ck = torch.load(pattern.format(s=s), map_location='cpu', weights_only=False)
        m.load_state_dict(ck['model_state_dict']); out.append(m.to(dev).eval())
    return out


def score_dirs(dirs, groups, dev):
    """groups: ten -> 3 mo hinh. Moi mo hinh: trung binh xac suat cac anh; ghep: trung binh 3 seed (nhu score_combo_val.py)."""
    import torch
    from dataset import get_transforms
    from ds_data import bounded_map
    from score_combo_val import frames, retry
    tf = get_transforms(train=False); rows = []
    with ThreadPoolExecutor(4) as ex, torch.no_grad():
        for k, fr in enumerate(bounded_map(ex, lambda d: retry(frames, d), dirs)):
            r = {}
            if fr:
                x = torch.stack([tf(f) for f in fr]).to(dev)
                with torch.autocast('cuda', enabled=dev == 'cuda'):
                    for name, ns in groups.items():
                        p = [float(torch.sigmoid(n(x).squeeze(1)).float().mean()) for n in ns]
                        r.update({f'{name}_s{s}': v for s, v in zip(SEEDS, p)}, **{name: float(np.mean(p))})
            rows.append(r)
            if (k + 1) % 500 == 0:
                print(f'{k + 1}/{len(dirs)}', flush=True)
    return pd.DataFrame(rows, columns=[c for n in groups for c in [f'{n}_s{s}' for s in SEEDS] + [n]])


def score():
    import torch
    for k in SEEDS:
        assert os.path.exists(os.path.join(ROOT, f'checkpoints_m1v3_s{k}', 'DONE')), f'M1 v3 s{k} chua xong'
    assert torch.cuda.is_available(), 'can GPU'
    v3 = nets(os.path.join(ROOT, 'checkpoints_m1v3_s{s}', 'best_effnet_b0.pt'), 'cuda')
    v1 = nets(os.path.join(ROOT, 'checkpoints_ds_m1_s{s}', 'best_effnet_b0.pt'), 'cuda')
    d = pd.read_csv(BASE, dtype={'key': str}); ok = (d.status == 'ok').values
    r = score_dirs(list(d.dir[ok]), {'m1v3': v3}, 'cuda'); r.index = d.index[ok]
    pd.concat([d[['set', 'key']], r.reindex(d.index)], axis=1).to_csv(F_VAL, index=False)
    c = df40.load_meta(); c = c[c.role == 'cmp'].assign(tap='df40_cmp')[['tap', 'method', 'video', 'label', 'dir']]
    e = cdfpp.load_meta(); e = e[e.role == 'sel'].assign(tap='cdfpp_sel', video=lambda x: x.rel)[['tap', 'method', 'video', 'label', 'dir']]
    c = pd.concat([c, e], ignore_index=True)
    r = score_dirs(list(c.dir), {'m1': v1, 'm1v3': v3}, 'cuda')
    pd.concat([c[['tap', 'method', 'video', 'label']], r], axis=1).to_csv(F_CMP, index=False); print('XONG', len(d), len(c))


def boot(groups, seed=0):
    """groups: danh sach (y, diem M1, diem M1 v3). Khoang 95% cua trung binh (AUC v3 - AUC M1), lay mau lai video trong tung nhom."""
    rng = np.random.default_rng(seed); out = []
    while len(out) < NBOOT:
        ds = []
        for y, a, b in groups:
            i = rng.integers(0, len(y), len(y))
            if y[i].min() == y[i].max():
                break
            ds.append(roc_auc_score(y[i], b[i]) - roc_auc_score(y[i], a[i]))
        if len(ds) == len(groups):
            out.append(np.mean(ds))
    return np.percentile(out, [2.5, 97.5])


def merged():
    d, v = pd.read_csv(BASE, dtype={'key': str}), pd.read_csv(F_VAL, dtype={'key': str})
    assert (d.set == v.set).all() and (d.key == v.key).all(), 'thu tu video khac combo_val_scores.csv'
    ok = d.status == 'ok'; assert v.m1v3[ok].notna().all() and d.m1[ok].notna().all() and v.m1v3[~ok].isna().all()
    return d.assign(m1v3=v.m1v3, **{f'm1v3_s{s}': v[f'm1v3_s{s}'] for s in SEEDS})


def decide():
    d = merged(); c = pd.read_csv(F_CMP, dtype={'video': str}); assert c[['m1', 'm1v3']].notna().all().all()
    G, rows = {}, []

    def add(name, y, g):
        G[name] = (y, g.m1.values, g.m1v3.values); r = dict(tap=name, n=len(y), gia=int(y.sum()))
        for m in ('m1', 'm1v3'):
            r[f'auc_{m}'] = roc_auc_score(y, g[m]); r.update({f'auc_{m}_s{s}': roc_auc_score(y, g[f'{m}_s{s}']) for s in SEEDS})
        r['thay_doi'] = r['auc_m1v3'] - r['auc_m1']; r['ci_lo'], r['ci_hi'] = boot([G[name]]); rows.append(r); return r
    R = {n: add(n, g.yv.values, g) for n in ('ds_val', 'mavos_val', 'lavdf_dev', 'ffpp_val') for g in [d[(d.set == n) & (d.status == 'ok')]]}
    mv = d[(d.set == 'mavos_val') & (d.status == 'ok')]
    for k in sorted(mv.group[mv.yv == 1].unique()):   # chi mo ta; memo la kieu chua thay
        g = mv[(mv.yv == 0) | (mv.group == k)]; add(f'mavos_val/{k}', g.yv.values, g)
    for t in ('df40_cmp', 'cdfpp_sel'):   # chi mo ta
        g = c[c.tap == t]; add(t, g.label.values, g)
    ood = np.mean([R[n]['thay_doi'] for n in ('mavos_val', 'lavdf_dev')]); lo, hi = boot([G['mavos_val'], G['lavdf_dev']])
    rows.append(dict(tap='TB mavos_val + lavdf_dev', thay_doi=ood, ci_lo=lo, ci_hi=hi))
    out = pd.DataFrame(rows); out.to_csv(os.path.join(IMP, 'm1v3_compare.csv'), index=False); print(out.round(4).to_string(index=False))
    # dieu kien 3: quy tac B, C muc 30/11 voi M1 v3 thay M1 (cot m1 trong bang cau hinh la M1 v3)
    use_m3 = json.load(open(os.path.join(ROOT, 'reports', 'improve', 'ds_m3_codec.json')))['m3_candidate']
    sel, ch = SC.run(d.assign(m1=d.m1v3), use_m3)
    sel['config'] = sel.config.str.replace('+m1', '+m1v3', regex=False); ch['components'] = ['m1v3' if x == 'm1' else x for x in ch['components']]
    sel.to_csv(os.path.join(IMP, 'm1v3_combo_selection.csv'), index=False); print(sel.round(4).T.to_string(header=False))
    name = 'V-B' + ''.join(f'+{x}' for x in ch['components']) if ch['components'] else 'API (V-B 0,7976)'
    bat = float(sel.loc[sel.config == name, 'bat_ds'].iloc[0])
    cond = dict(dk1_ngoai_ds=bool(ood >= MIN_OOD - EPS and min(R[n]['thay_doi'] for n in ('mavos_val', 'lavdf_dev')) >= -MAX_OOD_DROP - EPS),
                dk2_ds_val=bool(R['ds_val']['thay_doi'] >= -MAX_DS_DROP - EPS),
                dk3_ket_hop=bool('m1v3' in ch['components'] and bat >= MIN_DS_CATCH - EPS))
    ok = all(cond.values())
    json.dump(dict(dat=ok, dieu_kien=cond, ket_hop_m1v3=ch, bat_ds_val=bat), open(os.path.join(IMP, 'm1v3_decision.json'), 'w'), indent=1)
    print('chon voi M1 v3:', json.dumps(ch), f'| bat DeepSpeak val {bat:.4f}'); print('DIEU KIEN:', cond)
    print('KET LUAN:', 'M1 v3 thay M1 lam UNG VIEN (chua dua vao API)' if ok else 'giu V-B + M1 + M2, ghi M1 v3 la ket qua am tinh')


if __name__ == '__main__':
    cmd = sys.argv[1] if len(sys.argv) == 2 else ''
    if cmd not in ('score', 'decide'):
        sys.exit(__doc__)
    globals()[cmd]()
