"""Gop tieng vao ket luan + M4 (docs/protocol.md muc 2026-12-12). Khong cham test, khong doi API.
Gia khi V-B >= T_vb HOAC TB(z thanh phan hinh) >= T_new HOAC logit tieng >= T_a. Rang buoc nhu select_combo:
bao nham gop 5 mien <= 5% (chi video hoan toan that: yv = 0 va ya != 1), bat V-B val >= API - 3 diem, moi thanh phan tang bat DS >= 5 diem.
  --stage 1: thanh phan hinh {m1, m2, m3} (combo_val_scores.csv)
  --stage 2: them m4 (combo_val_scores_m4.csv)
  -> reports/improve/fusion_selection_stage<n>.csv, fusion_chosen_stage<n>.json"""
import argparse, itertools, json, os, sys
import numpy as np, pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import select_combo as SC
from train_ds_m3 import KIND

ROOT, IMP, EPS = SC.ROOT, SC.IMP, SC.EPS
VT = '/mnt/d/val_tracks'
QS = [round(0.0025 * k, 4) for k in range(21)]   # bao nham gop cua rieng tieng: 0; 0,25%; ...; 5%
CUR = dict(components=['m1', 'm2'], T_vb=0.8342501322428385, T_new=2.3651518599801737)   # API hien tai (configs/combo_api.json)


def load(stage):
    d = pd.read_csv(os.path.join(IMP, 'combo_val_scores_m4.csv' if stage == 2 else 'combo_val_scores.csv'), dtype={'key': str})
    paths = pd.read_csv(os.path.join(IMP, 'combo_parity_gpu.csv')).path
    ds = {os.path.splitext(os.path.basename(p))[0]: p for p in paths if '/deepspeak_v2/val_raw/' in p}
    d['path'] = [ds[k] if s == 'ds_val' else k for s, k in zip(d.set, d.key)]
    a = pd.read_csv(os.path.join(IMP, 'audio_val_scores.csv')).drop_duplicates('path')
    d = d.merge(a, on='path', how='left'); assert d.a_status.notna().all(), 'thieu diem tieng'
    ya = {}
    for n in ('ffpp_val', 'vb_val', 'mavos_val', 'lavdf_dev'):
        m = pd.read_csv(os.path.join(VT, f'{n}_meta.csv')); ya.update(dict(zip(m.path, m.ya)))
    d['ya'] = [ya.get(k, np.nan) if s != 'ds_val' else np.nan for s, k in zip(d.set, d.key)]
    d['pristine'] = (d.yv == 0) & (d.ya != 1)
    return d


def zscores(d, use_m3, stage):
    vb, z = SC.scores(d, use_m3)
    if stage == 2:
        face = (d.status == 'ok').values; ref = ((d.set == 'ds_val') & (d.yv == 0)).values; x = d.m4.values.astype(float); r = x[ref]
        assert np.isfinite(r).all() and r.std(ddof=1) > 1e-6
        z['m4'] = np.where(face, (x - r.mean()) / r.std(ddof=1), np.nan)
    return vb, z


def weights(d):
    st = d.set.values; real = d.pristine.values; w = np.zeros(len(d))
    for src in SC.DOMAINS.values():
        i = (st == src) & real; w[i] += 1 / len(SC.DOMAINS) / i.sum()
    return w


def evaluate(flag, d):
    st = d.set.values; real = d.pristine.values; y = d.yv.values
    fpr = {dom: float(flag[(st == src) & real].mean()) for dom, src in SC.DOMAINS.items()}
    aonly = (d.yv == 0) & (d.ya == 1)
    return dict(fpr_gop=float(np.mean(list(fpr.values()))), bat_ds=float(flag[(st == 'ds_val') & (y == 1)].mean()),
                bat_vb=float(flag[(st == 'vb_val') & (y == 1)].mean()), bat_chi_tieng_gia=float(flag[aonly.values].mean()),
                **{f'fpr_{k}': v for k, v in fpr.items()})


def ta_grid(a, w):
    """Nguong tieng nho nhat sao cho bao nham gop cua rieng tieng <= q."""
    R = np.where((w > 0) & np.isfinite(a))[0]; R = R[np.argsort(-a[R], kind='stable')]; cum = np.cumsum(w[R]); out = {}
    for q in QS:
        over = np.where(cum > q + EPS)[0]
        out[q] = float(np.nextafter(a[R[over[0]]], np.inf)) if len(over) else float(a[R].min())
    return out


def best(vb, new, fa, d, w, min_vb):
    """Nhu select_combo.best, them co tieng fa (luon gop vao) va tap that = video hoan toan that."""
    st = d.set.values; y = d.yv.values
    R = np.where(w > 0)[0]; R = R[np.argsort(-new[R], kind='stable')]
    dsf, vbf = (st == 'ds_val') & (y == 1), (st == 'vb_val') & (y == 1)
    fin = new[np.isfinite(new)]; top = None
    for tv in np.r_[np.unique(vb[np.isfinite(vb)]), np.inf]:
        fv = (vb >= tv) | fa; used = w[fv].sum()
        if used > SC.MAX_FPR + EPS:
            continue
        if len(fin):
            rest = R[~fv[R] & np.isfinite(new[R])]; over = np.where(used + np.cumsum(w[rest]) > SC.MAX_FPR + EPS)[0]
            tn = float(np.nextafter(new[rest[over[0]]], np.inf)) if len(over) else float(fin.min())
        else:
            tn = np.inf
        flag = fv | (new >= tn); bv = flag[vbf].mean()
        if bv < min_vb - EPS:
            continue
        key = (round(float(flag[dsf].mean()), 12), -round(float(w[flag].sum()), 12), float(tv))
        if top is None or key > top[0]:
            top = (key, float(tv), tn, flag)
    return top


def run(d, use_m3, stage):
    vb, z = zscores(d, use_m3, stage); comps = sorted(z); n = len(d); w = weights(d)
    a = np.where(d.a_status.eq('ok').values, d.a_logit.values.astype(float), -np.inf); grid = ta_grid(a, w)
    api_flag = vb >= SC.API_THR; api = evaluate(api_flag, d); min_vb = api['bat_vb'] - SC.MAX_DROP
    res = {}
    for k in range(len(comps) + 1):
        for S in itertools.combinations(comps, k):
            new = SC.combine(z, S, n)
            res[S] = best(vb, new, np.zeros(n, bool), d, w, min_vb)
            top = None
            for q, ta in grid.items():
                r = best(vb, new, a >= ta, d, w, min_vb)
                if r and (top is None or (r[0][0], r[0][1], -q) > (top[0][0], top[0][1], -top[4])):
                    top = (r[0], r[1], r[2], r[3], q, ta)
            res[S + ('tieng',)] = top
    det = {S: (r[0][0] if r else api['bat_ds']) for S, r in res.items()}

    def gain(S):
        return min((det[S] - det[tuple(c for c in S if c != x)] for x in S), default=np.nan) if res[S] else -np.inf

    kind = d.group.map(KIND); rows = []
    def row(name, flag, **kw):
        r = dict(config=name, **evaluate(flag, d))
        for t in ('face-swap', 'lip-sync', 'avatar'):
            i = ((d.set == 'ds_val') & (d.yv == 1) & (kind == t)).values; r[f'bat_{t}'] = float(flag[i].mean())
        r.update(kw); rows.append(r)
    row('API cu (V-B 0,7976)', api_flag, T_vb=SC.API_THR)
    cur = (vb >= CUR['T_vb']) | (SC.combine(z, tuple(CUR['components']), n) >= CUR['T_new'])
    row('API hien tai (V-B+m1+m2, nguong 9/12)', cur, T_vb=CUR['T_vb'], T_new=CUR['T_new'])
    valid = []
    for S, r in res.items():
        name = 'V-B' + ''.join(f'+{c}' for c in S)
        if r is None:
            rows.append(dict(config=name, hop_le=False, ghi_chu='khong co bo nguong dat rang buoc')); continue
        g = gain(S); ok = bool(S) and g >= SC.MIN_GAIN - EPS
        row(name, r[3], T_vb=r[1], T_new=r[2], T_a=r[5] if 'tieng' in S else None, q_tieng=r[4] if 'tieng' in S else None,
            tang_nho_nhat=g, hop_le=ok)
        if ok:
            valid.append(((-r[0][0], len(S), -r[0][1]), S))
    out = pd.DataFrame(rows)
    if valid:
        S = min(valid)[1]; r = res[S]
        ch = dict(components=[c for c in S if c != 'tieng'], audio='tieng' in S, T_vb=r[1], T_new=r[2],
                  T_a=r[5] if 'tieng' in S else None, q_tieng=r[4] if 'tieng' in S else None, **evaluate(r[3], d))
    else:
        ch = dict(components=[], audio=False, note='khong co tap con hop le')
    ch.update(stage=stage, m3_candidate=use_m3, n_video=n, n_that_hoan_toan=int(d.pristine.sum()), api_cu=api,
              api_hien_tai=evaluate(cur, d))
    return out, ch


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--stage', type=int, choices=[1, 2], required=True); a = ap.parse_args()
    d = load(a.stage)
    if a.stage == 2:   # 12/12, nguoi dung chon truoc khi co diem M4: dinh nghia that cu yv = 0 nhu lan chon 30/11
        d['pristine'] = d.yv == 0
    use_m3 = json.load(open(os.path.join(IMP, 'ds_m3_codec.json')))['m3_candidate']
    out, ch = run(d, use_m3, a.stage)
    out.to_csv(os.path.join(IMP, f'fusion_selection_stage{a.stage}.csv'), index=False)
    json.dump(ch, open(os.path.join(IMP, f'fusion_chosen_stage{a.stage}.json'), 'w'), indent=1)
    print('tieng:', d.a_status.value_counts().to_dict(), '| that hoan toan:', int(d.pristine.sum()))
    pd.set_option('display.width', 250); print(out.round(4).to_string(index=False)); print('CHON:', json.dumps(ch, ensure_ascii=False))


if __name__ == '__main__':
    main()
