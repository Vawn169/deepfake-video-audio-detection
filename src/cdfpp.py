"""Celeb-DF++ cho M1 v3 (docs/protocol.md muc 2026-12-06 "M1 v3"). Chi train/kiem dinh, khong cham test.
  plan       doc muc luc zip, chon video theo quy tac -> configs/cdfpp_plan.csv (khong giai nen)
  extract    cat mat tung video doc tu zip (file tam, xoa ngay) -> /mnt/d/datasets/celebdfpp/proc/<role>/<kieu>/<video>/
             + reports/improve/cdfpp_meta.csv
  shortcut   kiem tra loi tat tren anh da cat -> reports/improve/cdfpp_shortcut.csv/.json
  .venv/bin/python src/cdfpp.py plan|extract|shortcut [--limit N]"""
import argparse, hashlib, json, os, re, shutil, subprocess, sys, tempfile, zipfile
from multiprocessing import Pool
import numpy as np, pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ZIP = '/mnt/d/dfdc/Celeb-DF++.zip'
TOP = 'Celeb-DF-v3/'
OUT = '/mnt/d/datasets/celebdfpp/proc'
IMP = os.path.join(ROOT, 'reports', 'improve')
PLAN = os.path.join(ROOT, 'configs', 'cdfpp_plan.csv')
META = os.path.join(IMP, 'cdfpp_meta.csv')
V2_TEST = os.path.join(ROOT, 'data', 'celeb-df-v2', 'List_of_testing_videos.txt')
N_SEL_ID, YT_SEL, CAP = 9, 0.15, dict(train=150, sel=20)
MIN_FREE_D, MIN_FREE_C, GATE = 2e9, 8e9, 0.75
# ban that cat sat mat (muc bo sung 6/12): 3/13 kieu gia cat san la 512, 10/13 la 256; bitrate theo video gia da do
CROP_P512, CROP_RATIO = 3 / 13, (0.48, 0.61)
CROP_KBPS = {256: (60, 90, 180), 512: (125, 330, 990)}
TMP = os.path.join(tempfile.gettempdir(), 'cdfpp_tmp')


def h(s):
    return hashlib.sha256(s.encode()).hexdigest()


def parse(rel):
    """rel = duong dan sau Celeb-DF-v3/ -> (kieu, nhan, tap ID, video dich)."""
    p = rel.split('/'); b = p[-1][:-4]
    if p[0] == 'YouTube-real':
        return 'YouTube-real', 0, set(), None
    if p[0] == 'Celeb-real':
        m = re.fullmatch(r'(id\d+)_(\d{4})', b); return 'Celeb-real', 0, {m.group(1)}, b
    method = p[2]
    m = re.fullmatch(r'(id\d+)_(id\d+)_(\d{4})', b)
    if m:
        return method, 1, {m.group(1), m.group(2)}, f'{m.group(1)}_{m.group(3)}'
    m = re.match(r'(id\d+)_(\d{4})(?:_|$)', b)
    if m:
        return method, 1, {m.group(1)}, f'{m.group(1)}_{m.group(2)}'
    raise ValueError(f'khong doc duoc ID: {rel}')


def test_list(lines):
    return {l.split(' ', 1)[1].strip() for l in lines if l.strip()}


def plan():
    z = zipfile.ZipFile(ZIP)
    names = [i.filename[len(TOP):] for i in z.infolist() if i.filename.endswith('.mp4')]
    t_pp = test_list(z.read(TOP + 'List_of_testing_videos.txt').decode().splitlines())
    t_v2 = test_list(open(V2_TEST).read().splitlines())
    test = t_pp | t_v2
    test_real = {r.split('/')[-1][:-4] for r in test if r.startswith('Celeb-real/')}
    rows = [dict(rel=r, **dict(zip(('method', 'label', 'ids', 'target'), parse(r)))) for r in names]
    d = pd.DataFrame(rows)
    ids = sorted({i for s in d.ids for i in s}, key=lambda i: h(f'cdfpp:{i}'))
    role_id = {i: ('sel' if k < N_SEL_ID else 'train') for k, i in enumerate(ids)}

    def status(r):
        if r.rel in test:
            return 'test_chinh_thuc'
        if r.label == 1 and r.target in test_real:
            return 'dich_la_video_test'
        if r.method == 'YouTube-real':
            return 'sel' if int(h(f'cdfpp:yt:{r.rel.split("/")[-1]}'), 16) / 16 ** 64 < YT_SEL else 'train'
        roles = {role_id[i] for i in r.ids}
        return roles.pop() if len(roles) == 1 else 'lan_phan'
    d['status'] = [status(r) for r in d.itertuples()]
    d['role'] = ''
    for (m, st), g in d[d.status.isin(['train', 'sel'])].groupby(['method', 'status']):
        keep = g.index if g.label.iloc[0] == 0 else sorted(g.index, key=lambda i: h(f'cdfpp:{d.rel[i]}'))[:CAP[st]]
        d.loc[keep, 'role'] = st
    d['ids'] = d.ids.map(lambda s: ' '.join(sorted(s)))
    d['src'] = d.rel; d['c_size'] = 0; d['c_ratio'] = 0.0; d['c_kbps'] = 0
    real = d[(d.label == 0) & (d.role != '')]; extra = []
    for r in real.itertuples():   # muc bo sung 6/12: moi video that them 1 ban cat sat mat, thong so theo SHA-256 cua ten
        u = [int(h(f'cdfpp:crop:{k}:{r.rel}'), 16) / 16 ** 64 for k in range(3)]
        size = 512 if u[0] < CROP_P512 else 256
        kb = CROP_KBPS[size][min(int(u[2] * 3), 2)]
        stem = os.path.splitext(os.path.basename(r.rel))[0]
        extra.append(dict(r._asdict(), rel=f'{r.method}-crop/{stem}__c{size}.mp4', method=f'{r.method}-crop', src=r.rel,
                          c_size=size, c_ratio=round(CROP_RATIO[0] + u[1] * (CROP_RATIO[1] - CROP_RATIO[0]), 4), c_kbps=kb))
    d = pd.concat([d, pd.DataFrame(extra).drop(columns='Index')], ignore_index=True)
    d.to_csv(PLAN, index=False)
    print('ID sel:', sorted(i for i, r in role_id.items() if r == 'sel'))
    print(d.status.value_counts().to_dict())
    print(d[d.role != ''].groupby(['label', 'role']).size().to_dict())
    print(d[d.role != ''].groupby(['method', 'role']).size().unstack(fill_value=0).to_string())


def check_disk():
    if shutil.disk_usage('/mnt/d').free < MIN_FREE_D or shutil.disk_usage('/mnt/c').free < MIN_FREE_C:
        return False
    return True


det = None
zf = None


def work(job):
    sys.path.insert(0, os.path.join(ROOT, 'src'))
    import preprocess_ds as P
    from preprocess import make_detector
    global det, zf
    rel, src, odir, size, ratio, kbps = job
    if os.path.exists(os.path.join(odir, '_done')):
        return dict(rel=rel, status='ok', note='da co')
    if det is None:
        det = make_detector(str(P.ROOT / 'models' / 'blaze_face_short_range.tflite')); zf = zipfile.ZipFile(ZIP)
    os.makedirs(TMP, exist_ok=True); tmp = os.path.join(TMP, f'{os.getpid()}.mp4'); tmp2 = os.path.join(TMP, f'{os.getpid()}_c.mp4')
    try:
        with zf.open(TOP + src) as fs, open(tmp, 'wb') as dst:
            shutil.copyfileobj(fs, dst, 1 << 20)   # zipfile kiem CRC khi doc het
        if size:
            make_crop_video(tmp, tmp2, size, ratio, kbps)
            return dict(rel=rel, **crop_video(tmp2, odir))
        return dict(rel=rel, **crop_video(tmp, odir))
    except Exception as e:
        return dict(rel=rel, status='err', note=repr(e)[:200])
    finally:
        for t in (tmp, tmp2):
            if os.path.exists(t):
                os.remove(t)


def make_crop_video(src, dst, size, ratio, kbps):
    """Ban 'that cat sat mat' (muc bo sung 6/12): khung vuong co dinh quanh mat (trung vi ca video), mat chiem `ratio` canh khung,
    thu ve size x size, nen H.264 `kbps` kbit/s, 25 fps - gan cach cac kieu gia 256/512 xuat video."""
    import cv2
    sys.path.insert(0, os.path.join(ROOT, 'src'))
    import preprocess_ds as P
    frames = P.decode(src)
    bx, _ = P.boxes(frames, det)
    if bx is None:
        raise RuntimeError('khong thay mat (ban cat sat)')
    cx, cy, s = np.median(bx, 0); L = s / (1 + P.MARGIN) / ratio
    x0, y0 = int(round(cx - L / 2)), int(round(cy - L / 2)); x1, y1 = x0 + int(round(L)), y0 + int(round(L))
    h, w = frames.shape[1:3]; pad = max(0, -x0, -y0, x1 - w, y1 - h)
    out = []
    for f in frames:
        g = cv2.copyMakeBorder(f, pad, pad, pad, pad, cv2.BORDER_REPLICATE) if pad else f
        out.append(cv2.resize(g[y0 + pad:y1 + pad, x0 + pad:x1 + pad], (size, size), interpolation=cv2.INTER_AREA))
    del frames
    enc = subprocess.run(['ffmpeg', '-v', 'error', '-y', '-f', 'rawvideo', '-pix_fmt', 'bgr24', '-s', f'{size}x{size}', '-r', '25', '-i', '-',
                          '-c:v', 'libx264', '-b:v', f'{kbps}k', '-preset', 'medium', '-pix_fmt', 'yuv420p', dst], input=np.stack(out).tobytes(), capture_output=True)
    if enc.returncode:
        raise RuntimeError('ghi ban cat sat loi: ' + enc.stderr.decode()[:100])


def crop_video(path, odir):
    import cv2
    import preprocess_ds as P
    w, hh = P.probe(path)
    frames = P.decode(path); n = len(frames)
    if n < P.N:
        raise RuntimeError(f'qua it frame ({n})')
    bx, ndet = P.boxes(frames, det)
    if bx is None:
        raise RuntimeError('khong thay mat')
    idx = [int(k * (n - 1) / (P.N - 1)) for k in range(P.N)]
    blank = np.zeros((P.SIZE, P.SIZE, 3), np.uint8)
    crops = [c if c is not None else blank for c in (P.crop(f, b) for f, b in zip(frames, bx))]
    miss = sum(P.crop(frames[i], bx[i]) is None for i in idx)
    del frames
    os.makedirs(odir, exist_ok=True)
    for k, i in enumerate(idx):
        cv2.imwrite(os.path.join(odir, f'f{k:02d}.jpg'), crops[i], [cv2.IMWRITE_JPEG_QUALITY, 95])
    enc = subprocess.run(['ffmpeg', '-v', 'error', '-y', '-f', 'rawvideo', '-pix_fmt', 'bgr24', '-s', f'{P.SIZE}x{P.SIZE}',
                          '-r', str(P.FPS), '-i', '-', '-c:v', 'libx264', '-crf', '18', '-preset', 'veryfast',
                          '-pix_fmt', 'yuv420p', os.path.join(odir, 'track.mp4')], input=np.stack(crops).tobytes(), capture_output=True)
    if enc.returncode:
        raise RuntimeError('ghi track loi: ' + enc.stderr.decode()[:100])
    open(os.path.join(odir, '_done'), 'w').close()
    return dict(status='ok', raw_w=w, raw_h=hh, n_frames=n, face_ratio=float(np.median(bx[:, 2]) / (1 + P.MARGIN) / min(w, hh)), face_miss=miss, note='')


def out_dir(r):
    return os.path.join(OUT, r.role, r.method, os.path.splitext(os.path.basename(r.rel))[0])


def extract(limit=0, workers=2):
    d = pd.read_csv(PLAN); d = d[d.role.isin(['train', 'sel'])].reset_index(drop=True)
    if limit:
        d = d.groupby('method').head(limit).reset_index(drop=True)
    old = pd.read_csv(META) if os.path.exists(META) and not limit else pd.DataFrame(columns=['rel'])
    done = set(old.rel[old.status == 'ok']) if len(old) else set()
    jobs = [(r.rel, r.src, out_dir(r), int(r.c_size), float(r.c_ratio), int(r.c_kbps)) for r in d.itertuples() if r.rel not in done]
    print(f'can cat {len(jobs)} / {len(d)} video', flush=True)
    rows = [r for r in old.to_dict('records') if r['rel'] in done]; stop = ''
    dst = META if not limit else META.replace('.csv', '_try.csv')
    with Pool(workers) as pool:
        for k, r in enumerate(pool.imap_unordered(work, jobs)):
            rows.append(r)
            if (k + 1) % 100 == 0 or k + 1 == len(jobs):
                pd.DataFrame(rows).to_csv(dst, index=False)
                e = sum(x['status'] != 'ok' for x in rows)
                print(f'{k + 1}/{len(jobs)}  loi {e}  D trong {shutil.disk_usage("/mnt/d").free / 1e9:.1f} GB  C trong {shutil.disk_usage("/mnt/c").free / 1e9:.1f} GB', flush=True)
                if not check_disk():
                    stop = 'het cho trong'; pool.terminate(); break
    pd.DataFrame(rows).to_csv(dst, index=False)
    m = pd.DataFrame(rows).merge(pd.read_csv(PLAN)[['rel', 'method', 'label', 'role']], on='rel')
    print(m.groupby(['role', 'label', 'status']).size().to_dict())
    print('loi theo kieu:', m[m.status != 'ok'].groupby('method').size().to_dict())
    if stop:
        sys.exit(f'DUNG: {stop}')
    print('XONG cat mat')


def load_meta():
    m = pd.read_csv(META).merge(pd.read_csv(PLAN)[['rel', 'method', 'label', 'role']], on='rel')
    m = m[m.status == 'ok'].copy(); m['dir'] = [out_dir(r) for r in m.itertuples()]
    return m.reset_index(drop=True)


def role_frames(m, role):
    g = m[m.role == role]
    return [(os.path.join(r.dir, f'f{k:02d}.jpg'), float(r.label), f'cdfpp/{r.method}/{os.path.basename(r.dir)}') for r in g.itertuples() for k in range(16)]


def img_feats(d):
    import cv2
    f = [cv2.imread(os.path.join(d, f'f{k:02d}.jpg')) for k in range(0, 16, 3)]
    g = [cv2.cvtColor(x, cv2.COLOR_BGR2GRAY) for x in f]
    return dict(sharp=float(np.mean([cv2.Laplacian(x, cv2.CV_64F).var() for x in g])),
                jpeg_kb=float(np.mean([os.path.getsize(os.path.join(d, f'f{k:02d}.jpg')) / 1024 for k in range(16)])),
                bright=float(np.mean([x.mean() for x in g])))


def shortcut():
    from sklearn.ensemble import RandomForestClassifier
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import roc_auc_score
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    m = load_meta()
    with Pool(4) as p:
        f = pd.DataFrame(p.map(img_feats, list(m.dir)))
    m = pd.concat([m, f], axis=1); m.to_csv(os.path.join(IMP, 'cdfpp_feats.csv'), index=False)
    print(m.groupby(['role', 'label']).size().to_dict())
    sets = [('do net', ['sharp']), ('dung luong JPEG', ['jpeg_kb']), ('do sang', ['bright']), ('ti le khung mat', ['face_ratio']),
            ('tat ca anh cat', ['sharp', 'jpeg_kb', 'bright', 'face_ratio']), ('kich thuoc goc (bao kem)', ['raw_w', 'raw_h'])]
    mk = dict(logistic=lambda: make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000, class_weight='balanced')),
              random_forest=lambda: RandomForestClassifier(300, min_samples_leaf=5, random_state=0, n_jobs=4, class_weight='balanced'))
    tr, va = m[m.role == 'train'], m[m.role == 'sel']; rows = []
    for name, cols in sets:
        for mn, fn in mk.items():
            p = fn().fit(tr[cols], tr.label).predict_proba(va[cols])[:, 1]
            rows.append(dict(kieu='TAT CA', dac_trung=name, model=mn, dieu_kien='bao kem' not in name, n=len(va), auc=roc_auc_score(va.label, p)))
            for k in sorted(va.method[va.label == 1].unique()):   # chi mo ta
                s = ((va.label == 0) | (va.method == k)).values
                rows.append(dict(kieu=k, dac_trung=name, model=mn, dieu_kien=False, n=int(s.sum()), auc=roc_auc_score(va.label[s], p[s])))
    out = pd.DataFrame(rows); out.round(4).to_csv(os.path.join(IMP, 'cdfpp_shortcut.csv'), index=False)
    c = out[out.dieu_kien]; print(c.round(4).to_string(index=False))
    print(out[(out.kieu != 'TAT CA') & (out.model == 'random_forest') & (out.dac_trung == 'tat ca anh cat')].round(3).to_string(index=False))
    ok = bool(c.auc.max() < GATE)
    json.dump(dict(dat=ok, auc_max=float(c.auc.max())), open(os.path.join(IMP, 'cdfpp_shortcut.json'), 'w'), indent=1)
    print('KET LUAN:', f'AUC cao nhat {c.auc.max():.4f},', 'DAT -> duoc train' if ok else 'KHONG DAT -> khong train, bao nguoi dung')
    if not ok:
        sys.exit(3)


if __name__ == '__main__':
    ap = argparse.ArgumentParser(); ap.add_argument('cmd', choices=['plan', 'extract', 'shortcut'])
    ap.add_argument('--limit', type=int, default=0); ap.add_argument('--workers', type=int, default=2)
    a = ap.parse_args()
    {'plan': plan, 'extract': lambda: extract(a.limit, a.workers), 'shortcut': shortcut}[a.cmd]()
