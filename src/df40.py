"""M1 v2, du lieu DF40 (docs/protocol.md muc 2026-12-01). Chi CPU, khong tai gi, khong cham test.
Cach doc ID (VIDEO_RE, SKIP_DIRS) chi la mac dinh chat: phai xac nhan o buoc thu (muc 4.1) va ghi protocol truoc khi dung that.
  splits                     in cach chia cap FF++ train / sel / cmp
  inspect <zip> <kieu|real>  chi xem cau truc, dinh dang, kich thuoc, ID trong zip (khong ghi anh)
  extract <zip> <kieu|real> [--delete_zip]   lay anh duoc chon -> OUT/<kieu>/<video>/fXX.jpg + reports/improve/df40_meta_<kieu>.csv
  shortcut                   kiem tra loi tat (ma thoat 3: khong dat, khong train)
  .venv/bin/python src/df40.py <lenh> ..."""
import argparse, collections, hashlib, io, json, os, re, shutil, sys, zipfile
import cv2, numpy as np, pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
IMP = os.environ.get('DF40_IMP', os.path.join(ROOT, 'reports', 'improve'))   # bien moi truong chi de thu code voi du lieu gia lap
OUT = os.environ.get('DF40_OUT', '/mnt/d/datasets/df40/proc')
FS = ['blendface', 'e4s', 'facedancer', 'faceswap', 'fsgan', 'inswap', 'mobileswap', 'simswap', 'uniface']
FR = ['danet', 'facevid2vid', 'fomm', 'hyperreenact', 'lia', 'mcnet', 'MRAA', 'one_shot_free', 'pirender', 'sadtalker', 'tpsm', 'wav2lip']
METHODS = FS + FR
HOLD = ['blendface', 'fsgan', 'pirender', 'lia']
N_CMP, N_SEL = 54, 54                       # so cap FF++ (360 cap train)
CAP = dict(train=120, sel=20, cmp=100)      # so video toi da moi kieu
MIN_TRAIN, MIN_CMP, MAX_DROP = 60, 50, 0.10
NF, SIZE, GATE = 16, 224, 0.75
MIN_FREE = 15e9
VAL_IDS = {i for p in json.load(open(os.path.join(ROOT, 'configs', 'splits', 'val.json'))) for i in p}
TEST_IDS = {i for p in json.load(open(os.path.join(ROOT, 'configs', 'splits', 'test.json'))) for i in p}
MISSING_OK = {'281'}                       # real.zip DF40 khong co video 281 (5/12, nguoi dung chap nhan)
IMG = ('.png', '.jpg', '.jpeg', '.bmp', '.webp')
MAX_MEMBER = 20_000_000
VIDEO_RE = re.compile(r'(\d{3})(?:_(\d{3}))?')   # ten thu muc video: '071' hoac '071_054' (khop toan bo)
YT_RE = re.compile(r'(\d{3})_[A-Za-z0-9_-]{11}_\d+')   # 6/12 nguoi dung duyet cho sadtalker, tpsm, wav2lip
SKIP_DIRS = {'cdf', 'landmarks', 'masks', 'mask'}


def h(s):
    return hashlib.sha256(f'df40:{s}'.encode()).hexdigest()


def hold_methods():
    return sorted(sorted(FS, key=h)[:2] + sorted(FR, key=h)[:2])


def id_roles():
    """ID FF++ train -> train / sel / cmp, chia theo cap."""
    S = {k: json.load(open(os.path.join(ROOT, 'configs', 'splits', f'{k}.json'))) for k in ('train', 'val', 'test')}
    ids = {k: {i for p in v for i in p} for k, v in S.items()}
    assert len(S['train']) == 360 and len(ids['train']) == 720 and not ids['train'] & (ids['val'] | ids['test'])
    r = {}
    for n, p in enumerate(sorted(S['train'], key=lambda p: h(f'{min(p)}_{max(p)}'))):
        for i in p:
            r[i] = 'cmp' if n < N_CMP else 'sel' if n < N_CMP + N_SEL else 'train'
    return r


def index(zf):
    """Thu muc video -> danh sach anh (sap theo ten). Bo qua thu muc trong SKIP_DIRS."""
    v, skipped, odd = collections.defaultdict(list), 0, 0
    for m in zf.infolist():
        if m.is_dir() or not m.filename.lower().endswith(IMG):
            continue
        parts = m.filename.replace('\\', '/').split('/')
        if set(p.lower() for p in parts[:-1]) & SKIP_DIRS:
            skipped += 1; continue
        if len(parts) < 2 or m.file_size > MAX_MEMBER:
            odd += 1; continue
        v['/'.join(parts[:-1])].append(m)
    num = lambda m: [int(t) if t.isdigit() else t for t in re.split(r'(\d+)', os.path.basename(m.filename))]
    return {d: sorted(ms, key=num) for d, ms in v.items()}, skipped, odd


def classify(dirs, roles):
    """Moi thu muc video: ids, vai tro (train/sel/cmp) hoac ly do bo: 'khong_ro_id', 'ngoai_train' (co ID ngoai ca 3 tap FF++),
    'ffpp_val' / 'ffpp_test' (co ID FF++ val / test: bo, khong tinh vao muc 10%), 'lan_phan'."""
    rows = []
    for d in dirs:
        m = VIDEO_RE.fullmatch(d.split('/')[-1]); ids = [x for x in m.groups() if x] if m else []
        if not m and (y := YT_RE.fullmatch(d.split('/')[-1])):   # sadtalker/tpsm/wav2lip: <ID FF++>_<ma YouTube>_<so>, chi lay ID FF++
            ids = [y.group(1)]
        if not ids:
            st = 'khong_ro_id'
        elif any(i not in roles for i in ids):   # 5/12 (nguoi dung duyet): cap co ID FF++ val (khong co ID test) bo rieng, khong tinh vao muc 10%
            # 5/12 lan 2 (nguoi dung duyet "dung inswap, bo video val/test"): cap co ID FF++ test cung bo rieng, khong tinh vao muc 10%
            st = ('ffpp_val' if all(i in roles or i in VAL_IDS for i in ids) else
                  'ffpp_test' if all(i in roles or i in VAL_IDS or i in TEST_IDS for i in ids) else 'ngoai_train')
        else:
            s = {roles[i] for i in ids}; st = s.pop() if len(s) == 1 else 'lan_phan'
        rows.append(dict(dir_zip=d, video=d.split('/')[-1], ids='_'.join(ids), status=st))
    t = pd.DataFrame(rows, columns=['dir_zip', 'video', 'ids', 'status'])
    dup = t[t.status.isin(['train', 'sel', 'cmp']) & t.duplicated('video', keep=False)]
    if len(dup):
        sys.exit(f'DUNG: cung ten video o nhieu thu muc, can xem lai cau truc zip: {dup.dir_zip.head(4).tolist()}')
    return t


def choose(t, method):
    if method == 'real':   # moi ID dung mot video that; can du 720 ID
        s = t[t.status.isin(['train', 'sel', 'cmp'])].copy()
        assert s.ids.str.fullmatch(r'\d{3}').all(), 'anh that phai co dung 1 ID'
        miss = set(id_roles()) - set(s.ids)   # 5/12 nguoi dung chap nhan thieu ID 281 (vai tro sel); thieu ID khac thi van dung
        if miss - MISSING_OK or len(s) != 720 - len(miss):
            sys.exit(f'DUNG: chi co {len(s)}/720 ID FF++ train trong anh that (thieu {sorted(miss)}), hoi nguoi dung')
        return s
    drop = t.status.isin(['khong_ro_id', 'ngoai_train']).mean()
    if drop > MAX_DROP:
        sys.exit(f'DUNG: {method} bi bo {drop:.1%} video vi khong ro ID hoac ID ngoai FF++ (> 10%), hoi nguoi dung')
    t = t.assign(h=[h(f'{method}/{d}') for d in t.dir_zip]).sort_values('h', kind='stable')
    parts = ['cmp'] if method in HOLD else ['train', 'sel']
    s = pd.concat([t[t.status == p].head(CAP[p]) for p in parts]).drop(columns='h')
    n = s.status.value_counts(); need = dict(cmp=MIN_CMP) if method in HOLD else dict(train=MIN_TRAIN)
    for p, k in need.items():
        if n.get(p, 0) < k:
            sys.exit(f'DUNG: {method} chi co {n.get(p, 0)} video {p} (< {k}), hoi nguoi dung')
    return s


def pick(ms):
    return ms if len(ms) <= NF else [ms[int(k * (len(ms) - 1) / (NF - 1))] for k in range(NF)]


def fmt(b):
    return 'png' if b[:4] == b'\x89PNG' else 'jpg' if b[:2] == b'\xff\xd8' else 'webp' if b[8:12] == b'WEBP' else 'khac'


def face_detector():
    from preprocess import make_detector
    return make_detector(os.path.join(ROOT, 'models', 'blaze_face_short_range.tflite'))


def face_ratio(det, img):
    """Canh lon cua khung mat MediaPipe / canh lon cua anh goc; None neu khong thay mat."""
    import mediapipe as mp
    res = det.detect(mp.Image(image_format=mp.ImageFormat.SRGB, data=cv2.cvtColor(img, cv2.COLOR_BGR2RGB)))
    if not res.detections:
        return None
    b = max(res.detections, key=lambda d: d.categories[0].score).bounding_box
    return max(b.width, b.height) / max(img.shape[:2])


def check_disk():
    for p in ('/mnt/c', '/mnt/d'):
        if os.path.isdir(p) and shutil.disk_usage(p).free < MIN_FREE:
            sys.exit(f'DUNG: {p} con duoi 15 GB')


def inspect(path, method):
    roles = id_roles()
    with zipfile.ZipFile(path) as zf:
        v, skipped, odd = index(zf); t = classify(v, roles)
        n = pd.Series([len(x) for x in v.values()], dtype=float)
        print(f'{method}: {len(v)} thu muc video, bo {skipped} anh trong {sorted(SKIP_DIRS)}, {odd} anh la')
        print('trang thai ID:', t.status.value_counts().to_dict()); print('so anh moi video:', n.describe().round(1).to_dict())
        print('thu muc mau:', list(v)[:5]); print('thu muc khong ro ID:', t[t.status == 'khong_ro_id'].dir_zip.head(5).tolist())
        c = collections.Counter()
        for d in list(v)[:: max(1, len(v) // 50)][:50]:
            b = zf.read(v[d][0]); im = cv2.imdecode(np.frombuffer(b, np.uint8), cv2.IMREAD_COLOR)
            c[(fmt(b), None if im is None else im.shape[:2])] += 1
        print('dinh dang, (cao, rong) cua toi da 50 anh:', dict(c))
        print('ten anh mau:', [os.path.basename(m.filename) for m in v[list(v)[0]][:3]] if v else [])


def extract(path, method, delete_zip):
    assert method in METHODS + ['real'] and hold_methods() == sorted(HOLD)
    check_disk(); roles = id_roles(); det = face_detector(); rows = []
    meta = os.path.join(IMP, f'df40_meta_{method}.csv'); dst = os.path.join(OUT, method)
    if os.path.exists(meta):
        sys.exit(f'da co {meta}; khong ghi de')
    if os.path.exists(dst):
        shutil.rmtree(dst)   # ban dang do cua lan truoc (chua co file meta)
    with zipfile.ZipFile(path) as zf:
        v, _, _ = index(zf); t = classify(v, roles); s = choose(t, method)
        print(f'{method}:', t.status.value_counts().to_dict(), '| chon', s.status.value_counts().to_dict(), flush=True)
        for k, r in enumerate(s.itertuples()):
            d = os.path.join(dst, r.video); os.makedirs(d)
            fs, w, hh, fr, miss, sh, kb = set(), [], [], [], 0, [], []
            for i, m in enumerate(pick(v[r.dir_zip])):
                b = zf.read(m)   # ZipFile kiem CRC khi doc het file
                im = cv2.imdecode(np.frombuffer(b, np.uint8), cv2.IMREAD_COLOR)
                if im is None:
                    sys.exit(f'DUNG: khong doc duoc anh {m.filename}')
                fs.add(fmt(b)); hh.append(im.shape[0]); w.append(im.shape[1])
                q = face_ratio(det, im)
                if q is None:
                    miss += 1
                else:
                    fr.append(q)
                p = os.path.join(d, f'f{i:02d}.jpg'); x = cv2.resize(im, (SIZE, SIZE), interpolation=cv2.INTER_AREA)
                if not cv2.imwrite(p, x, [cv2.IMWRITE_JPEG_QUALITY, 95]):
                    sys.exit(f'DUNG: khong ghi duoc {p}')
                sh.append(cv2.Laplacian(cv2.imread(p, 0), cv2.CV_64F).var()); kb.append(os.path.getsize(p) / 1024)
            rows.append(dict(method=method, video=r.video, ids=r.ids, role=r.status, label=int(method != 'real'), dir=d, n=len(sh),
                             fmt='+'.join(sorted(fs)), raw_w=np.mean(w), raw_h=np.mean(hh), face_ratio=np.mean(fr) if fr else np.nan,
                             face_miss=miss, sharp=np.mean(sh), jpeg_kb=np.mean(kb)))
            if (k + 1) % 200 == 0:
                check_disk(); print(f'  {k + 1}/{len(s)}', flush=True)
    out = pd.DataFrame(rows)
    bad = [r.dir for r in out.itertuples() if len([f for f in os.listdir(r.dir) if f.endswith('.jpg')]) != r.n or r.n == 0]
    if bad:
        sys.exit(f'DUNG: thieu anh sau khi ghi, giu zip: {bad[:3]}')
    os.makedirs(IMP, exist_ok=True); out.to_csv(meta + '.tmp', index=False); os.replace(meta + '.tmp', meta)
    print(f'XONG {method}: {len(out)} video, {int(out.n.sum())} anh -> {meta}', flush=True)
    if delete_zip:   # chi dung khi nguoi dung da dong y xoa zip
        os.remove(path); print('da xoa', path)


def load_meta(need_all=True):
    want = METHODS + ['real']; have = [m for m in want if os.path.exists(os.path.join(IMP, f'df40_meta_{m}.csv'))]
    if need_all and have != want:
        sys.exit(f'DUNG: thieu du lieu {sorted(set(want) - set(have))}')
    return pd.concat([pd.read_csv(os.path.join(IMP, f'df40_meta_{m}.csv'), dtype={'video': str, 'ids': str}) for m in have], ignore_index=True)


def role_frames(d, role):
    """Danh sach (duong dan, nhan, ten video) cua mot phan DF40."""
    g = d[d.role == role]
    return [(os.path.join(r.dir, f'f{k:02d}.jpg'), float(r.label), f'df40/{r.method}/{r.video}') for r in g.itertuples() for k in range(r.n)]


def balance(samples):
    """Lap anh that (so nguyen lan + phan thieu theo SHA-256 cua duong dan) cho bang so anh gia. Khong lap anh gia."""
    fake, real = [s for s in samples if s[1] == 1], [s for s in samples if s[1] == 0]
    assert real and len(fake) >= len(real), 'anh that nhieu hon anh gia: ngoai quy tac, hoi nguoi dung'
    k, rem = divmod(len(fake), len(real))
    key = lambda s: h('/'.join(s[0].replace('\\', '/').split('/')[-3:]))   # <kieu>/<video>/<anh>, khong phu thuoc thu muc goc
    return fake + real * k + sorted(real, key=key)[:rem]


def shortcut():
    from sklearn.ensemble import RandomForestClassifier
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import roc_auc_score
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    d = load_meta(); print(d.groupby(['role', 'label']).size().to_dict())
    fm = {m: sorted(set(g.fmt)) for m, g in d.groupby('method')}; same = all(x == fm['real'] for x in fm.values())
    print('dinh dang:', fm, '-> giong nhau' if same else '-> KHAC NHAU'); rows = []
    miss = d.groupby('method')[['face_miss', 'n']].sum(); print('ti le anh khong thay mat:', (miss.face_miss / miss.n).round(4).to_dict())
    sets = [('kich thuoc goc', ['raw_w', 'raw_h']), ('cach cat (ti le khung mat)', ['face_ratio']),
            ('do net', ['sharp']), ('dung luong JPEG', ['jpeg_kb']), ('do net + JPEG', ['sharp', 'jpeg_kb'])]
    mk = dict(logistic=lambda: make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000)),
              random_forest=lambda: RandomForestClassifier(300, min_samples_leaf=5, random_state=0, n_jobs=4))
    for name, cols in sets:
        g = d.dropna(subset=cols); tr, va = g[g.role == 'train'], g[g.role != 'train']
        if tr.label.nunique() < 2 or va.label.nunique() < 2:   # khong du du lieu de kiem tra: coi la khong dat
            rows.append(dict(kieu='TAT CA', dac_trung=name, model='khong kiem tra duoc', dieu_kien=True, n=len(va), auc=1.0)); continue
        for mn, f in mk.items():
            p = f().fit(tr[cols], tr.label).predict_proba(va[cols])[:, 1]
            rows.append(dict(kieu='TAT CA', dac_trung=name, model=mn, dieu_kien=True, n=len(va), auc=roc_auc_score(va.label, p)))
            for m in METHODS:   # chi mo ta
                k = ((va.label == 0) | (va.method == m)).values
                if (va.method == m).any():
                    rows.append(dict(kieu=m, dac_trung=name, model=mn, dieu_kien=False, n=int(k.sum()), auc=roc_auc_score(va.label[k], p[k])))
    out = pd.DataFrame(rows); out.round(4).to_csv(os.path.join(IMP, 'df40_shortcut.csv'), index=False)
    c = out[out.dieu_kien]; print(c.round(4).to_string(index=False)); ok = same and c.auc.max() < GATE
    json.dump(dict(dat=bool(ok), dinh_dang_giong_nhau=bool(same), auc_max=float(c.auc.max())), open(os.path.join(IMP, 'df40_shortcut.json'), 'w'), indent=1)
    print('KET LUAN:', f'AUC cao nhat {c.auc.max():.4f},', 'DAT -> duoc train (khi nguoi dung dong y)' if ok else 'KHONG DAT -> khong train, bao nguoi dung')
    if not ok:
        sys.exit(3)


def main():
    ap = argparse.ArgumentParser(); sp = ap.add_subparsers(dest='cmd', required=True)
    sp.add_parser('splits'); sp.add_parser('shortcut')
    for c in ('inspect', 'extract'):
        p = sp.add_parser(c); p.add_argument('zip'); p.add_argument('method', choices=METHODS + ['real'])
        if c == 'extract':
            p.add_argument('--delete_zip', action='store_true')
    a = ap.parse_args()
    if a.cmd == 'splits':
        print('so ID moi phan:', dict(collections.Counter(id_roles().values())), '| kieu giu rieng:', hold_methods())
    elif a.cmd == 'inspect':
        inspect(a.zip, a.method)
    elif a.cmd == 'extract':
        extract(a.zip, a.method, a.delete_zip)
    else:
        shortcut()


if __name__ == '__main__':
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    main()
