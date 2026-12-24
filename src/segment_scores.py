"""Buoc 1-2 cai thien (docs/protocol.md, muc 2026-11-18): trich diem theo doan cho video (tung frame) va audio (tung cua so).
Khong chon gi o day; chon cach gop o src/select_agg.py.
  .venv/bin/python src/segment_scores.py --sets ffpp_val vb_val mavos_val lavdf_dev asv_dev
Ket qua: /mnt/d/seg_scores/<tap>_meta.csv, <tap>_video.csv.gz (moi frame co mat), <tap>_audio.csv.gz (moi cua so)."""
import argparse, collections, os, sys, time, threading
from concurrent.futures import ThreadPoolExecutor
import cv2, numpy as np, pandas as pd, torch
import mediapipe as mp
from PIL import Image

HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)
from eval_de24 import N_FRAMES, MARGIN, SIZE, load_audio, w2v_layers, mlp_logit, make_detector, crop_face, get_transforms, build_model
from audio_common import trim, MAXLEN, SR

OUT = '/mnt/d/seg_scores'
D = '/mnt/d/datasets'
FPS_S, MAX_DENSE, HOP = 4, 96, SR   # 4 frame/giay, toi da 96 frame; cua so audio buoc 1 giay
VCK = [f'checkpoints_video_vb_s{s}/best_effnet_b0.pt' for s in (42, 43, 44)]
if '--family' in sys.argv and sys.argv[sys.argv.index('--family') + 1] == 'vd':   # 22/11: V-D, chi video, chi 16 frame, ket qua /mnt/d/seg_scores_vd
    VCK = [f'checkpoints_video_vd_s{s}/best_effnet_b0.pt' for s in (42, 43, 44)]; OUT = '/mnt/d/seg_scores_vd'
U16_ONLY = '--family' in sys.argv
ACK = [f'checkpoints_audio_v2c_s{s}/best_mlp.pt' for s in (42, 43, 44)]


def sets(name):
    """Cot: path, yv, ya, y, group (nhan NaN = khong dung cho nhanh do)."""
    nan = np.nan
    if name in ('ffpp_val', 'ffpp_test'):
        m = pd.read_csv(os.path.join(ROOT, 'configs', 'manifest_ffpp_c23.csv'))
        m = m[m.split == name.split('_')[1]]
        return pd.DataFrame(dict(path=[os.path.join(ROOT, 'data', 'ff', p) for p in m.path], yv=m.label.values, ya=nan,
                                 y=m.label.values, group=m.method.values))
    if name in ('vb_val', 'vb_test'):
        m = pd.read_csv(os.path.join(ROOT, 'configs', 'manifest_vb.csv'))
        m = m[m.split == name.split('_')[1]]
        return pd.DataFrame(dict(path=[os.path.join('/mnt/d/faceswap/vb', p) for p in m.path], yv=m.label.values, ya=nan,
                                 y=m.label.values, group=m.method.values))
    if name == 'mavos_val':
        m = pd.read_csv(os.path.join(ROOT, 'configs', 'mavos_validation_subset.csv'))
        return pd.DataFrame(dict(path=[os.path.join(D, 'mavos_dd', p) for p in m.video_path], yv=m.video_fake.astype(int),
                                 ya=m.audio_fake.astype(int), y=(m.label == 'fake').astype(int), group=m.generative_method))
    if name == 'lavdf_dev':
        m = pd.read_csv(os.path.join(ROOT, 'configs', 'lavdf_dev_subset.csv'))
        g = np.where(m.modify_video & m.modify_audio, 'both_modified', np.where(m.modify_video, 'visual_modified',
                     np.where(m.modify_audio, 'audio_modified', 'real')))
        return pd.DataFrame(dict(path=[os.path.join(D, 'lavdf', 'extracted', 'LAV-DF', f) for f in m.file], yv=m.modify_video.astype(int),
                                 ya=m.modify_audio.astype(int), y=(m.modify_video | m.modify_audio).astype(int), group=g))
    if name == 'asv_dev':
        base = os.path.join(ROOT, 'data', 'asvspoof2019_LA', 'LA')
        p = pd.read_csv(os.path.join(base, 'ASVspoof2019_LA_cm_protocols', 'ASVspoof2019.LA.cm.dev.trl.txt'), sep=' ', header=None)
        p = p.iloc[np.sort(np.random.default_rng(0).choice(len(p), 2000, replace=False))]
        y = (p[4] == 'spoof').astype(int).values
        return pd.DataFrame(dict(path=[os.path.join(base, 'ASVspoof2019_LA_dev', 'flac', f + '.flac') for f in p[1]], yv=nan, ya=y, y=y,
                                 group=p[3].values))
    if name == 'celebdf':
        m = pd.read_csv(os.path.join(ROOT, 'configs', 'celebdf_test_subset.csv'))
        return pd.DataFrame(dict(path=[os.path.join(ROOT, 'data', 'celeb-df-v2', p) for p in m.path], yv=m.is_fake.values, ya=nan,
                                 y=m.is_fake.values, group=m.source_dir.values))
    if name in ('R1', 'R2', 'R4'):
        m = pd.read_csv(os.path.join(ROOT, 'configs', f'realworld_{name}.manifest.csv'))
        lab = m.label.values
        return pd.DataFrame(dict(path=m.path, yv=lab if name != 'R4' else nan, ya=lab, y=lab, group=m.source.values))
    if name == 'thb_test':   # 20/11 buoc 5: TalkingHeadBench test (gia) + 140 video that FF++ c23 test (protocol 2026-11-20); ya=0: tieng lai la tieng that, chi de cham mo ta
        import glob
        fk = sorted(glob.glob(os.path.join(D, 'talkingheadbench', 'fake', '*', 'test', '*.mp4')) +
                    glob.glob(os.path.join(D, 'talkingheadbench', 'fake', 'additional_dataset', '*', '*.mp4')))
        gf = [f.split('/')[-2] if '/additional_dataset/' in f else f.split('/')[-3] for f in fk]
        m = pd.read_csv(os.path.join(ROOT, 'configs', 'manifest_ffpp_c23.csv')); m = m[(m.split == 'test') & (m.label == 0)]
        path = fk + [os.path.join(ROOT, 'data', 'ff', q) for q in m.path]
        n = len(fk)
        return pd.DataFrame(dict(path=path, yv=[1] * n + [0] * len(m), ya=[0] * n + [nan] * len(m), y=[1] * n + [0] * len(m), group=gf + ['ffpp_real'] * len(m)))
    if name == 'vb_call_test':   # 22/11 V-D: ban nen cuoc goi cua V-B test (gia) + 140 that FF++ test nen cuoc goi, nhu eval_vb.py
        m = pd.read_csv(os.path.join(ROOT, 'configs', 'manifest_vb.csv')); m = m[m.split == 'test']
        r = pd.read_csv(os.path.join(ROOT, 'configs', 'manifest_ffpp_c23.csv')); r = r[(r.split == 'test') & (r.label == 0)]
        path = [os.path.join('/mnt/d/faceswap/vb_call', p) for p in m.path] + \
               [os.path.join('/mnt/d/faceswap/vb_call', 'real', 'test', os.path.basename(q)) for q in r.path]
        return pd.DataFrame(dict(path=path, yv=[1] * len(m) + [0] * len(r), ya=nan, y=[1] * len(m) + [0] * len(r),
                                 group=list(m.method) + ['ffpp_real'] * len(r)))
    if name == 'commons12':   # 12 clip Commons (minh hoa, khong tinh so lieu chinh); nhan khong dung, chi lay diem
        import glob
        fk = sorted(glob.glob(os.path.join(D, 'commons_ai', '*.webm')))
        return pd.DataFrame(dict(path=fk, yv=[1] * len(fk), ya=nan, y=[1] * len(fk), group=[os.path.basename(f) for f in fk]))
    if name == 'ds_test':   # 25/11 DeepSpeak v2 test (protocol 2026-11-24, buoc 0): file goc trong test_raw; ya=1 khi giong TTS
        F, R = ds_annotations(); dsr = '/mnt/d/datasets/deepspeak_v2/test_raw'
        F = F[F.role == 'test']; R = R[R.role == 'test']
        path = [os.path.join(dsr, e, f) for e, f in zip(F.engine, F.file)] + [os.path.join(dsr, 'real', f) for f in R['video-file']]
        ya = [int(c != 'real') for c in F['audio-config']] + [0] * len(R)
        return pd.DataFrame(dict(path=path, yv=[1] * len(F) + [0] * len(R), ya=ya, y=[1] * len(F) + [0] * len(R),
                                 group=list(F.engine) + ['real'] * len(R)))
    if name.startswith('ood_'):   # MAVOS-DD, AV-Deepfake1M, LAV-DF, SocialDF nhu eval_ood.py
        from eval_ood import manifest
        d = manifest(name[4:])
        return d[['path', 'yv', 'ya', 'y', 'group']]
    raise ValueError(name)


def ds_annotations():
    """Nhan DeepSpeak v2 + vai tro (configs/deepspeak_split.csv). Cot file = ten file THUC TE tren dia: vai video HelloMeme
    co duoi ten khac annotations -> ghep theo engine + recording-source + recording-target (protocol 2026-11-24)."""
    import glob
    from huggingface_hub import hf_hub_download
    g = lambda f: pd.read_csv(hf_hub_download('faridlab/deepspeak_v2', f, repo_type='dataset'))
    sp = pd.read_csv(os.path.join(ROOT, 'configs', 'deepspeak_split.csv')); role = dict(zip(sp.identity, sp.role))
    F, R = g('annotations-fake.csv'), g('annotations-real.csv')
    F['role'] = F['identity-target'].map(role); R['role'] = R['identity'].map(role)
    disk = {}
    for f in glob.glob('/mnt/d/datasets/deepspeak_v2/*/hellomeme/*.mp4') + glob.glob('/mnt/d/datasets/deepspeak_v2/proc/*/hellomeme/*'):
        b = os.path.basename(f).replace('.mp4', ''); disk['-'.join(b.split('-')[:3])] = b + '.mp4'
    F['file'] = [disk.get('-'.join(f.replace('.mp4', '').split('-')[:3]), f) if e == 'hellomeme' else f
                 for f, e in zip(F['video-file'], F.engine)]
    return F, R


def frame_plan(total, fps):
    u16 = {int(i * (total - 1) / (N_FRAMES - 1)) for i in range(N_FRAMES)}
    if fps and fps > 0:
        dense = [int(round(t * fps)) for t in np.arange(0, total / fps, 1 / FPS_S)]
        dense = [i for i in dense if i < total]
    else:
        dense = []
    if len(dense) > MAX_DENSE:
        dense = [int(i) for i in np.linspace(0, total - 1, MAX_DENSE)]
    if U16_ONLY:
        dense = []
    return sorted(u16 | set(dense)), u16


def face_frames(det, path):
    """[(frame_idx, t, la_16_frame_cu, PIL)] cho frame co mat, cat mat nhu eval_de24.face_crops."""
    cap = cv2.VideoCapture(path); total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)); fps = cap.get(cv2.CAP_PROP_FPS)
    out, n_plan = [], 0
    if total > 0:
        plan, u16 = frame_plan(total, fps); n_plan = len(plan); want = set(plan); i = 0
        while i <= plan[-1]:
            if i not in want:
                if not cap.grab():
                    break
                i += 1; continue
            ok, frame = cap.read(); i += 1
            if not ok:
                break
            res = det.detect(mp.Image(image_format=mp.ImageFormat.SRGB, data=cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)))
            if not res.detections:
                continue
            face = crop_face(frame, max(res.detections, key=lambda d: d.categories[0].score), MARGIN, SIZE)
            if face is None:
                continue
            _, buf = cv2.imencode('.jpg', face, [cv2.IMWRITE_JPEG_QUALITY, 95])
            out.append((i - 1, (i - 1) / fps if fps else np.nan, (i - 1) in u16,
                        Image.fromarray(cv2.cvtColor(cv2.imdecode(buf, cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB))))
    cap.release()
    return out, n_plan, (total / fps if fps else np.nan)


def windows(w):
    w = trim(w)
    if len(w) < 400:   # nhu API (MIN_SAMPLES): con duoi 400 mau sau khi cat im lang thi khong cham (R2 r1_037)
        return []
    if len(w) <= MAXLEN:
        return [(0.0, w)]
    starts = list(range(0, len(w) - MAXLEN + 1, HOP))
    if starts[-1] != len(w) - MAXLEN:
        starts.append(len(w) - MAXLEN)
    return [(s / SR, w[s:s + MAXLEN]) for s in starts]


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--sets', nargs='+', required=True); ap.add_argument('--limit', type=int); ap.add_argument('--family', default='vb')
    a = ap.parse_args()
    os.makedirs(OUT, exist_ok=True)
    dev = 'cuda'
    vm = []
    for ck in VCK:
        st = torch.load(os.path.join(ROOT, ck), map_location=dev, weights_only=False)
        m = build_model(pretrained=False).to(dev); m.load_state_dict(st['model_state_dict']); m.eval(); vm.append(m)
    ac = [] if U16_ONLY else [torch.load(os.path.join(ROOT, ck), map_location='cpu', weights_only=False) for ck in ACK]
    from transformers import Wav2Vec2Model
    w2v = None if U16_ONLY else Wav2Vec2Model.from_pretrained(os.path.join(ROOT, 'models', 'wav2vec2-base')).to(dev).eval()
    tf = get_transforms(train=False); local = threading.local()

    for name in a.sets:
        df = sets(name)
        if a.limit:
            df = df.head(a.limit)
        if os.path.exists(os.path.join(OUT, f'{name}_meta.csv')) and not a.limit:
            sys.exit(f'{name}: da co ket qua, khong chay lai')
        miss = [p for p in df.path if not os.path.exists(p)]
        if miss:
            sys.exit(f'{name}: thieu {len(miss)} file, vd {miss[:3]}')
        do_v, do_a = df.yv.notna().any(), df.ya.notna().any() and not U16_ONLY

        def load(p):
            if not hasattr(local, 'det'):
                local.det = make_detector(os.path.join(ROOT, 'models', 'blaze_face_short_range.tflite'))
            fr = face_frames(local.det, p) if do_v else ([], 0, np.nan)
            return fr, (load_audio(p) if do_a else None)

        def bounded(ex, paths, k=12):
            q = collections.deque()
            for p in paths:
                q.append(ex.submit(load, p))
                if len(q) >= k:
                    yield q.popleft().result()
            while q:
                yield q.popleft().result()

        vrows, arows, meta, t0 = [], [], [], time.time()
        print(f'{name}: {len(df)} file (video {do_v}, audio {do_a})', flush=True)
        with ThreadPoolExecutor(4) as ex:
            for k, ((frames, n_plan, dur), w) in enumerate(bounded(ex, df.path)):
                if frames:
                    x = torch.stack([tf(f[3]) for f in frames]).to(dev)
                    with torch.no_grad(), torch.autocast(dev):
                        ps = [torch.sigmoid(m(x).squeeze(1)).float().cpu().numpy() for m in vm]
                    for j, f in enumerate(frames):
                        vrows.append((k, f[0], round(f[1], 3), int(f[2]), *[round(float(p[j]), 6) for p in ps]))
                nwin = 0
                if w is not None:
                    for ts, win in windows(w):
                        feats = w2v_layers(w2v, win, False, dev)[None]
                        arows.append((k, round(ts, 3), *[round(float(mlp_logit(c, feats)[0]), 5) for c in ac])); nwin += 1
                meta.append((k, n_plan, len(frames), sum(f[2] for f in frames), w is not None, nwin, round(dur, 3) if dur == dur else np.nan))
                if k % 200 == 0:
                    print(f'  {k}/{len(df)}  {(k + 1) / (time.time() - t0):.2f} file/s', flush=True)
        md = pd.DataFrame(meta, columns=['i', 'n_plan', 'n_face', 'n_face16', 'has_audio', 'n_win', 'dur'])
        md = pd.concat([df.reset_index(drop=True), md.drop(columns='i')], axis=1)
        suf = '' if not a.limit else '_try'
        pd.DataFrame(vrows, columns=['i', 'frame', 't', 'u16', 'p42', 'p43', 'p44']).to_csv(os.path.join(OUT, f'{name}{suf}_video.csv.gz'), index=False)
        pd.DataFrame(arows, columns=['i', 't', 'l42', 'l43', 'l44']).to_csv(os.path.join(OUT, f'{name}{suf}_audio.csv.gz'), index=False)
        md.to_csv(os.path.join(OUT, f'{name}{suf}_meta.csv'), index=False)
        print(f'XONG {name}: {len(df)} file, {len(vrows)} frame co mat, {len(arows)} cua so audio, {time.time() - t0:.0f}s', flush=True)


if __name__ == '__main__':
    main()
