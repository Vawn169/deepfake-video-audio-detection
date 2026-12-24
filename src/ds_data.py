"""DeepSpeak v2 da xu ly (src/preprocess_ds.py) -> danh sach video theo vai tro train / val / test (configs/deepspeak_split.csv).
Bo 173 video doi mat cheo nguoi giua train va kiem dinh (protocol 2026-11-24)."""
import glob, os
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PROC = '/mnt/d/datasets/deepspeak_v2/proc'


def ds_videos():
    """Can sys.path chua src/. DataFrame: dir, engine, label (1 gia), role, acfg (audio-config; 'real' cho video that), stem."""
    from segment_scores import ds_annotations
    F, R = ds_annotations()
    sp = pd.read_csv(os.path.join(ROOT, 'configs', 'deepspeak_split.csv')); rmap = dict(zip(sp.identity, sp.role))
    F['rsrc'] = F['identity-source'].map(rmap)
    cross = set(F.file[(F.role != 'test') & (F.rsrc != F.role)].str.replace('.mp4', '', regex=False))
    info = {f.replace('.mp4', ''): (r, c) for f, r, c in zip(F.file, F.role, F['audio-config'])}
    info.update({f.replace('.mp4', ''): (r, 'real') for f, r in zip(R['video-file'], R.role)})
    rows = []
    for d in glob.glob(os.path.join(PROC, '*', '*', '*', '_done')):
        d = os.path.dirname(d); stem = os.path.basename(d); eng = os.path.basename(os.path.dirname(d))
        if stem not in info or stem in cross:
            continue
        r, c = info[stem]
        rows.append(dict(dir=d, engine=eng, label=int(eng != 'real'), role=r, acfg=c, stem=stem))
    return pd.DataFrame(rows)


def bounded_map(ex, fn, items, depth=8):
    """Nhu ex.map nhung chi nap truoc toi da `depth` phan tu, giu dung thu tu. ex.map gui het moi viec ngay tu dau,
    ket qua don vao RAM khi GPU cham hon -> sync_feats_ds bi tat 25/11 04:22 (ma 137)."""
    from collections import deque
    it, q = iter(items), deque()
    for x in it:
        q.append(ex.submit(fn, x))
        if len(q) >= depth:
            break
    while q:
        yield q.popleft().result()
        nxt = next(it, _END)
        if nxt is not _END:
            q.append(ex.submit(fn, nxt))


_END = object()
