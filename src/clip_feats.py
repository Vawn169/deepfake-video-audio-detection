"""CLIP cho nhanh hinh (docs/protocol.md muc 2026-12-04): trich dac trung anh CLIP ViT-L/14 (giu nguyen, fp16), vector sau chieu
768 chieu, chuan hoa L2 tung anh roi trung binh cac anh mat cua video. Khong cham test.
Tien xu ly nhu CLIPImageProcessor: canh ngan 224 (bicubic), cat giua 224, chuan hoa mean/std cua CLIP.
Video: DeepSpeak train + val (ds_videos), FF++ c23 train + val (preprocess_ffpp), 4 tap kiem dinh khac cua combo_val_scores.csv.
Luu tung doan 1000 video vao <out>/<phan>_<k>.npz (chay tiep duoc: doan da co thi bo qua).
  .venv/bin/python src/clip_feats.py [--limit N --out DIR]"""
import argparse, glob, os, sys, time
from concurrent.futures import ThreadPoolExecutor
import numpy as np, pandas as pd, torch
from PIL import Image
from torchvision import transforms as T

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from ds_data import ds_videos, bounded_map

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
NAME, CACHE, OUT = 'openai/clip-vit-large-patch14', '/mnt/d/hf_cache', '/mnt/d/clip_feats'
FF = os.path.join(ROOT, 'data', 'processed', 'ffpp_c23')
CHUNK, BATCH = 1000, 96
TF = T.Compose([T.Resize(224, interpolation=T.InterpolationMode.BICUBIC), T.CenterCrop(224), T.ToTensor(),
                T.Normalize((0.48145466, 0.4578275, 0.40821073), (0.26862954, 0.26130258, 0.27577711))])


def videos():
    """phan -> danh sach thu muc video. Khong co video test nao."""
    d = ds_videos(); ds = sorted(d.dir[d.role.isin(['train', 'val'])])
    f = pd.read_csv(os.path.join(ROOT, 'reports', 'preprocess_ffpp_c23.csv'), dtype={'video_id': str})
    f = f[f.split.isin(['train', 'val']) & (f.frames_with_face > 0)]
    ff = sorted(os.path.join(FF, s, m, v if '_' in v else v.zfill(3)) for s, m, v in zip(f.split, f.method, f.video_id.str.strip()))
    c = pd.read_csv(os.path.join(ROOT, 'reports', 'improve', 'combo_val_scores.csv'), dtype={'key': str})
    vt = sorted(c.dir[(c.set != 'ds_val') & (c.status == 'ok')])
    assert set(c.dir[(c.set == 'ds_val')]) <= set(ds), 'ds_val cua combo khong nam trong DeepSpeak val'
    return dict(ds=ds, ff=ff, vt=vt)


def frames(d):
    ps = sorted(glob.glob(os.path.join(d, '*.jpg')))
    for k in range(6):   # doc /mnt/d qua WSL doi khi loi tam thoi
        try:
            return torch.stack([TF(Image.open(p).convert('RGB')) for p in ps]) if ps else None
        except OSError:
            if k == 5:
                raise
            time.sleep(2 ** k)


@torch.no_grad()
def embed(model, xs):
    x = torch.cat(xs).to('cuda', torch.float16); e = model(pixel_values=x).image_embeds.float()
    e = e / e.norm(dim=-1, keepdim=True); out, i = [], 0
    for t in xs:
        out.append(e[i:i + len(t)].mean(0).cpu().numpy()); i += len(t)
    return out


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--limit', type=int, default=0); ap.add_argument('--out', default=OUT)
    a = ap.parse_args(); os.makedirs(a.out, exist_ok=True)
    from transformers import CLIPVisionModelWithProjection
    model = CLIPVisionModelWithProjection.from_pretrained(NAME, dtype=torch.float16, cache_dir=CACHE, use_safetensors=True).to('cuda').eval()
    print('mo hinh', NAME, 'ban', getattr(model.config, '_commit_hash', '?'), flush=True)
    V = videos(); print({k: len(v) for k, v in V.items()}, flush=True)
    with ThreadPoolExecutor(6) as ex:
        for part, dirs in V.items():
            dirs = dirs[:a.limit] if a.limit else dirs
            for k in range(0, len(dirs), CHUNK):
                fn = os.path.join(a.out, f'{part}_{k // CHUNK:03d}.npz')
                if os.path.exists(fn):
                    continue
                ds, t0 = dirs[k:k + CHUNK], time.time(); feats, nfr, buf, idx = [None] * len(ds), np.zeros(len(ds), int), [], []
                for j, x in enumerate(bounded_map(ex, frames, ds, depth=24)):
                    if x is None:
                        continue
                    nfr[j] = len(x); buf.append(x); idx.append(j)
                    if sum(len(b) for b in buf) >= BATCH or j == len(ds) - 1:
                        for i, e in zip(idx, embed(model, buf)):
                            feats[i] = e
                        buf, idx = [], []
                if buf:
                    for i, e in zip(idx, embed(model, buf)):
                        feats[i] = e
                F = np.stack([f if f is not None else np.full(768, np.nan, np.float32) for f in feats]).astype(np.float16)
                np.savez(fn + '.tmp.npz', dirs=np.array(ds), feats=F, nfr=nfr); os.replace(fn + '.tmp.npz', fn)
                print(time.strftime('%H:%M:%S'), part, k + len(ds), '/', len(dirs), f'{len(ds) / (time.time() - t0):.1f} video/s,',
                      int((nfr == 0).sum()), 'video khong co anh', flush=True)
    print('XONG', flush=True)


if __name__ == '__main__':
    main()
