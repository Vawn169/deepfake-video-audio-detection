"""M3, kiem tra codec (docs/protocol.md muc 2026-11-30, phan A): dac trung SyncNet voi tieng ma hoa lai ngau nhien (nhu audio v3),
da bu do tre AAC 1.024 mau va giu dung do dai tieng goc. Hinh va sync_core.score khong doi. Khong cham test.
  train, val            -> reports/improve/ds_sync_rc_<role>.csv (tieng ma hoa lai)
  mavos_val, lavdf_dev  -> reports/improve/sync_tracks_<tap>.csv (tieng GOC, khung cat /mnt/d/val_tracks)
Luu tam moi 500 video (.part), chay lai thi tiep tuc.
  .venv/bin/python -u src/sync_feats_rc.py --sets val train mavos_val lavdf_dev [--limit N]"""
import argparse, os, sys, time
from concurrent.futures import ThreadPoolExecutor
import numpy as np, pandas as pd, torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import sync_feats_ds as SF
from audio_v3_rc import recode
from ds_data import ds_videos, bounded_map

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
IMP = os.path.join(ROOT, 'reports', 'improve')
AAC_DELAY = 1024   # mau o 16 kHz, do tren 59 file kiem dinh (protocol 30/11)


def retry(fn, *a):
    for k in range(6):   # doc /mnt/d qua WSL doi khi loi tam thoi (nhu M1, M2)
        try:
            return fn(*a)
        except OSError:
            if k == 5:
                raise
            time.sleep(2 ** k)


def load_orig(it):
    crops, aud = retry(SF.load, it['dir'])
    return crops, aud, '', 0


def load_rc(it):
    crops, aud = retry(SF.load, it['dir'])
    w, codec, kb = retry(recode, os.path.join(it['dir'], 'audio.flac'), it['key'])
    if w is None:
        return crops, None, codec, kb
    w = w[AAC_DELAY:] if codec == 'aac' else w
    w = w[:len(aud)] if len(w) >= len(aud) else np.pad(w, (0, len(aud) - len(w)))
    return crops, np.round(np.clip(w, -1, 1) * 32767).astype(np.int16), codec, kb


def items(name):
    if name in ('train', 'val'):
        d = ds_videos(); d = d[d.role == name].sort_values('stem').reset_index(drop=True)
        return pd.DataFrame(dict(key=d.stem.astype(str), dir=d.dir, engine=d.engine, label=d.label)), load_rc, f'ds_sync_rc_{name}'
    m = pd.read_csv(f'/mnt/d/val_tracks/{name}_meta.csv'); m = m[m.status == 'ok'].reset_index(drop=True)
    return pd.DataFrame(dict(key=m.path, dir=m.dir, engine=m.group, label=m.yv)), load_orig, f'sync_tracks_{name}'


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--sets', nargs='+', required=True, choices=['train', 'val', 'mavos_val', 'lavdf_dev'])
    ap.add_argument('--limit', type=int, default=0); a = ap.parse_args(); dev = 'cuda'
    net = SF.S(); net.load_state_dict(torch.load(os.path.join(ROOT, 'models', 'syncnet', 'syncnet_v2.model'), map_location='cpu', weights_only=True))
    net = net.to(dev).eval()
    for name in a.sets:
        df, fn, base = items(name)
        df = df.head(a.limit) if a.limit else df
        dst = os.path.join(IMP, f'{base}{"_try" if a.limit else ""}.csv'); part = dst + '.part'
        if os.path.exists(dst) and not a.limit:
            print(f'{name}: da co {dst}, bo qua', flush=True); continue
        rows = pd.read_csv(part, dtype={'key': str}).to_dict('records') if os.path.exists(part) and not a.limit else []
        assert [r['key'] for r in rows] == list(df.key[:len(rows)]), f'{part} khong khop thu tu'
        todo, t0 = df.iloc[len(rows):].to_dict('records'), time.time()
        print(f'{name}: {len(df)} video, da co {len(rows)}', flush=True)
        with ThreadPoolExecutor(4) as ex:
            for i, (it, (crops, aud, codec, kb)) in enumerate(zip(todo, bounded_map(ex, fn, todo))):
                r = dict(key=it['key'], engine=it['engine'], label=it['label'], codec=codec, kbps=kb)
                if aud is None:
                    s, st = None, 'rc_fail'
                else:
                    with torch.no_grad():
                        s = SF.score(net, crops, aud, dev) if crops is not None and len(crops) >= 25 and len(aud) >= 16000 else None
                    st = 'ok' if s else 'short'
                r.update(status=st, **(s or {})); rows.append(r)
                if (i + 1) % 500 == 0:
                    if not a.limit:
                        pd.DataFrame(rows).to_csv(part + '.tmp', index=False); os.replace(part + '.tmp', part)
                    print(f'{name}: {len(rows)}/{len(df)} ({(i + 1) / (time.time() - t0):.1f} video/s)', flush=True)
        out = pd.DataFrame(rows); out.to_csv(dst, index=False)
        if os.path.exists(part) and not a.limit:
            os.remove(part)
        print(f'XONG {name}: {len(out)} video, {out.status.value_counts().to_dict()}, {time.time() - t0:.0f}s -> {dst}', flush=True)


if __name__ == '__main__':
    main()
