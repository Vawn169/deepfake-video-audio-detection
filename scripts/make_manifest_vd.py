"""V-D (docs/protocol.md muc 2026-11-21): manifest du lieu them cho train/val.
GFPGAN: /mnt/d/faceswap/vd/inswapper_128_gfpgan_clip16/{train,val}; TalkingHeadBench: /mnt/d/datasets/talkingheadbench/fake/<cong cu>/{train,val}.
Duong dan tuong doi voi --root /mnt/d.  .venv/bin/python scripts/make_manifest_vd.py"""
import csv, glob, os
D = '/mnt/d'; rows = []
for sp in ('train', 'val'):
    for f in sorted(glob.glob(f'{D}/faceswap/vd/inswapper_128_gfpgan_clip16/{sp}/*.mp4')):
        rows.append([sp, 1, 'insgfpgan', os.path.basename(f)[:-4], os.path.relpath(f, D)])
    for f in sorted(glob.glob(f'{D}/datasets/talkingheadbench/fake/*/{sp}/*.mp4')):
        g = f.split('/')[-3]
        if g == 'additional_dataset':
            continue
        rows.append([sp, 1, f'thb-{g}', os.path.basename(f)[:-4], os.path.relpath(f, D)])
with open('configs/manifest_vd.csv', 'w', newline='') as fh:
    w = csv.writer(fh); w.writerow(['split', 'label', 'method', 'video_id', 'path']); w.writerows(rows)
import collections
print(collections.Counter((r[0], r[2]) for r in rows))
