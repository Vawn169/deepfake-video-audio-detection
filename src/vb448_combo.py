"""V-B 448 lam thanh phan phu trong bo ket hop (docs/protocol.md muc 2026-12-09 toi). Khong train, khong cham test, khong doi API.
  .venv/bin/python src/vb448_combo.py -> reports/improve/vb448c_combo_selection.csv, vb448c_decision.json"""
import json, os, sys
import pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import select_combo as SC
import vb448_check as V

d = V.video_list().merge(pd.read_csv(os.path.join(V.IMP, 'vb448_scores.csv'))[['path', 'vb448']], on='path', how='left')
assert d.vb448[d.status == 'ok'].notna().all()
use_m3 = json.load(open(os.path.join(V.IMP, 'ds_m3_codec.json')))['m3_candidate']
out, ch = SC.run(d, use_m3)
out.to_csv(os.path.join(V.IMP, 'vb448c_combo_selection.csv'), index=False)
print(out.round(4).T.to_string(header=False))
name = 'V-B' + ''.join(f'+{c}' for c in ch['components']); new = float(out.set_index('config').loc[name, 'bat_ds']) if ch['components'] else float('nan')
c1 = 'vb448' in ch['components']; c2 = bool(new >= V.CUR_DS + 0.01 - 1e-12)
dec = dict(chon=ch, cau_hinh=name, bat_ds_moi=new, bat_ds_hien_tai=V.CUR_DS, dk1_co_vb448=c1, dk2_them_1_diem=c2, dat=c1 and c2)
json.dump(dec, open(os.path.join(V.IMP, 'vb448c_decision.json'), 'w'), indent=1, default=float)
print('CHON:', name, json.dumps(ch), f'| bat DS val {new:.4f}')
print('DIEU KIEN:', dict(dk1=c1, dk2=c2))
print('KET LUAN:', 'DAT -> ung vien moi ' + name + ' (doi API la buoc rieng, cho nguoi dung duyet)' if c1 and c2 else 'KHONG DAT -> giu V-B + M1 + M2')
