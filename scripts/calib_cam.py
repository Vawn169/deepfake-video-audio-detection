"""Chon CAM_SCALE cho Grad-CAM tren demo (docs/protocol.md, muc 2026-11-19): FF++ c23 val, frame gia co p >= 0,7163,
CAM_SCALE = phan vi 95 cua max CAM tho tung frame. Cach tinh CAM giong src/api_core.py (features[-1], trong so = trung binh gradient)."""
import glob, json, os, sys
import numpy as np, torch
from PIL import Image
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); sys.path.insert(0, os.path.join(ROOT, 'src'))
from dataset import get_transforms
from model import build_model
from api_core import THRESH_FPR5

dev = 'cuda'
st = torch.load(os.path.join(ROOT, 'checkpoints_video_vb_s44/best_effnet_b0.pt'), map_location=dev, weights_only=False)
m = build_model(pretrained=False).to(dev); m.load_state_dict(st['model_state_dict']); m.eval()
tf = get_transforms(train=False)
store = {}; m.features[-1].register_forward_hook(lambda mod, i, o: store.update(act=o))
files = sorted(f for f in glob.glob(os.path.join(ROOT, 'data/processed/ffpp_c23/val/*/*/*.jpg')) if '/real/' not in f)
P, MX = [], []
for s in range(0, len(files), 64):
    x = torch.stack([tf(Image.open(f).convert('RGB')) for f in files[s:s + 64]]).to(dev)
    logit = m(x).squeeze(1); act = store['act']
    g = torch.autograd.grad(logit.sum(), act)[0]          # mau doc lap (BN eval) nen gradient tung mau dung
    w = g.mean(dim=(2, 3))
    cam = torch.relu((w[:, :, None, None] * act.detach()).sum(1))
    P += torch.sigmoid(logit).tolist(); MX += cam.flatten(1).max(1).values.tolist()
P, MX = np.array(P), np.array(MX)
sel = MX[P >= THRESH_FPR5]
r = dict(n_frames=len(P), n_flagged=int(len(sel)), thresh=THRESH_FPR5, cam_scale_p95=round(float(np.percentile(sel, 95)), 4),
         p50=round(float(np.median(sel)), 4), p05=round(float(np.percentile(sel, 5)), 4),
         unflagged_p50=round(float(np.median(MX[P < THRESH_FPR5])), 4))
print(json.dumps(r, indent=1))
json.dump(r, open(os.path.join(ROOT, 'reports/cam_scale.json'), 'w'), indent=1)
