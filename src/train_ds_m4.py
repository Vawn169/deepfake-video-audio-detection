"""M4 "ca mat theo thoi gian" (docs/protocol.md muc 2026-12-12): giong het M2 (train_ds_m2.py) nhung doc CA khuon mat
tu track.mp4 (224 -> 112x112) thay vi nua duoi. Cung mo hinh, tang cuong, epoch, lr, chon checkpoint theo AUC DS val.
  .venv/bin/python src/train_ds_m4.py --seed 42 --out_dir checkpoints_ds_m4_s42 [--max_batches N] [--resume]"""
import os, random, sys, time
import cv2, numpy as np, torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import train_ds_m2 as M2


def _read_face(path):
    cap = cv2.VideoCapture(path); fr = []
    while True:
        ok, f = cap.read()
        if not ok:
            break
        fr.append(cv2.resize(f, (M2.S, M2.S), interpolation=cv2.INTER_AREA))
    cap.release()
    return np.stack(fr) if fr else np.zeros((0, M2.S, M2.S, 3), np.uint8)


def read_face(path):
    for k in range(6):   # doc /mnt/d qua WSL doi khi loi tam thoi (nhu M2)
        try:
            return _read_face(path)
        except OSError:
            if k == 5:
                raise
            time.sleep(2 ** k)


class TrainFace(M2.Train):   # nhu M2.Train, chi doi ham doc (dinh nghia o cap module de tien trinh con forkserver thay duoc)
    def __getitem__(self, i):
        r = self.df.iloc[i]; m = read_face(os.path.join(r.dir, 'track.mp4')); rng = random.Random()
        if len(m) == 0:
            m = np.zeros((M2.T, M2.S, M2.S, 3), np.uint8)
        s0 = rng.randint(0, max(0, len(m) - M2.T)); c = M2.pad(m[s0:s0 + M2.T])
        return M2.to_tensor(M2.degrade(c, rng)), torch.tensor(float(r.label))


class EvalFace(M2.Eval):
    def __getitem__(self, i):
        r = self.df.iloc[i]; m = read_face(os.path.join(r.dir, 'track.mp4'))
        if len(m) == 0:
            m = np.zeros((M2.T, M2.S, M2.S, 3), np.uint8)
        cl = [M2.to_tensor(M2.pad(m[s:s + M2.T])) for s in M2.starts(len(m), M2.NCLIP)]
        cl += [cl[-1]] * (M2.NCLIP - len(cl))
        return torch.stack(cl), torch.tensor(float(r.label)), len(M2.starts(len(m), M2.NCLIP))


if __name__ == '__main__':
    M2.Train, M2.Eval = TrainFace, EvalFace
    _csv = M2.pd.DataFrame.to_csv
    def to_csv(self, path, *a, **k):   # lich su train ghi file rieng cua M4
        if isinstance(path, str) and 'train_ds_m2_history' in path:
            path = path.replace('train_ds_m2_history', 'train_ds_m4_history')
        return _csv(self, path, *a, **k)
    M2.pd.DataFrame.to_csv = to_csv
    M2.main()
