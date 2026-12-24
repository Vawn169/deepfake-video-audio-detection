"""Audio v4: tai ASVspoof 5 train + dev tu Zenodo 14498691 (ODC-By), khong tai eval. 8 ket noi, moi yeu cau 1 doan 32 MB, tai tiep duoc
(<file>.part + <file>.chunks), kiem MD5 cua Zenodo, luon chua >= 12 GB trong tren D:. Xong phan nao tao <file>.ok (loi: <file>.fail).
  .venv/bin/python -I -u src/audio_v4_dl.py"""
import hashlib, json, os, shutil, sys, threading, time, urllib.error, urllib.request
from concurrent.futures import ThreadPoolExecutor

D, FD = '/mnt/d/datasets/asvspoof5', '/mnt/d/audio_feats_v2'
URL = 'https://zenodo.org/api/records/14498691/files/{}/content'
CH, CONN, RESERVE, TRIES = 32 << 20, 8, 12_000_000_000, 30
PARTS = [('T_aa', 7522498560, 'b0cc86b14826a7701b52aad4f53daf9c'), ('T_ab', 7489587200, 'd05be3f4be7a343fdbdd0ed29fdff2e1'),
         ('T_ac', 7497256960, '70d1ba4ad75a20aef3dae541fbd321e3'), ('T_ad', 7509688320, 'c9bb56af2cc410d98338d74babcb95c9'),
         ('T_ae', 7482521600, 'a3969816982f3e52300d6147ad796df7'), ('D_aa', 6647265280, 'df0be44957623991028cce59792beb17'),
         ('D_ab', 6641459200, '1e8cd685d89b64502692f1bcf1a13db3'), ('D_ac', 6771660800, '5e0031f08c30e4bdbf0c59f91b2d662b')]
hold = [0.0]   # Zenodo bao 429/503: moi ket noi cung cho den thoi diem nay


def log(*a):
    print(time.strftime('%H:%M:%S'), *a, flush=True)


def fetch(name, size, k):
    s, e = k * CH, min((k + 1) * CH, size) - 1
    for t in range(TRIES):
        while time.time() < hold[0]:
            time.sleep(5)
        try:
            req = urllib.request.Request(URL.format(name), headers={'Range': f'bytes={s}-{e}', 'User-Agent': 'dataset-downloader'})
            with urllib.request.urlopen(req, timeout=60) as r:
                if r.status != 206 or r.headers.get('Content-Range', '').replace(' ', '') != f'bytes{s}-{e}/{size}':
                    raise OSError(f'tra loi la: {r.status} {r.headers.get("Content-Range")}')
                b = r.read()
            if len(b) != e - s + 1:
                raise OSError(f'thieu byte {len(b)}')
            return b
        except urllib.error.HTTPError as ex:
            err = ex
            if ex.code in (429, 503):
                ra = ex.headers.get('Retry-After', ''); w = max(60, int(ra) if ra.isdigit() else 60)
                hold[0] = max(hold[0], time.time() + w); log(f'Zenodo bao {ex.code}, cho {w} s'); continue
        except Exception as ex:   # mang loi tam thoi
            err = ex
        time.sleep(min(60, 2 ** t))
    raise RuntimeError(f'{name} doan {k}: {err!r}')


def get(name, size):
    part, side = os.path.join(D, name + '.part'), os.path.join(D, name + '.chunks')
    n = (size + CH - 1) // CH
    if os.path.exists(side):
        done = set(json.load(open(side)))
    else:   # ban tai do bang curl: lien tuc tu dau
        have = os.path.getsize(part) if os.path.exists(part) else 0
        done = set(range(n)) if have == size else set(range(min(have // CH, n)))
    todo = [k for k in range(n) if k not in done]; left = sum(min(CH, size - k * CH) for k in todo)
    while shutil.disk_usage(D).free < left + RESERVE:
        time.sleep(60)
    log(f'tai {name}: con {left / 1e9:.2f} GB / {size / 1e9:.2f} GB')
    if not os.path.exists(part):
        open(part, 'wb').close()
    lock, t0, got, last = threading.Lock(), time.time(), [0], [time.time()]
    fd = os.open(part, os.O_WRONLY)

    def one(k):
        b = fetch(name, size, k)
        with lock:
            os.lseek(fd, k * CH, os.SEEK_SET); v = memoryview(b)
            while v:
                v = v[os.write(fd, v):]
            os.fsync(fd); done.add(k); got[0] += len(b)
            with open(side + '.tmp', 'w') as f:
                json.dump(sorted(done), f)
            os.replace(side + '.tmp', side)
            if time.time() - last[0] > 300:
                last[0] = time.time(); log(f'{name}: {len(done)}/{n} doan, {got[0] / 1e6 / (time.time() - t0):.2f} MB/s')
    try:
        with ThreadPoolExecutor(CONN) as ex:
            for f in [ex.submit(one, k) for k in todo]:
                f.result()
    finally:
        os.close(fd)
    log(f'{name}: du {n} doan, {got[0] / 1e6 / max(time.time() - t0, 1):.2f} MB/s, dang kiem MD5')


def md5(p):
    h = hashlib.md5()
    with open(p, 'rb') as f:
        while b := f.read(8 << 20):
            h.update(b)
    return h.hexdigest()


def main():
    for p, size, want in PARTS:
        name = f'flac_{p}.tar'; f = os.path.join(D, name)
        if os.path.exists(os.path.join(FD, f'vc_a5_{p}.npz')) or os.path.exists(f + '.ok'):
            continue
        for r in (1, 2):
            try:
                get(name, size)
                if os.path.getsize(f + '.part') == size and md5(f + '.part') == want:
                    os.replace(f + '.part', f); os.remove(f + '.chunks'); open(f + '.ok', 'w').close(); log(f'{name}: MD5 dung'); break
                log(f'{name}: MD5 hoac kich thuoc sai lan {r}, tai lai tu dau')
                os.remove(f + '.part'); os.remove(f + '.chunks')
            except Exception as ex:
                log(f'{name}: LOI lan {r}: {ex!r}')
        else:
            open(f + '.fail', 'w').close(); sys.exit(f'LOI tai {name}')
    log('TAI XONG TAT CA')


if __name__ == '__main__':
    main()
