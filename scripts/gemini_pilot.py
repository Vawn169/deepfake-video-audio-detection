"""Thu nghiem phu Gemini (docs/protocol.md muc 2026-12-18). Chay bang .venv_gemini:
  .venv_gemini/bin/python scripts/gemini_pilot.py [--limit N]
Gui tung video trong configs/gemini_pilot_manifest.csv (ten tai len la ma trung tinh, khong lo nhan/nguon), hoi xac suat
bi AI tao/sua, ghi reports/improve/gemini_pilot_gemini.csv. Chay tiep duoc: bo qua video da co dong. Moi video goi mot lan;
loi thuong thu lai toi da 3 lan; het luot (429) thi cho roi thu lai, khong tinh vao 3 lan. Key doc tu .env_gemini, khong in ra."""
import argparse, csv, json, os, time
from dotenv import dotenv_values
from google import genai
from google.genai import types, errors

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MAN = os.path.join(ROOT, 'configs', 'gemini_pilot_manifest.csv')
OUT = os.path.join(ROOT, 'reports', 'improve', 'gemini_pilot_gemini.csv')
MODEL = 'gemini-4-hydrogen'
COLS = ['id', 'g_status', 'p_fake', 'reason', 'g_model', 'tokens_in', 'tokens_out', 'giay', 'thoi_diem', 'loi']
PROMPT = ("You are a media forensics analyst. Examine this video, both the visuals and the audio. Estimate the probability "
          "that it was generated or manipulated by AI (for example face swap, lip-sync, talking-head or avatar generation, "
          "fully AI-generated video, or a cloned or synthetic voice). Base your answer only on what you observe in the media "
          "itself. Respond with JSON only, exactly in this form: "
          '{"p_fake": <number between 0 and 1>, "reason": "<one or two sentences>"}')
MIME = {'.mp4': 'video/mp4', '.webm': 'video/webm'}


def ask(c, path, vid):
    f = c.files.upload(file=path, config=types.UploadFileConfig(display_name=vid, mime_type=MIME[os.path.splitext(path)[1]]))
    try:
        while f.state and f.state.name == 'PROCESSING':
            time.sleep(3); f = c.files.get(name=f.name)
        if f.state and f.state.name != 'ACTIVE':
            raise RuntimeError(f'file state {f.state.name}')
        cfg = dict(response_mime_type='application/json', temperature=0)
        try:
            r = c.models.generate_content(model=MODEL, contents=[f, PROMPT], config=types.GenerateContentConfig(**cfg))
        except errors.ClientError as e:
            if e.code == 400 and 'temperature' in str(e).lower():   # mo hinh khong nhan nhiet do: bo tham so, ghi lai
                cfg.pop('temperature'); r = c.models.generate_content(model=MODEL, contents=[f, PROMPT], config=types.GenerateContentConfig(**cfg))
            else:
                raise
        j = json.loads(r.text)
        p = float(j['p_fake']); assert 0 <= p <= 1
        u = r.usage_metadata
        return dict(p_fake=p, reason=str(j.get('reason', ''))[:500], g_model=getattr(r, 'model_version', None) or MODEL,
                    tokens_in=u.prompt_token_count, tokens_out=(u.candidates_token_count or 0) + (u.thoughts_token_count or 0),
                    loi='' if 'temperature' in cfg else 'khong_nhan_temperature')
    finally:
        try:
            c.files.delete(name=f.name)
        except Exception:
            pass


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--limit', type=int, default=0)
    ap.add_argument('--gia_truoc', action='store_true', help='chay video nhan gia truoc (chi doi thu tu, Gemini khong thay nhan)')
    a = ap.parse_args()
    c = genai.Client(api_key=dotenv_values(os.path.join(ROOT, '.env_gemini'))['GEMINI_API_KEY'])
    done = set()
    if os.path.exists(OUT):
        done = {r['id'] for r in csv.DictReader(open(OUT))}
    else:
        with open(OUT, 'w', newline='') as fh:
            csv.writer(fh).writerow(COLS)
    todo = [r for r in csv.DictReader(open(MAN)) if r['id'] not in done]
    if a.gia_truoc:
        todo.sort(key=lambda r: -int(r['label']))   # sort on dinh: giu thu tu xao trong moi nhom
    if a.limit:
        todo = todo[:a.limit]
    for r in todo:
        t0 = time.time(); row = dict(id=r['id']); tries = 0; waits = 0
        while True:
            try:
                row.update(ask(c, r['path'], r['id']), g_status='ok'); break
            except errors.ClientError as e:
                if e.code == 429:
                    waits += 1
                    if waits > 30:   # het luot ca ngay: dung, video nay chua goi xong, chay tiep hom sau
                        print(r['id'], 'het luot qua 30 phut, dung; chay lai lenh de tiep tuc', flush=True); raise SystemExit(2)
                    print(r['id'], 'het luot, cho 60 s', flush=True); time.sleep(60); continue
                tries += 1; err = f'{e.code} {str(e)[:150]}'
            except Exception as e:
                tries += 1; err = repr(e)[:150]
            if tries >= 3:
                row.update(g_status='loi', loi=err); break
            time.sleep(10)
        row.update(giay=round(time.time() - t0, 1), thoi_diem=time.strftime('%Y-%m-%d %H:%M:%S'))
        with open(OUT, 'a', newline='') as fh:
            csv.DictWriter(fh, COLS).writerow({k: row.get(k, '') for k in COLS})
        print(r['id'], row.get('g_status'), row.get('p_fake'), f"{row['giay']}s", flush=True)


if __name__ == '__main__':
    main()
