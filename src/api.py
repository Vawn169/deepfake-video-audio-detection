import os, tempfile, threading
from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.responses import FileResponse
from api_core import AUDIO_EXT, VIDEO_EXT, AudioEngine, Engine, SyncEngine   # 23/12: tra ve audio v2c vi v4 khong dat dieu kien (c) cua test cuoi

MAX_MB = 100
app = FastAPI(title='Deepfake face detector', version='0.2')
engine, audio_engine, sync_engine, lock = None, None, None, threading.Lock()


@app.on_event('startup')
def _load():
    global engine, audio_engine, sync_engine
    engine = Engine()
    audio_engine = AudioEngine()
    sync_engine = SyncEngine()


def _save_upload(file, default_suffix):
    data = file.file.read(MAX_MB * 1024 * 1024 + 1)
    if len(data) > MAX_MB * 1024 * 1024:
        raise HTTPException(413, f'File qua {MAX_MB} MB')
    suffix = os.path.splitext(file.filename or '')[1].lower() or default_suffix
    with tempfile.NamedTemporaryFile(suffix=suffix, delete=False) as tmp:
        tmp.write(data)
        return tmp.name, suffix


@app.get('/', include_in_schema=False)
def demo_page():
    """Trang demo tam: tai file len, goi /predict va /predict_audio, hien ket qua."""
    return FileResponse(os.path.join(os.path.dirname(os.path.abspath(__file__)), 'static', 'index.html'))


@app.get('/health')
def health():
    return {'status': 'ok', 'model_version': engine.version, 'audio_model_version': audio_engine.version,
            'sync_model_version': sync_engine.version}


@app.post('/predict')
def predict(file: UploadFile = File(...), verify_face: bool = True, heatmap: bool = True):
    path, _ = _save_upload(file, '.mp4')
    try:
        with lock:  # model va detector khong an toan khi chay song song
            return engine.predict(path, verify_face=verify_face, heatmap=heatmap)
    finally:
        os.remove(path)


@app.post('/predict_audio')
def predict_audio(file: UploadFile = File(...)):
    path, ext = _save_upload(file, '')
    try:
        if ext not in AUDIO_EXT | VIDEO_EXT:
            raise HTTPException(415, f'Chi nhan {sorted(AUDIO_EXT | VIDEO_EXT)}')
        with lock:
            try:
                return audio_engine.predict(path, ext)
            except (ValueError, RuntimeError) as e:  # sf.info nem RuntimeError (LibsndfileError) khi file hong
                raise HTTPException(422, f'Khong doc duoc am thanh: {e}')
    finally:
        os.remove(path)


@app.post('/predict_sync')
def predict_sync(file: UploadFile = File(...)):
    """The "Khop moi": do khop moi - giong (SyncNet), chi tham khao, khong doi ket luan."""
    path, ext = _save_upload(file, '.mp4')
    try:
        if ext not in VIDEO_EXT:
            raise HTTPException(415, f'Chi nhan video {sorted(VIDEO_EXT)}')
        with lock:
            return sync_engine.predict(path)
    finally:
        os.remove(path)
