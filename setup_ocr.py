"""Install pinned Kazakh/Russian/English data for PyMuPDF's bundled Tesseract."""
from __future__ import annotations

import hashlib
import os
from pathlib import Path
import tempfile
import urllib.request

from dotenv import load_dotenv

MODELS = {
    'kaz': 'fcc01eed3815a42b9c6321c4c9d3606f39b166cbf95ade98b7d8d12063eae53d',
    'rus': 'e16e5e036cce1d9ec2b00063cf8b54472625b9e14d893a169e2b0dedeb4df225',
    'eng': '7d4322bd2a7749724879683fc3912cb542f19906c83bcc1a52132556427170b2',
}
MODEL_URL = 'https://raw.githubusercontent.com/tesseract-ocr/tessdata_fast/4.1.0/{}.traineddata'
BASE = Path(__file__).resolve().parent


def tessdata_dir():
    value = Path(os.getenv('OCR_TESSDATA_DIR', str(BASE / 'data' / 'tessdata')))
    return value if value.is_absolute() else BASE / value


def install_models(directory=None):
    directory = Path(directory) if directory is not None else tessdata_dir()
    directory.mkdir(parents=True, exist_ok=True)
    for language, digest in MODELS.items():
        destination = directory / f'{language}.traineddata'
        if destination.is_file() and hashlib.sha256(destination.read_bytes()).hexdigest() == digest:
            print(f'{language}: дайын', flush=True)
            continue
        print(f'{language}: тіл деректері жүктелуде...', flush=True)
        with urllib.request.urlopen(MODEL_URL.format(language), timeout=45) as response:
            data = response.read(16 * 1024 * 1024 + 1)
        if len(data) > 16 * 1024 * 1024 or hashlib.sha256(data).hexdigest() != digest:
            raise RuntimeError(f'{language}: файлдың тұтастығы расталмады.')
        handle, temporary = tempfile.mkstemp(dir=directory, suffix='.part')
        try:
            with os.fdopen(handle, 'wb') as stream:
                stream.write(data)
            os.replace(temporary, destination)
        finally:
            Path(temporary).unlink(missing_ok=True)
    return directory


if __name__ == '__main__':
    load_dotenv(BASE / '.env')
    try:
        import pymupdf
        folder = install_models()
        # This uses the bundled engine, not a tesseract.exe installation.
        image = pymupdf.Pixmap(pymupdf.csRGB, pymupdf.IRect(0, 0, 100, 100), False)
        image.clear_with(255)
        image.pdfocr_tobytes(language='kaz+rus+eng', tessdata=str(folder))
        print('OCR дайын: kaz+rus+eng. Енді қолданбаны қайта іске қосыңыз.')
    except Exception as exc:
        raise SystemExit(f'OCR бапталмады: {exc}')
