"""Bounded local OCR for image-based PDF pages; no document leaves the device."""
from __future__ import annotations

import io
from collections import Counter
import os
from pathlib import Path
import re
import subprocess
import sys
import tempfile

from pypdf import PdfReader

from setup_ocr import tessdata_dir

LANGUAGES = ('kaz', 'rus', 'eng')
MAX_PAGES = 500
MAX_OCR_PAGES = 60
MAX_PIXELS = 10_000_000


def ocr_status():
    folder = tessdata_dir()
    missing = [x for x in LANGUAGES if not (folder / f'{x}.traineddata').is_file()]
    try:
        import pymupdf
        engine = True
    except ImportError:
        engine = False
    return {'ready': engine and not missing, 'missing_languages': missing, 'engine': engine}


def _image_coverage(page):
    area = max(1, page.rect.get_area())
    rectangles = [page.rect & info['bbox'] for info in page.get_image_info()]
    # Use the largest image, so logos and small diagrams do not trigger full OCR.
    return max((rect.get_area() / area for rect in rectangles), default=0)


def _ocr_page(page, folder, dpi=250):
    import pymupdf
    zoom = min(dpi / 72, (MAX_PIXELS / max(1, page.rect.get_area())) ** 0.5)
    image = page.get_pixmap(matrix=pymupdf.Matrix(zoom, zoom), colorspace=pymupdf.csRGB, alpha=False)
    with tempfile.TemporaryDirectory(prefix='syllabus_ocr_') as work:
        image_path = Path(work) / 'page.png'
        text_path = Path(work) / 'page.txt'
        image.save(image_path)
        try:
            subprocess.run(
                [sys.executable, str(Path(__file__).resolve()), '--worker',
                 str(image_path), str(text_path), str(folder)],
                check=True, timeout=45, capture_output=True,
            )
        except subprocess.TimeoutExpired as exc:
            raise ValueError('OCR уақыты аяқталды (бір бетке 45 секунд).') from exc
        except subprocess.CalledProcessError as exc:
            raise ValueError('OCR қозғалтқышы бетті оқи алмады. python setup_ocr.py арқылы баптауды тексеріңіз.') from exc
        return text_path.read_text(encoding='utf-8')


def read_pdf(data, on_progress=None):
    reader = PdfReader(io.BytesIO(data))
    if len(reader.pages) > MAX_PAGES:
        raise ValueError(f'PDF {MAX_PAGES} беттен аспауы тиіс.')
    texts = [page.extract_text() or '' for page in reader.pages]
    candidates = [i for i, text in enumerate(texts) if len(re.findall(r'\w', text)) < 80]
    ocr_pages = []
    blank_pages = []
    if candidates:
        try:
            import pymupdf
        except ImportError as exc:
            raise ValueError('PDF-те мәтіні аз беттер бар. OCR үшін python -m pip install -r requirements.txt және python setup_ocr.py орындаңыз.') from exc
        with pymupdf.open(stream=data, filetype='pdf') as document:
            ocr_pages = [i for i in candidates if _image_coverage(document[i]) > 0.2]
            blank_pages = [i + 1 for i in candidates if i not in ocr_pages and not texts[i].strip()]
            if len(ocr_pages) > MAX_OCR_PAGES:
                raise ValueError(f'OCR шегі: {MAX_OCR_PAGES} скан бет. Құжатты бөліп жүктеңіз.')
            if ocr_pages:
                status = ocr_status()
                if not status['ready']:
                    raise ValueError('PDF-те скан беттер бар, OCR бапталмаған. python setup_ocr.py орындап, файлды қайта жүктеңіз.')
                for done, index in enumerate(ocr_pages, 1):
                    if on_progress:
                        on_progress(done - 1, len(ocr_pages), index + 1)
                    recognized = _ocr_page(document[index], tessdata_dir())
                    if len(re.findall(r'\w', recognized)) < 10:
                        raise ValueError(f'{index + 1}-беттен OCR мәтін ала алмады. Анығырақ скан не мәтіндік нұсқа қажет.')
                    # Preserve any native text too: an image must not hide a native instruction.
                    texts[index] = texts[index] + '\n' + recognized
                    if on_progress:
                        on_progress(done, len(ocr_pages), index + 1)
    ocr_numbers = {i + 1 for i in ocr_pages}
    boundaries = Counter()
    for text in texts:
        lines = [line.strip() for line in text.splitlines() if line.strip()]
        boundaries.update(set(lines[:3] + lines[-3:]))
    repeated = {line for line, count in boundaries.items()
                if len(line) > 35 and count >= max(3, len(texts) // 3)}
    content = '\n\n'.join(
        f'[PDF беті: {i + 1}' + ('; OCR]' if i + 1 in ocr_numbers else ']') + '\n' +
        '\n'.join(line for line in text.splitlines() if line.strip() not in repeated)
        for i, text in enumerate(texts) if text.strip()
    )
    return {'text': content, 'pages_total': len(texts), 'ocr_pages': sorted(ocr_numbers),
            'blank_pages': blank_pages}


def _worker(image_path, text_path, folder):
    import pymupdf
    image = pymupdf.Pixmap(image_path)
    payload = image.pdfocr_tobytes(language='+'.join(LANGUAGES), tessdata=folder)
    with pymupdf.open(stream=payload, filetype='pdf') as document:
        text = document[0].get_text(sort=True)
    Path(text_path).write_text(text, encoding='utf-8')


if __name__ == '__main__':
    if len(sys.argv) != 5 or sys.argv[1] != '--worker':
        raise SystemExit('Internal OCR worker. Configure OCR with: python setup_ocr.py')
    _worker(*sys.argv[2:])
