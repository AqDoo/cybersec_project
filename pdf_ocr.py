"""Bounded local OCR for image-based PDF pages; no document leaves the device."""
from __future__ import annotations

import io
import json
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


def _ocr_page(page, folder, dpi=300, bibliography_layout=None):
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
                 str(image_path), str(text_path), str(folder), json.dumps(bibliography_layout)],
                check=True, timeout=45, capture_output=True,
            )
        except subprocess.TimeoutExpired as exc:
            raise ValueError('OCR уақыты аяқталды (бір бетке 45 секунд).') from exc
        except subprocess.CalledProcessError as exc:
            raise ValueError('OCR қозғалтқышы бетті оқи алмады. python setup_ocr.py арқылы баптауды тексеріңіз.') from exc
        return json.loads(text_path.read_text(encoding='utf-8'))


def read_pdf(data, on_progress=None):
    reader = PdfReader(io.BytesIO(data))
    if len(reader.pages) > MAX_PAGES:
        raise ValueError(f'PDF {MAX_PAGES} беттен аспауы тиіс.')
    texts = [page.extract_text() or '' for page in reader.pages]
    candidates = [i for i, text in enumerate(texts) if len(re.findall(r'\w', text)) < 80]
    security_texts = list(texts)
    layout, previous_index = None, -2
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
                    if index != previous_index + 1:layout = None
                    result = (_ocr_page(document[index], tessdata_dir(), bibliography_layout=layout)
                              if layout else _ocr_page(document[index], tessdata_dir()))
                    previous_index = index
                    if isinstance(result, dict):
                        recognized = result['text']
                        layout = result.get('layout')
                        security_texts[index] += '\n' + result.get('raw_text', recognized)
                        if result.get('columns'):
                            from bibliography import column_markup
                            recognized = result.get('prefix', '') + '\n' + column_markup(index + 1, result['columns'])
                            security_texts[index] += '\n' + recognized
                    else:
                        recognized, layout = result, None
                        security_texts[index] += '\n' + recognized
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
    return {'text': content, 'security_text': '\n\n'.join(security_texts), 'pages_total': len(texts), 'ocr_pages': sorted(ocr_numbers),
            'blank_pages': blank_pages}


def _worker(image_path, text_path, folder, layout_json='null'):
    import pymupdf
    from bibliography import RESOURCE_HEADING, table_columns
    image = pymupdf.Pixmap(image_path)
    def recognize(pixmap, sort=True, languages=LANGUAGES):
        payload = pixmap.pdfocr_tobytes(language='+'.join(languages), tessdata=folder)
        with pymupdf.open(stream=payload, filetype='pdf') as document:
            return document[0].get_text(sort=sort)
    text = recognize(image)
    result = {'text': text, 'raw_text': text}
    previous = json.loads(layout_json)
    heading = RESOURCE_HEADING.search(text)
    appendix = re.search(r'қосымша|бағалау\s+критерий|бағалау\s+шкаласы', text[:800], re.I)
    if heading or (previous and not appendix):
        detected = table_columns(image, previous if not heading else None)
        if detected:
            layout, crops = detected
            columns = []
            security_passes = [text]
            for number, crop in crops:
                pixmap = pymupdf.Pixmap(pymupdf.csRGB, crop.width, crop.height, crop.tobytes(), False)
                initial = recognize(pixmap, sort=False)
                letters = re.findall(r'[A-Za-zА-Яа-яЁёӘәҒғҚқҢңӨөҰұҮүҺһІі]', initial)
                kazakh = len(re.findall(r'[ӘәҒғҚқҢңӨөҰұҮүҺһІі]', initial))
                cyrillic = len(re.findall(r'[А-Яа-яЁёӘәҒғҚқҢңӨөҰұҮүҺһІі]', initial))
                # Choose a second recognition pass from this physical column's script.
                # Russian/English references should not acquire Kazakh lookalikes.
                recognized = initial
                if len(letters) >= 30 and kazakh / len(letters) < .015:
                    languages = ('eng',) if cyrillic / len(letters) < .15 else ('rus', 'eng')
                    recognized = recognize(pixmap, sort=False, languages=languages)
                security_passes.extend((initial, recognized))
                columns.append({'column': number, 'text': recognized})
            result.update(raw_text='\n'.join(security_passes), layout=layout, columns=columns,
                          prefix=text[:heading.end()] if heading else '')
    Path(text_path).write_text(json.dumps(result, ensure_ascii=False), encoding='utf-8')


if __name__ == '__main__':
    if len(sys.argv) not in (5, 6) or sys.argv[1] != '--worker':
        raise SystemExit('Internal OCR worker. Configure OCR with: python setup_ocr.py')
    _worker(*sys.argv[2:])
