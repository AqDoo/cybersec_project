"""Keep OCR bibliography columns separate and quote records without LLM rewriting."""
from __future__ import annotations

from collections import OrderedDict
import re

from ocr_cleanup import clean_ocr_text


RESOURCE_HEADING = re.compile(r'қажетті\s+ресурстар|(?:негізгі|ұсынылатын)\s+әдебиеттер|әдебиеттер\s+тізімі', re.I)


def table_columns(image, previous=None):
    import numpy as np
    from scipy.ndimage import binary_dilation, binary_opening
    from PIL import Image
    picture = Image.frombytes('RGB', (image.width, image.height), image.samples)
    small = picture.copy()
    small.thumbnail((1500, 2200))
    gray = np.asarray(small.convert('L'))
    dark = gray < 110
    vertical = binary_opening(binary_dilation(dark, structure=np.ones((1, 7))),
                              structure=np.ones((max(50, gray.shape[0] // 15), 1)))
    counts = vertical.sum(axis=0)
    points = np.flatnonzero(counts > gray.shape[0] * 0.15)
    if not len(points):return None
    groups = np.split(points, np.where(np.diff(points) > 1)[0] + 1)
    edges = [int(np.average(group, weights=counts[group])) for group in groups if len(group)]
    merged = []
    for edge in edges:
        if merged and edge - merged[-1] < gray.shape[1] * .025:
            if counts[edge] > counts[merged[-1]]:merged[-1] = edge
        else:merged.append(edge)
    edges = merged
    if edges[-1] < gray.shape[1] * .95:edges.append(gray.shape[1]-1)
    if not 4 <= len(edges) <= 10:return None
    normalized = [x / gray.shape[1] for x in edges]
    if previous and (len(previous) != len(normalized) or max(abs(a-b) for a,b in zip(previous,normalized)) > .035):
        return None
    real_edges = [min(x, gray.shape[1]-1) for x in edges]
    rows = np.flatnonzero(vertical[:, real_edges].sum(axis=1) > 0)
    if not len(rows):return None
    top = max(0, int((int(rows.min()) / gray.shape[0] - .008) * image.height))
    # The final bibliography page can end halfway down the sheet. Do not OCR
    # the course policy below the table as if it belonged to every column.
    supported = np.flatnonzero(vertical.sum(axis=1) > max(10, len(edges) * 2))
    bottom = int(supported.max()) if len(supported) else int(rows.max())
    lower = min(image.height, int((bottom / gray.shape[0] + .015) * image.height))
    if lower > image.height * .8:lower = image.height
    crops = []
    for number, (left, right) in enumerate(zip(normalized, normalized[1:]), 1):
        box = (int(left * image.width) + 2, top, int(right * image.width) - 2, lower)
        if box[2] <= box[0] or box[3] <= box[1]:continue
        crops.append((number, picture.crop(box)))
    return normalized, crops


def column_markup(page, columns):
    return '\n\n'.join(
        f"[BIB_COLUMN page={page} column={item['column']}] " +
        ' ⏎ '.join(item['text'].splitlines()) + ' [/BIB_COLUMN]'
        for item in columns if item['text'].strip()
    )


YEAR = re.compile(r'\b(?:19|20)\d{2}\b')
NUMBER = re.compile(r'^\s*(\d{1,2})(?:[.)]\s*|[ \t]+|$)')
OCR_MARKER = re.compile(r'^\s*[ЯПИIlE][.)]?\s*$')
INITIAL_AUTHOR = re.compile(r'^(?:[A-ZА-ЯЁІЇЄҐ]\.\s*){1,3}[A-Za-zА-Яа-яЁёІіЇїЄєҐґ][\w’\'-]{2,}')
SURNAME_AUTHOR = re.compile(r'^[A-ZА-ЯЁІЇЄҐ][\w’\'-]{2,}(?:,\s*[A-ZА-ЯЁІЇЄҐ]|\s+(?:[a-zа-яё]{1,4}\s+)?(?:[A-ZА-ЯЁІЇЄҐ]\.))')


def _looks_like_author(lines, index):
    sample = ' '.join(text.strip(' |') for _, text in lines[index:index+4]).strip()
    return bool(INITIAL_AUTHOR.match(sample) or SURNAME_AUTHOR.match(sample))


def _column_records(parts):
    lines = [(page, line.strip(' |')) for page, text in sorted(set(parts))
             for line in text.splitlines() if line.strip(' |')]
    entries, current, recovered, active = [], [], False, False

    def finish():
        if not current:return
        raw = '\n'.join(line for _, line in current)
        # Undo soft line wraps, but retain hyphens before an uppercase surname.
        text = re.sub(r'(?<=\w)[-–—]+\s*\n\s*(?=[a-zа-яёәғқңөұүһі])', '', raw)
        text = re.sub(r'(?<=\w)[-–—]+\s*\n\s*(?=[A-ZА-ЯЁ])', '-', text)
        # A narrow column may wrap a surname without a hyphen. Join only
        # a short suffix immediately before punctuation or author initials.
        text = re.sub(r'(?m)([A-ZА-ЯЁ][a-zа-яё]{4,})\n([a-zа-яё]{1,4})(?=[,.]|\s+[A-ZА-ЯЁ]\.)', r'\1\2', text)
        text = clean_ocr_text(re.sub(r'\s+', ' ', text).strip(' |'))
        if not 55 <= len(text) <= 2000 or not YEAR.search(text):return
        # A last line ending in a dash is a page continuation, not a full record.
        if not (text[-1:] in '.»)]' or re.search(r'(?:19|20)\d{2}$', text)):return
        entries.append({'text': text, 'raw_text': raw,
                        'pages': sorted({page for page, _ in current}),
                        'boundary_recovered': recovered, 'ocr': True})

    for i, (page, line) in enumerate(lines):
        match = NUMBER.match(line)
        remainder = line[match.end():].strip() if match else ''
        following = ([(page, remainder)] if remainder else []) + lines[i+1:i+5]
        author_next = _looks_like_author(following, 0)
        # A page continuation such as “25.” before “11 Маркеева” is not a start.
        next_is_name = bool(following and re.match(r'^[A-ZА-ЯЁІЇЄҐ][a-zа-яёіїєґ]{2,}', following[0][1]))
        numeric_start = bool(match and (remainder or author_next or next_is_name))
        has_year = bool(YEAR.search(' '.join(v for _, v in current)))
        recovered_start = bool(OCR_MARKER.fullmatch(line) and author_next and (not current or has_year))
        if numeric_start and current and not has_year:
            # Misread author initials (e.g. Z. -> 2.) cannot divide the author list.
            numeric_start = False
        if numeric_start or recovered_start:
            finish()
            current, recovered, active = [], recovered_start, True
            if numeric_start and remainder:current.append((page, remainder))
            continue
        if active or current or entries or _looks_like_author(lines, i):
            current.append((page, line))
    finish()
    return entries


def bibliography_records(sources, limit=12):
    groups = OrderedDict()
    for source in sources:
        if source.get('section') != 'Әдебиеттер':continue
        for match in re.finditer(r'\[BIB_COLUMN page=(\d+) column=(\d+)\]\s*(.*?)\s*\[/BIB_COLUMN\]', source['content'], re.S):
            page, column, text = int(match[1]), int(match[2]), match[3].replace(' ⏎ ', '\n')
            key = (source['source'], source.get('document_id'), column)
            groups.setdefault(key, []).append((page, text))
    per_column = []
    for (source, document_id, column), parts in groups.items():
        per_column.append([dict(record, source=source, document_id=document_id, column=column)
                           for record in _column_records(parts)])
    result, seen = [], set()
    for index in range(max(map(len, per_column), default=0)):
        for records in per_column:
            if index >= len(records):continue
            record = records[index]
            if record['text'] in seen:continue
            seen.add(record['text']);result.append(record)
            if len(result) >= limit:return result
    return result


def bibliography_markdown(records):
    if not records:
        return ('Әдебиеттердің жеке жазбаларын сенімді бөлу мүмкін болмады. '
                'ПОӘК-ті жаңартылған нұсқамен қайта индекстеп, әдебиеттер кестесін түпнұсқамен салыстырыңыз. '
                'Авторлар, басылымдар және жылдар болжап толықтырылмады.')
    lines = ['Төменде ПОӘК кестесінен бағандар бойынша алынған OCR жазбалары берілген; жол тасымалдары мен белгілі тану қателері қалыпқа келтірілді. '
             'Бұл толық тізім емес. Мәтін түпнұсқамен салыстырылып тексеріледі.']
    for i, record in enumerate(records, 1):
        pages = ', '.join(map(str, record['pages']))
        # Quote the extracted record verbatim; never infer a missing publisher or author.
        lines.append(f"{i}. {record['text']} (PDF беттері: {pages}, кесте бағаны: {record['column']}).")
    return '\n\n'.join(lines)
