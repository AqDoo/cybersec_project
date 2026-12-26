"""Keep OCR bibliography columns separate and quote records without LLM rewriting."""
from __future__ import annotations

from collections import OrderedDict
import re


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
    crops = []
    for number, (left, right) in enumerate(zip(normalized, normalized[1:]), 1):
        box = (int(left * image.width) + 2, top, int(right * image.width) - 2, image.height)
        if box[2] <= box[0] or box[3] <= box[1]:continue
        crops.append((number, picture.crop(box)))
    return normalized, crops


def column_markup(page, columns):
    return '\n\n'.join(
        f"[BIB_COLUMN page={page} column={item['column']}] " +
        ' ⏎ '.join(item['text'].splitlines()) + ' [/BIB_COLUMN]'
        for item in columns if item['text'].strip()
    )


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
        content = '\n'.join(text for _, text in sorted(parts))
        # Only undo line-end hyphenation inside the same physical table column.
        content = re.sub(r'(?<=\w)-\s*\n\s*(?=[A-Za-zА-Яа-яӘәҒғҚқҢңӨөҰұҮүҺһІі])', '', content)
        starts = list(re.finditer(r'(?m)^\s*(\d{1,2})(?:[.)]\s*|[ \t]+|$)', content))
        records = []
        for i, start in enumerate(starts):
            end = starts[i+1].start() if i+1 < len(starts) else len(content)
            text = re.sub(r'\s+', ' ', content[start.end():end]).strip(' |')
            if len(text) < 55 or len(text) > 2000 or not re.search(r'\b(?:19|20)\d{2}\b', text):continue
            if text[-1:] not in '.»)]':continue
            records.append({'text': text, 'source': source, 'column': column,
                            'pages': sorted({page for page, _ in parts}), 'ocr': True})
        per_column.append(records)
    # Sample across columns rather than filling the list from a single column.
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
    lines = ['Төменде ПОӘК кестесінен бағандар бойынша алынған OCR жазбалары берілген. '
             'Бұл толық тізім емес. Мәтін түпнұсқамен салыстырылып тексеріледі.']
    for i, record in enumerate(records, 1):
        pages = ', '.join(map(str, record['pages']))
        # Quote the extracted record verbatim; never infer a missing publisher or author.
        lines.append(f"{i}. {record['text']} (PDF беттері: {pages}, кесте бағаны: {record['column']}).")
    return '\n\n'.join(lines)
