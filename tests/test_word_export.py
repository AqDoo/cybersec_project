from io import BytesIO
from zipfile import ZipFile
from lxml import etree
import pytest
from docx import Document
from word_export import create_docx, UnsupportedMathError


def test_word_uses_native_equations_lists_and_tables():
    data = create_docx(r'''## Оқу нәтижелері
1. **Бірінші** нәтиже
2. *Екінші* нәтиже

- Дәріс
- Практика

Рейтинг $P_1 \\ge 50$.

$$\\frac{P_1+P_2}{2}$$

| Апта | Тақырып |
|---|---|
| 1 | Кіріспе |
'''.replace('\\\\', '\\'))
    doc = Document(BytesIO(data))
    assert len(doc.tables) == 1 and doc.tables[0].cell(1, 1).text == 'Кіріспе'
    with ZipFile(BytesIO(data)) as archive:
        xml = archive.read('word/document.xml').decode()
        assert '<m:f>' in xml and '<m:sSub>' in xml and '≥' in xml
        assert xml.count('<w:numPr>') == 4
        assert '**' not in xml and '$' not in xml and '\\frac' not in xml
        root = etree.fromstring(archive.read('word/numbering.xml'))
        tags = [etree.QName(x).localname for x in root]
        assert max(i for i,v in enumerate(tags) if v == 'abstractNum') < min(i for i,v in enumerate(tags) if v == 'num')
    assert any(r.bold for p in doc.paragraphs for r in p.runs)
    assert any(r.italic for p in doc.paragraphs for r in p.runs)
    assert round(doc.sections[0].left_margin.cm, 2) == 2


def test_unsupported_formula_fails_explicitly_and_code_stays_literal():
    with pytest.raises(UnsupportedMathError):create_docx(r'$\\unknown{x}$'.replace('\\\\','\\'))
    doc = Document(BytesIO(create_docx('`$literal$`')))
    assert doc.paragraphs[0].text == '$literal$'
