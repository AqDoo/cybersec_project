"""Markdown to editable Word, including native list numbering and OMML equations."""
from __future__ import annotations

from io import BytesIO
import re

from docx import Document
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Cm, Pt, RGBColor
from markdown_it import MarkdownIt


class UnsupportedMathError(ValueError):
    pass


def element(name, children=(), **attrs):
    node = OxmlElement(name)
    for key, value in attrs.items():
        node.set(qn(key.replace('__', ':')), str(value))
    for child in children:
        node.append(child)
    return node


def math_run(text, plain=False):
    node = element('m:r')
    if plain:
        node.append(element('m:rPr', [element('m:sty', m__val='p')]))
    value = element('m:t')
    value.set(qn('xml:space'), 'preserve')
    value.text = text
    node.append(value)
    return node


class MathParser:
    SYMBOLS = {'times': '×', 'cdot': '·', 'ge': '≥', 'geq': '≥', 'le': '≤',
               'leq': '≤', 'neq': '≠', 'approx': '≈', 'pm': '±', 'sum': '∑',
               'int': '∫', 'infty': '∞', 'alpha': 'α', 'beta': 'β', 'gamma': 'γ',
               'delta': 'δ', 'Delta': 'Δ', 'theta': 'θ', 'pi': 'π', 'sigma': 'σ',
               'mu': 'μ', 'lambda': 'λ', 'to': '→', 'in': '∈', 'ldots': '…',
               'dots': '…', '%': '%', ',': ' ', ';': ' ', '!': '', ' ': ' '}

    def __init__(self, text):
        if len(text) > 5000:
            raise UnsupportedMathError('Формула тым ұзын.')
        self.text, self.position, self.depth = text, 0, 0

    def argument(self):
        while self.position < len(self.text) and self.text[self.position].isspace():
            self.position += 1
        if self.position < len(self.text) and self.text[self.position] == '{':
            self.position += 1
            return self.sequence('}')
        return self.atom()

    def atom(self):
        if self.position >= len(self.text):
            raise UnsupportedMathError('Формуланың аргументі жетіспейді.')
        char = self.text[self.position]
        self.position += 1
        if char == '{':
            return self.sequence('}')
        if char != '\\':
            return [math_run(char)]
        match = re.match(r'[A-Za-z]+|.', self.text[self.position:], re.S)
        if not match:
            raise UnsupportedMathError('Формула командасы аяқталмаған.')
        command = match[0]
        self.position += len(command)
        if command in ('text', 'mathrm', 'operatorname', 'mathbf', 'mathit'):
            start = self.position
            while start < len(self.text) and self.text[start].isspace():
                start += 1
            if start >= len(self.text) or self.text[start] != '{':
                raise UnsupportedMathError('Мәтіндік формула аргументі жақшамен берілуі керек.')
            self.position = start + 1
            count = 1
            while self.position < len(self.text) and count:
                if self.text[self.position] == '{':count += 1
                if self.text[self.position] == '}':count -= 1
                self.position += 1
            if count:
                raise UnsupportedMathError('Формула жақшасы жабылмаған.')
            return [math_run(self.text[start + 1:self.position - 1], plain=True)]
        if command in ('frac', 'dfrac', 'tfrac'):
            numerator, denominator = self.argument(), self.argument()
            return [element('m:f', [element('m:num', numerator), element('m:den', denominator)])]
        if command == 'sqrt':
            return [element('m:rad', [element('m:radPr', [element('m:degHide', m__val=1)]),
                                     element('m:deg'), element('m:e', self.argument())])]
        if command in ('left', 'right'):
            return []
        if command in self.SYMBOLS:
            return [math_run(self.SYMBOLS[command])]
        raise UnsupportedMathError(f'Word формуласы қолдамайтын команда: {command}.')

    def sequence(self, until=None):
        self.depth += 1
        if self.depth > 30:
            raise UnsupportedMathError('Формула тым күрделі.')
        result = []
        closed = until is None
        while self.position < len(self.text):
            char = self.text[self.position]
            if char == until:
                self.position += 1
                closed = True
                break
            if char in '_^':
                self.position += 1
                if not result:
                    raise UnsupportedMathError('Формула индексінің негізі жоқ.')
                base, argument = result.pop(), self.argument()
                tag = 'm:sSub' if char == '_' else 'm:sSup'
                result.append(element(tag, [element('m:e', [base]),
                                           element('m:sub' if char == '_' else 'm:sup', argument)]))
            else:
                result.extend(self.atom())
        self.depth -= 1
        if not closed:
            raise UnsupportedMathError('Формула жақшасы жабылмаған.')
        return result


def equation(latex, display=False):
    math = element('m:oMath', MathParser(latex).sequence())
    return element('m:oMathPara', [math]) if display else math


def _math_placeholders(text):
    values = {}
    def capture(match):
        token = f'ZZMATHPLACEHOLDER{len(values)}ZZ'
        raw = match[0]
        display = raw.startswith('$$') or raw.startswith('\\[')
        value = raw[2:-2] if display or raw.startswith('\\(') else raw[1:-1]
        values[token] = (value.strip(), display)
        return '\n\n' + token + '\n\n' if display else token
    # Code retains its literal content. Only prose is searched for math delimiters.
    pattern = r'(```[\s\S]*?```|`[^`\n]*`)'
    segments = re.split(pattern, text)
    for i in range(0, len(segments), 2):
        segments[i] = re.sub(r'\$\$[\s\S]*?\$\$|\\\[[\s\S]*?\\\]|\\\([\s\S]*?\\\)|(?<!\\)\$(?!\$)[^$\n]+(?<!\\)\$', capture, segments[i])
    return ''.join(segments), values


def _inline(paragraph, tokens, math_values):
    bold = italic = False
    for token in tokens or []:
        if token.type == 'strong_open':bold = True
        elif token.type == 'strong_close':bold = False
        elif token.type == 'em_open':italic = True
        elif token.type == 'em_close':italic = False
        elif token.type in ('softbreak', 'hardbreak'):paragraph.add_run().add_break()
        elif token.type in ('text', 'code_inline'):
            for part in re.split(r'(ZZMATHPLACEHOLDER\d+ZZ)', token.content):
                if part in math_values:
                    value, display = math_values[part]
                    paragraph._p.append(equation(value, display))
                    if display:
                        paragraph.alignment = WD_ALIGN_PARAGRAPH.CENTER
                        paragraph.paragraph_format.first_line_indent = Cm(0)
                elif part:
                    run = paragraph.add_run(part)
                    run.bold, run.italic = bold, italic
                    if token.type == 'code_inline':run.font.name = 'Consolas'
        elif token.type == 'image':paragraph.add_run(token.content or '[Сурет]')


def _numbering(document, kind, start=1):
    root = document.part.numbering_part.element
    abstract_id = max([int(x.get(qn('w:abstractNumId'))) for x in root.findall(qn('w:abstractNum'))] + [-1]) + 1
    abstract = element('w:abstractNum', w__abstractNumId=abstract_id)
    for level in range(9):
        lvl = element('w:lvl', w__ilvl=level)
        for node in [element('w:start', w__val=start), element('w:numFmt', w__val=kind),
                     element('w:lvlText', w__val='•' if kind == 'bullet' else f'%{level + 1}.'),
                     element('w:lvlJc', w__val='left'),
                     element('w:pPr', [element('w:ind', w__left=360*(level+1), w__hanging=360)])]:
            lvl.append(node)
        abstract.append(lvl)
    first_num = root.find(qn('w:num'))
    if first_num is None:root.append(abstract)
    else:root.insert(root.index(first_num), abstract)
    num_id = max([int(x.get(qn('w:numId'))) for x in root.findall(qn('w:num'))] + [0]) + 1
    root.append(element('w:num', [element('w:abstractNumId', w__val=abstract_id)], w__numId=num_id))
    return num_id


def create_docx(text: str) -> bytes:
    document = Document()
    section = document.sections[0]
    section.page_width, section.page_height = Cm(21), Cm(29.7)
    section.top_margin = section.bottom_margin = section.left_margin = section.right_margin = Cm(2)
    for name in ['Normal', 'Heading 1', 'Heading 2', 'Heading 3', 'List Paragraph']:
        style = document.styles[name]
        style.font.name, style.font.size, style.font.color.rgb = 'Times New Roman', Pt(12), RGBColor(0, 0, 0)
        fonts = style.element.get_or_add_rPr().get_or_add_rFonts()
        for attribute in list(fonts.attrib):
            if 'Theme' in attribute:del fonts.attrib[attribute]
        fonts.set(qn('w:eastAsia'), 'Times New Roman')
        fonts.set(qn('w:cs'), 'Times New Roman')
        style.paragraph_format.line_spacing = 1.0
        style.paragraph_format.space_after = Pt(4)
    document.styles['Normal'].paragraph_format.first_line_indent = Cm(1.25)
    prepared, math_values = _math_placeholders(text)
    tokens = MarkdownIt('commonmark', {'html': False}).enable('table').parse(prepared)
    paragraph, lists, item_pending = None, [], []
    table = None
    row = None
    for token in tokens:
        kind = token.type
        if kind in ('bullet_list_open', 'ordered_list_open'):
            lists.append(_numbering(document, 'bullet' if kind == 'bullet_list_open' else 'decimal',
                                    int(token.attrGet('start') or 1)))
        elif kind in ('bullet_list_close', 'ordered_list_close'):lists.pop()
        elif kind == 'list_item_open':item_pending.append(True)
        elif kind == 'list_item_close':item_pending.pop()
        elif kind == 'table_open':table = document.add_table(rows=0, cols=0);table.style = 'Table Grid'
        elif kind == 'table_close':table = None
        elif kind == 'tr_open':row = None
        elif kind in ('th_open', 'td_open'):
            if row is None:
                if not table.columns:
                    # Header determines the number of native Word columns.
                    index = tokens.index(token)
                    count = 0
                    for following in tokens[index:]:
                        if following.type == 'tr_close':break
                        if following.type in ('th_open', 'td_open'):count += 1
                    for _ in range(count):table.add_column(Cm(17/count))
                row = table.add_row();row._cell_index = 0
            paragraph = row.cells[row._cell_index].paragraphs[0]
            paragraph.paragraph_format.first_line_indent = Cm(0)
            row._cell_index += 1
        elif kind in ('paragraph_open', 'heading_open'):
            if table is not None:continue
            level = int(token.tag[1]) if kind == 'heading_open' else None
            paragraph = document.add_heading(level=min(level, 3)) if level else document.add_paragraph()
            if level:paragraph.paragraph_format.first_line_indent = Cm(0)
            if lists:
                paragraph.paragraph_format.first_line_indent = Cm(-0.635)
                paragraph.paragraph_format.left_indent = Cm(0.635 * len(lists))
                if item_pending and item_pending[-1]:
                    paragraph._p.get_or_add_pPr().append(element('w:numPr', [
                        element('w:ilvl', w__val=min(len(lists)-1, 8)), element('w:numId', w__val=lists[-1])]))
                    item_pending[-1] = False
        elif kind == 'inline':
            if paragraph is None:paragraph = document.add_paragraph()
            _inline(paragraph, token.children, math_values)
        elif kind in ('fence', 'code_block'):
            paragraph = document.add_paragraph()
            paragraph.paragraph_format.first_line_indent = Cm(0)
            run = paragraph.add_run(token.content.rstrip('\n'));run.font.name = 'Consolas';run.font.size = Pt(10)
        elif kind in ('paragraph_close', 'heading_close'):paragraph = None
    buffer = BytesIO()
    document.save(buffer)
    return buffer.getvalue()
