"""Render one bounded PDF page for review without running OCR or an LLM."""
import math


def render_pdf_page(data, page_number=1):
    if not isinstance(data, bytes) or len(data) > 20 * 1024 * 1024 or not data.startswith(b'%PDF-'):
        raise ValueError('PDF файлы жарамсыз немесе 20 МБ шегінен асады.')
    if not isinstance(page_number, int) or isinstance(page_number, bool):
        raise ValueError('Бет нөмірі бүтін сан болуы тиіс.')
    import pymupdf
    try:
        with pymupdf.open(stream=data, filetype='pdf') as document:
            if document.needs_pass:
                raise ValueError('PDF құпиясөзбен қорғалған. Құпиясөзсіз нұсқасын пайдаланыңыз.')
            if not 1 <= page_number <= len(document) <= 500:
                raise ValueError(f'Бет нөмірін 1–{len(document)} аралығында таңдаңыз; шек — 500 бет.')
            page = document[page_number - 1]
            area = page.rect.get_area()
            if not math.isfinite(area) or area <= 0:
                raise ValueError('PDF бетінің өлшемі жарамсыз.')
            zoom = min(1.7, math.sqrt(2_000_000 / area))
            pixmap = page.get_pixmap(matrix=pymupdf.Matrix(zoom, zoom), colorspace=pymupdf.csRGB, alpha=False)
            return {'image': pixmap.tobytes('png'), 'pages_total': len(document),
                    'page_number': page_number,
                    'has_text_layer': sum(c.isalnum() for c in page.get_text()) >= 80}
    except ValueError:
        raise
    except Exception as exc:
        raise ValueError('PDF бетін көрсету мүмкін болмады. Түпнұсқа файлды жүктеп ашып көріңіз.') from exc
