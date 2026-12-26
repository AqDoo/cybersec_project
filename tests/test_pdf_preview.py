from pathlib import Path
import pytest
from streamlit.testing.v1 import AppTest
import database as db
from pdf_preview import render_pdf_page
from test_ocr import pdf_with_scans
from security import analyze_prompt_injection


def test_scan_preview_works_without_ocr():
    result=render_pdf_page(pdf_with_scans(),1)
    assert result['image'].startswith(b'\x89PNG')
    assert result['pages_total']==1 and not result['has_text_layer']
    with pytest.raises(ValueError):render_pdf_page(pdf_with_scans(),2)
    with pytest.raises(ValueError):render_pdf_page(b'not a pdf')


def test_admin_can_preview_scan_without_approving_it(tmp_path,monkeypatch):
    monkeypatch.setattr(db,'DB_PATH',tmp_path/'preview.db')
    monkeypatch.setenv('GEMINI_API_KEY','')
    db.init_db()
    qid=db.quarantine_document('scan.pdf','Оқу материалы',analyze_prompt_injection('Оқу материалы'),
                               'teacher',pdf_with_scans(),'application/pdf')
    app=AppTest.from_file(str(Path(__file__).resolve().parents[1]/'app.py'))
    app.session_state['user']={'username':'admin','role':'admin'}
    app.run()
    app.button(key=f'preview_pdf_{qid}').click().run()
    assert not app.exception
    assert any('OCR-ға тәуелді емес' in value.value for value in app.caption)
    assert db.my_documents('teacher')[0]['status']=='PENDING'
