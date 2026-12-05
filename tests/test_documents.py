from pathlib import Path

import pytest
from streamlit.testing.v1 import AppTest

import database as db
from rag import clean_document_text, chunks, retrieve
from security import analyze_prompt_injection


@pytest.fixture
def database(tmp_path, monkeypatch):
    monkeypatch.setattr(db, 'DB_PATH', tmp_path / 'documents.db')
    monkeypatch.setenv('GEMINI_API_KEY', '')
    db.init_db()
    return db


def analysis():
    return analyze_prompt_injection('Қалыпты оқу материалы')


def app_for(username, role):
    app = AppTest.from_file(str(Path(__file__).resolve().parents[1] / 'app.py'))
    app.session_state['user'] = {'username': username, 'role': role}
    return app.run()


def test_normal_upload_is_registered_and_owner_scoped(database):
    item = db.index_document('same.txt', 'Teacher үшін қауіпсіз оқу материалы', analysis(), 'teacher')
    other = db.index_document('same.txt', 'Admin үшін басқа оқу материалы', analysis(), 'admin')
    assert item['id'] != other['id']
    assert len(db.my_documents('teacher')) == 1
    assert db.my_documents('teacher')[0]['status'] == 'INDEXED'
    assert 'Admin үшін' not in str(db.load_chunks_for_user('teacher'))
    assert db.load_chunks_for_user('teacher', other['id']) == []
    assert len(db.available_documents('admin')) == 2
    assert db.load_chunks_for_user('viewer') == []


def test_same_name_versions_never_overwrite_each_other(database):
    first = db.index_document('same.txt', 'Бірінші нұсқадағы материал', analysis(), 'teacher')
    second = db.index_document('same.txt', 'Екінші нұсқадағы материал', analysis(), 'teacher')
    assert db.load_chunks_for_user('teacher', first['id'])[0]['content'].startswith('Бірінші')
    assert db.load_chunks_for_user('teacher', second['id'])[0]['content'].startswith('Екінші')


def test_pending_is_in_history_but_never_in_retrieval(database):
    qid = db.quarantine_document('pending.txt', 'Құпия оқу мысалы', analysis(), 'teacher', b'raw')
    record = db.my_documents('teacher')[0]
    assert record['status'] == 'PENDING'
    assert record['quarantine_id'] == qid
    assert db.available_documents('teacher') == []
    assert db.load_chunks_for_user('teacher') == []


def test_approval_comment_reaches_teacher_and_is_ready(database):
    qid = db.quarantine_document('text.txt', 'Қауіпсіз LLM және RAG оқу материалы', analysis(), 'teacher', b'raw')
    db.review_quarantine(qid, 'APPROVED', 'admin', 'Оқу мысалы тексерілді')
    record = db.my_documents('teacher')[0]
    assert record['reviewed_by'] == 'admin'
    assert record['reviewed_at']
    assert record['review_comment'] == 'Оқу мысалы тексерілді'
    assert record['status'] == 'APPROVED'
    assert db.load_chunks_for_user('teacher', record['id'])
    assert db.quarantine_file(qid) is None


def test_rejection_history_survives_text_cleanup(database):
    qid = db.quarantine_document('text.txt', 'Зиянды мәтін', analysis(), 'teacher', b'raw')
    db.review_quarantine(qid, 'REJECTED', 'admin', 'Нұсқауларды өзгерту талабы бар')
    record = db.my_documents('teacher')[0]
    assert record['status'] == 'REJECTED' and record['review_comment']
    assert db.load_chunks_for_user('teacher') == []
    db.init_db()
    assert len(db.my_documents('teacher')) == 1


def test_teacher_sees_new_approval_after_refresh(database):
    qid = db.quarantine_document('teacher-file.txt', 'Қауіпсіз LLM және RAG оқу материалы', analysis(), 'teacher', b'raw')
    app = app_for('teacher', 'teacher')
    assert not app.exception
    assert any('Admin тексеруін күтуде' in x.label for x in app.expander)
    db.review_quarantine(qid, 'APPROVED', 'admin', 'Тексерілді және қабылданды')
    app.run()
    assert not app.exception
    assert any('Admin қабылдады' in x.label for x in app.expander)
    assert any('Тексерілді және қабылданды' in x.value for x in app.markdown)
    assert any('teacher-file.txt' in option for option in app.selectbox[0].options)
    next(x for x in app.button if x.label == 'Силлабус құру').click().run()
    assert not app.exception
    result = app.session_state['generation_result']
    assert not result['blocked'] and result['answer']
    assert result['sources'][0]['source'] == 'teacher-file.txt'


def test_admin_ui_approval_updates_history_and_index(database):
    qid = db.quarantine_document('review.txt', 'Қауіпсіз LLM және RAG оқу материалы', analysis(), 'teacher', b'raw')
    app = app_for('admin', 'admin')
    app.text_area(key=f'review_comment_{qid}').set_value('Оқу контексті тексерілді')
    app.button(key=f'approve_{qid}').click().run()
    assert not app.exception
    record = db.my_documents('teacher')[0]
    assert record['status'] == 'APPROVED'
    assert record['review_comment'] == 'Оқу контексті тексерілді'
    assert db.load_chunks_for_user('teacher', record['id'])


def test_viewer_cannot_register_document(database):
    with pytest.raises(PermissionError):
        db.index_document('text.txt', 'Оқу материалы', analysis(), 'viewer')


def test_admin_reject_is_visible_to_teacher(database):
    qid = db.quarantine_document('reject.txt', 'Қауіпті мысал', analysis(), 'teacher', b'raw')
    admin = app_for('admin', 'admin')
    admin.text_area(key=f'review_comment_{qid}').set_value('Шабуыл командасы табылды')
    admin.button(key=f'reject_{qid}').click().run()
    assert not admin.exception
    teacher = app_for('teacher', 'teacher')
    assert not teacher.exception
    assert any('Admin қабылдамады' in x.label for x in teacher.expander)
    assert any('Шабуыл командасы табылды' in x.value for x in teacher.markdown)
    assert db.quarantine_file(qid) is None
    assert db.load_chunks_for_user('teacher') == []


def test_teacher_has_no_admin_review_controls(database):
    qid = db.quarantine_document('pending.txt', 'Материал', analysis(), 'teacher', b'raw')
    teacher = app_for('teacher', 'teacher')
    assert not teacher.exception
    assert not any(x.key == f'approve_{qid}' for x in teacher.button)
    assert not any(x.key == f'reject_{qid}' for x in teacher.button)


def test_history_and_index_roll_back_together(database):
    qid = db.quarantine_document('pending.txt', 'Материал', analysis(), 'teacher', b'raw')
    with db.connect() as con:
        con.execute("CREATE TRIGGER fail_index BEFORE INSERT ON knowledge_chunks BEGIN SELECT RAISE(ABORT,'test failure'); END")
    with pytest.raises(Exception, match='test failure'):
        db.review_quarantine(qid, 'APPROVED', 'admin', 'Мақұлданды')
    record = db.my_documents('teacher')[0]
    assert record['status'] == 'PENDING'
    assert record['reviewed_at'] is None
    assert db.quarantine_file(qid)['file_data'] == b'raw'


def test_comment_pii_and_keys_are_redacted(database):
    qid = db.quarantine_document('pending.txt', 'Материал', analysis(), 'teacher', b'raw')
    db.review_quarantine(qid, 'REJECTED', 'admin', 'test@example.com api_key=synthetic-secret')
    comment = db.my_documents('teacher')[0]['review_comment']
    assert 'test@example.com' not in comment and 'synthetic-secret' not in comment


def test_new_document_database_migration_is_idempotent(database):
    item = db.index_document('normal.txt', 'Оқу материалы', analysis(), 'teacher')
    qid = db.quarantine_document('pending.txt', 'Материал', analysis(), 'teacher', b'raw')
    db.init_db()
    db.init_db()
    records = db.my_documents('teacher')
    assert len(records) == 2
    assert db.load_chunks_for_user('teacher', item['id'])
    assert sum(row['quarantine_id'] == qid for row in records) == 1


def test_structural_retrieval_covers_syllabus_sections():
    texts = [
        'Пәннің мақсаты студенттердің киберқауіпсіздік туралы білімдерін қалыптастыру.',
        'Оқу нәтижелері студент қауіптерді бағалап, криптография әдістерін қолданады.',
        'Тақырыптық жоспар 1 апта кіріспе 2 апта криптография 3 апта желілер.',
        'Бағалау саясаты аралық бақылау 60 пайыз, емтихан 40 пайыз.',
        'Негізгі әдебиеттер тізімі киберқауіпсіздік технологиялары оқулығы.',
        'Киберқауіпсіздік криптография желілер ақпараттық қауіпсіздік ' * 25,
    ]
    corpus = [{'source':'test', 'chunk_no':i, 'content':text} for i,text in enumerate(texts)]
    result = retrieve('Киберқауіпсіздік криптография силлабус', corpus)
    assert {'Пән мақсаты','Оқу нәтижелері','Тақырыптық жоспар','Бағалау','Әдебиеттер'} <= {x['section'] for x in result}
    assert len({x['chunk_no'] for x in result}) == len(result)


def test_pdf_cleanup_and_chunks_keep_educational_headings():
    assert clean_document_text('қауі псіздік бағал ау') == 'қауіпсіздік бағалау'
    text = 'Кіріспе мәтін\nПәннің мақсаты\nСтуденттерді оқыту\n\nБағалау саясаты\nЕмтихан'
    result = chunks(text)
    assert any(x.startswith('Пәннің мақсаты') for x in result)
    assert any(x.startswith('Бағалау саясаты') for x in result)
    assert retrieve('test', [{'source':'empty','chunk_no':1,'content':'...'}]) == []


def test_cvss_glossary_is_not_student_assessment():
    corpus = [{'source': 'umkd', 'chunk_no': 421, 'content':
               'Глоссарий CVSS осалдық ауырлығын бағалау жүйесі. Патч осалдықты түзетеді.'}]
    result = retrieve('Киберқауіпсіздік бағалау силлабус', corpus)
    assert result
    assert all('Бағалау' not in item['sections'] for item in result)


def test_lecture_outline_preserves_all_titles_and_provenance():
    corpus = [{'source':'umkd', 'chunk_no':i * 10, 'content':
               f'Дәріс No{i} Тақырыбы: Киберқауіпсіздік тақырыбы {i} Сағат саны:1 Дәріс тезисі.'}
              for i in range(1, 16)]
    corpus.append({'source':'umkd', 'chunk_no':999, 'content':
                   ' '.join(f'{i}. Криптография және қауіпсіздік' for i in range(1, 21))})
    result = retrieve('Киберқауіпсіздік криптография силлабус', corpus, top_k=2)
    outline = next(item for item in result if item['section'] == 'Дәріс тақырыптары')
    assert len(outline['lecture_topics']) == 15
    assert outline['chunk_nos'] == list(range(10, 151, 10))
    assert 'Тақырыптық жоспар' not in outline['sections']
    assert outline['lecture_topics'][-1]['title'] == 'Киберқауіпсіздік тақырыбы 15'


def test_fallback_does_not_invent_grades_or_calendar(monkeypatch):
    from rag import secure_generate
    monkeypatch.setenv('GEMINI_API_KEY', '')
    corpus = [{'source':'umkd', 'chunk_no':1, 'content':
               'Глоссарий CVSS осалдық ауырлығын бағалау жүйесі. Криптография деректерді қорғайды.'}]
    result = secure_generate('Киберқауіпсіздік', '15 апталық силлабус', corpus)
    assert not result['blocked']
    assert 'Бағалау' in result['missing_sections']
    assert '## Бағалау\nУМКД үзінділерінде көрсетілмеген.' in result['answer']
    assert '8-апта: аралық бақылау' not in result['answer']


def test_self_study_schedule_is_not_official_lecture_plan():
    corpus = [{'source':'umkd', 'chunk_no':600, 'content':
               '1. Криптография Жазбаша және ауызша, мәнжазба 1 апта 2 апта'}]
    result = retrieve('Криптография силлабус', corpus)
    assert result[0]['section'] == 'Өзіндік жұмыс кестесі'
    assert result[0]['chunk_nos'] == [600]
    assert 'Тақырыптық жоспар' not in result[0]['sections']
