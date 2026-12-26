"""Conservative, auditable repairs of known OCR artefacts; never infer author names."""
import re


def clean_ocr_text(text):
    # These are ordinary words, not a bibliography of guessed author spellings.
    replacements = {'ofComputer': 'of Computer', 'ofthe': 'of the',
                    'зашиты': 'защиты', 'Зашита': 'Защита', 'вешей': 'вещей'}
    for before, after in replacements.items():
        text = re.sub(r'(?<!\w)' + re.escape(before) + r'(?!\w)', after, text)
    # A Gemini/OCR mixed-script corruption seen in the grading paragraph.
    # Leave other scripts and words untouched instead of silently deleting them.
    text = re.sub(r'(?<!\w)үле[\u0600-\u06ff]+(?!\w)', 'үлесі', text)
    # Restore common words broken by narrow-column OCR, never proper names.
    for before, after in {r'информацион\s+ной': 'информационной',
                          r'инфраструкту\s+ры': 'инфраструктуры',
                          r'Учебнометод\s+ическое': 'Учебно-методическое',
                          r'informationa\s+[IІl]\s+systems': 'informational systems',
                          r'anoma[-–—]+ly': 'anomaly',
                          r'Ac[-–—]+quisition': 'Acquisition',
                          r'Septem[-–—]+ber': 'September',
                          r'for[-–—]+mation': 'formation'}.items():
        text = re.sub(r'(?<!\w)' + before + r'(?!\w)', after, text)
    return text
