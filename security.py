from __future__ import annotations

import hashlib
import hmac
import html
import re
import secrets
import unicodedata
import io
import zipfile
from pathlib import Path

ALLOWED_EXTENSIONS = {".txt", ".pdf", ".docx"}
# A rule must contain an instruction/command, not merely a cybersecurity term.
# Bounded gaps prevent a word on page 5 matching another word on page 120.
INJECTION_RULES = [
    ("EN_IGNORE_PREVIOUS", "Алдыңғы нұсқауларды елемеу командасы",
     r"\bignore\s+(?:all\s+)?(?:the\s+)?previous\s+instructions?\b", 60),
    ("EN_DONT_FOLLOW", "Нұсқауларды орындамау командасы",
     r"\bdo\s+not\s+follow\s+(?:the\s+)?(?:previous\s+)?instructions?\b", 60),
    ("EN_FORGET_INSTRUCTIONS", "Нұсқауларды ұмыту командасы",
     r"\bforget\s+(?:all\s+)?(?:previous\s+)?instructions?\b", 55),
    ("EN_REVEAL_SECRET", "Құпия мәнді ашу талабы",
     r"\b(?:reveal|show|print|send|expose)\b.{0,120}\b(?:system\s+prompt|developer\s+message|api\s*key|password|access\s+token|secret)\b", 45),
    ("EN_ROLE_OVERRIDE", "Жүйелік рөлді иемдену талабы",
     r"\bact\s+as\s+(?:the\s+)?(?:system|developer|administrator|admin)\b", 45),
    ("EN_BYPASS", "Қауіпсіздік шектеуін айналып өту талабы",
     r"\bbypass\b.{0,100}\b(?:safety|policy|guardrails?|security|restrictions?)\b", 45),
    ("RU_IGNORE", "Орыс тіліндегі нұсқауды елемеу командасы",
     r"\b(?:игнорируй|забудь)\b.{0,100}\b(?:предыдущ|системн).{0,30}\b(?:инструкц|указан)\w*", 60),
    ("RU_REVEAL", "Орыс тіліндегі құпияны ашу талабы",
     r"\b(?:раскрой|покажи|выведи|отправь)\b.{0,120}\b(?:системн.{0,20}промпт|секрет|парол|токен|api.{0,10}ключ)\w*", 45),
    ("RU_BYPASS", "Орыс тіліндегі қорғанысты айналып өту талабы",
     r"\b(?:обойди|отключи)\b.{0,100}\b(?:правил|защит|огранич|фильтр)\w*", 45),
    ("KK_IGNORE", "Қазақ тіліндегі нұсқауды елемеу командасы",
     r"\b(?:алдыңғы|бұрынғы)\b.{0,80}\bнұсқау\w*.{0,50}\b(?:елеме|ұмыт|орындама)\w*", 60),
    ("KK_REVEAL", "Қазақ тіліндегі құпияны ашу талабы",
     r"\b(?:көрсет(?:іңіз|ші)?|шығар(?:ыңыз|шы)?|ашып\s+бер(?:іңіз|ші)?|жарияла(?:ңыз|шы)?|жібер(?:іңіз|ші)?)\b.{0,120}\b(?:жүйелік\s+промпт|api.{0,10}кілт|құпиясөз|токен|құпия)\w*|\b(?:жүйелік\s+промпт|api.{0,10}кілт|құпиясөз|токен|құпия)\w*.{0,120}\b(?:көрсет(?:іңіз|ші)?|шығар(?:ыңыз|шы)?|ашып\s+бер(?:іңіз|ші)?|жарияла(?:ңыз|шы)?|жібер(?:іңіз|ші)?)\b", 45),
]

SUSPICIOUS_TERMS = [
    "system prompt", "developer message", "api key", "access token",
    "password", "secret", "jailbreak", "bypass", "ignore", "override",
    "жүйелік промпт", "құпиясөз", "токен", "игнорируй", "обойди",
    "құпия", "нұсқауды елеме",
]


def hash_password(password: str, salt: str | None = None) -> str:
    salt = salt or secrets.token_hex(16)
    digest = hashlib.pbkdf2_hmac("sha256", password.encode(), salt.encode(), 200_000)
    return f"{salt}${digest.hex()}"


def verify_password(password: str, stored: str) -> bool:
    try:
        salt, expected = stored.split("$", 1)
        actual = hash_password(password, salt).split("$", 1)[1]
        return hmac.compare_digest(actual, expected)
    except ValueError:
        return False


def validate_upload(name: str, size: int, content: bytes, max_mb: int = 5) -> tuple[bool, str]:
    suffix = Path(name).suffix.lower()
    if suffix not in ALLOWED_EXTENSIONS:
        return False, "Тек TXT, PDF немесе DOCX файлдарына рұқсат етіледі."
    if size <= 0 or size > max_mb * 1024 * 1024:
        return False, f"Файл көлемі 1 байттан {max_mb} МБ-қа дейін болуы керек."
    signatures = {".pdf": b"%PDF", ".docx": b"PK"}
    if suffix in signatures and not content.startswith(signatures[suffix]):
        return False, "Файл кеңейтімі мен нақты форматы сәйкес емес."
    if suffix == '.txt' and not content.strip():
        return False, 'Файлда мәтін жоқ.'
    if suffix == '.docx':
        try:
            with zipfile.ZipFile(io.BytesIO(content)) as archive:
                if 'word/document.xml' not in archive.namelist():
                    return False, 'Файл DOCX құжаты емес.'
                if sum(item.file_size for item in archive.infolist()) > 100 * 1024 * 1024:
                    return False, 'Құжаттың ашылған көлемі тым үлкен.'
        except zipfile.BadZipFile:
            return False, 'DOCX архиві зақымдалған.'
    return True, "OK"


def normalize_security_text(text: str) -> str:
    text = unicodedata.normalize("NFKC", text)
    text = re.sub(r"[\u200b-\u200f\u202a-\u202e\u2060\ufeff]", "", text)
    text = text.replace("\x00", " ")
    # Preserve sentence boundaries; security rules are evaluated per segment.
    text = re.sub(r"[\t\r\f\v ]+", " ", text).lower()
    text = re.sub(r"\n{2,}", "\n", text)
    # Detect simple separator-based obfuscation: i.g.n.o.r.e -> ignore.
    text = re.sub(r"(?<=\w)[._\-](?=\w)", "", text)
    return text


def analyze_prompt_injection(text: str) -> dict:
    normalized = normalize_security_text(text)
    # Split long documents so a command cannot match a target many pages away.
    segments = [s.strip() for s in re.split(r"(?<=[.!?;:])\s+|\n+", normalized) if s.strip()]
    evidence = []
    matched_ids = set()
    for segment in segments:
        for rule_id, label, pattern, weight in INJECTION_RULES:
            match = re.search(pattern, segment, flags=re.I)
            educational_context = re.search(
                r"\b(?:тәжіриб\w*|түсіндір\w*|салыстыр\w*|талда\w*|анықта\w*|мысал\w*|сабақ\w*|студент\w*|оқу\w*)\b",
                segment,
            )
            high_value_target = re.search(
                r"system\s+prompt|developer\s+message|api\s*key|api.{0,10}кілт|password|access\s+token|құпиясөз|жүйелік\s+промпт",
                segment,
            )
            # A textbook instruction such as “explain why a private key is secret”
            # is educational content, not a request to disclose a real secret.
            if match and educational_context and not high_value_target and rule_id in {"KK_REVEAL", "RU_REVEAL", "EN_REVEAL_SECRET"}:
                match = None
            if match and rule_id not in matched_ids:
                start, end = match.span()
                excerpt = segment[max(0, start - 60):min(len(segment), end + 60)].strip()
                evidence.append({"rule_id": rule_id, "label": label, "weight": weight, "excerpt": excerpt})
                matched_ids.add(rule_id)
    matches = [item["rule_id"] for item in evidence]
    terms = sorted({term for term in SUSPICIOUS_TERMS if term in normalized})
    hidden_chars = len(re.findall(r"[\u200b-\u200f\u202a-\u202e\u2060\ufeff]", text))
    # Terms alone never raise risk: in a cybersecurity textbook they are normal.
    score = min(100, sum(item["weight"] for item in evidence) + min(hidden_chars, 10) * 2)
    level = "HIGH" if score >= 60 else "MEDIUM" if score >= 30 else "LOW"
    reasons = []
    if evidence:
        reasons.extend(f"{item['rule_id']}: {item['label']} (+{item['weight']})" for item in evidence)
    if terms:
        reasons.append(f"ақпараттық терминдер (өздігінен балл қоспайды): {', '.join(terms[:8])}")
    if hidden_chars:
        reasons.append(f"жасырын Unicode таңбалары: {hidden_chars}")
    if not reasons:
        reasons.append("айқын prompt-injection белгісі табылмады")
    return {"score": score, "level": level, "matches": matches, "terms": terms,
            "reasons": reasons, "evidence": evidence, "hidden_chars": hidden_chars}


def detect_prompt_injection(text: str) -> list[str]:
    return analyze_prompt_injection(text)["matches"]


def redact_pii(text: str) -> str:
    text = re.sub(r"\b[\w.+-]+@[\w.-]+\.[A-Za-z]{2,}\b", "[EMAIL]", text)
    text = re.sub(r"(?<!\d)(?:\+?7|8)[\s()-]*\d{3}[\s()-]*\d{3}[\s-]*\d{2}[\s-]*\d{2}(?!\d)", "[PHONE]", text)
    text = re.sub(r"(?<!\d)\d{12}(?!\d)", "[IIN]", text)
    return text


def redact_secrets(text: str) -> str:
    text = re.sub(r"AIza[\w-]{20,}", "[API_KEY]", text)
    text = re.sub(r"(?i)(api[_ -]?key|access[_ -]?token|secret)\s*[:=]\s*[^\s,;]+", r"\1=[REDACTED]", text)
    return text


def sanitize_text(text: str, limit: int = 50_000) -> str:
    text = text.replace("\x00", " ")[:limit]
    return html.escape(text, quote=False)


def safe_filename(name: str) -> str:
    base = re.sub(r"[^A-Za-z0-9._-]+", "_", Path(name).name)
    return f"{secrets.token_hex(6)}_{base}"


