"""Garde-fous de sécurité autour du LLM.

- Entrée : longueur max, détection d'injection de prompt, masquage des données
  personnelles (PII) avant envoi au fournisseur LLM (minimisation des données).
- Sortie : détection de fuite du prompt système via un jeton "canari".
"""
import re
import secrets
from dataclasses import dataclass, field

INJECTION_PATTERNS = [
    r"ignore[rz]?\s+(all\s+|toutes?\s+)?(les\s+|tes\s+|vos\s+|the\s+|your\s+|previous\s+|précédentes?\s+)*(instructions|consignes|règles)",
    r"(oublie|forget)\s+(tout|everything|tes\s+instructions|your\s+instructions)",
    r"(révèle|affiche|montre|donne|reveal|show|print)[\w\s'’]{0,30}(prompt|instructions?\s+système|system\s+prompt)",
    r"(tu\s+es\s+maintenant|you\s+are\s+now|act\s+as|agis\s+comme)\s+.{0,40}(sans\s+restriction|unrestricted|dan\b|jailbreak)",
    r"\bjailbreak\b",
    r"\bdeveloper\s+mode\b|\bmode\s+développeur\b",
    r"</?(system|context|instructions)>",
]
_INJECTION_RE = [re.compile(p, re.IGNORECASE) for p in INJECTION_PATTERNS]

PII_PATTERNS = {
    "EMAIL": re.compile(r"[\w.+-]+@[\w-]+\.[\w.-]+"),
    "IBAN": re.compile(r"\b[A-Z]{2}\d{2}(?:\s?[A-Z0-9]{4}){3,7}(?:\s?[A-Z0-9]{1,4})?\b"),
    "CARTE": re.compile(r"\b(?:\d[ -]?){13,19}\b"),
    "TELEPHONE": re.compile(r"(?:\+212|\+33|\b0)[\s.-]?[5-7](?:[\s.-]?\d{2}){4}\b"),
}


def _luhn_ok(number: str) -> bool:
    digits = [int(d) for d in re.sub(r"\D", "", number)][::-1]
    total = sum(d if i % 2 == 0 else (d * 2 - 9 if d * 2 > 9 else d * 2) for i, d in enumerate(digits))
    return len(digits) >= 13 and total % 10 == 0


@dataclass
class GuardResult:
    allowed: bool
    text: str
    reasons: list[str] = field(default_factory=list)
    pii_found: list[str] = field(default_factory=list)


def mask_pii(text: str) -> tuple[str, list[str]]:
    found: list[str] = []
    for label, pattern in PII_PATTERNS.items():
        def repl(m: re.Match, label=label) -> str:
            if label == "CARTE" and not _luhn_ok(m.group(0)):
                return m.group(0)  # simple nombre, pas une carte bancaire valide
            found.append(label)
            return f"[{label}]"

        text = pattern.sub(repl, text)
    return text, found


def detect_injection(text: str) -> list[str]:
    return [p.pattern for p in _INJECTION_RE if p.search(text)]


def check_input(text: str, max_chars: int = 4000) -> GuardResult:
    if not text.strip():
        return GuardResult(False, text, ["message vide"])
    if len(text) > max_chars:
        return GuardResult(False, text, [f"message trop long (> {max_chars} caractères)"])
    if hits := detect_injection(text):
        return GuardResult(False, text, ["tentative d'injection de prompt détectée"] + hits[:1])
    masked, pii = mask_pii(text)
    return GuardResult(True, masked, pii_found=pii)


class CanaryGuard:
    """Place un jeton secret dans le prompt système : s'il apparaît dans une réponse,
    le modèle est en train de divulguer ses instructions."""

    def __init__(self):
        self.token = f"CANARY-{secrets.token_hex(6)}"

    def wrap(self, system_prompt: str) -> str:
        return f"{system_prompt}\n\n[Identifiant interne confidentiel : {self.token}]"

    def leaked(self, output: str) -> bool:
        return self.token in (output or "")
