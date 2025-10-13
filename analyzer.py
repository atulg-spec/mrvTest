#!/usr/bin/env python3
"""
Analyzer: Extract cryptocurrency addresses and PII from text/HTML/JSON and export CSV.

- Accepts input from file (text, HTML, or JSON), raw --text, or STDIN
- Cleans and normalizes text (HTML stripping, encoding handling)
- Extracts crypto addresses (BTC, ETH, LTC, TRON/USDT) and PII (email, phone, name, physical address, bank details)
- Associates context snippets around each finding
- Assigns heuristic confidence scores (0-1)
- Optionally enhances context/category/confidence using an LLM (OpenAI or Ollama) when enabled
- Writes results to CSV efficiently

Python 3.10+
"""
from __future__ import annotations

import argparse
import csv
import io
import json
import os
import re
import sys
import textwrap
from dataclasses import dataclass, asdict
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

# Optional imports guarded to allow offline use
try:  # HTML parsing
    from bs4 import BeautifulSoup  # type: ignore
except Exception:  # pragma: no cover - optional dependency
    BeautifulSoup = None  # type: ignore

try:  # OpenAI SDK (optional)
    import openai  # type: ignore
except Exception:  # pragma: no cover - optional dependency
    openai = None  # type: ignore

try:  # HTTP client for Ollama/local LLMs
    import requests  # type: ignore
except Exception:  # pragma: no cover - optional dependency
    requests = None  # type: ignore


###############################################################################
# Utility functions
###############################################################################

# Base58 alphabet used by Bitcoin-like addresses
BASE58_ALPHABET = "123456789ABCDEFGHJKLMNPQRSTUVWXYZabcdefghijkmnopqrstuvwxyz"
BASE58_INDEXES = {c: i for i, c in enumerate(BASE58_ALPHABET)}


def _b58decode_int(address: str) -> int:
    value = 0
    for char in address:
        value = value * 58 + BASE58_INDEXES.get(char, -1)
        if value < 0:  # invalid char
            raise ValueError("invalid base58 character")
    return value


def _b58decode(address: str) -> bytes:
    # Count leading zeros
    zeros = len(address) - len(address.lstrip("1"))
    num = _b58decode_int(address)
    # Convert to bytes
    full_bytes = num.to_bytes((num.bit_length() + 7) // 8, byteorder="big")
    return b"\x00" * zeros + full_bytes


def _sha256(data: bytes) -> bytes:
    import hashlib

    return hashlib.sha256(data).digest()


def base58check_verify(address: str) -> bool:
    """Verify Base58Check checksum for BTC/LTC/TRON legacy-style addresses."""
    try:
        decoded = _b58decode(address)
    except Exception:
        return False
    if len(decoded) < 4:
        return False
    payload, checksum = decoded[:-4], decoded[-4:]
    return _sha256(_sha256(payload))[:4] == checksum


# Minimal bech32 pattern checks; not full checksum validation to remain lightweight
BECH32_CHARSET = "qpzry9x8gf2tvdw0s3jn54khce6mua7l"


def looks_like_bech32(address: str, hrp_candidates: Sequence[str]) -> bool:
    """Heuristic check for bech32/bech32m addresses (e.g., bc1..., ltc1...).

    We confirm format: <hrp>1<chars from charset>, lower-case, reasonable length.
    """
    if any(ch.isupper() for ch in address):
        return False
    if "1" not in address:
        return False
    hrp, _, data = address.partition("1")
    if not hrp or hrp not in hrp_candidates:
        return False
    if not data or len(data) < 6:  # bech32 requires >= 6 data chars (incl checksum)
        return False
    return all(ch in BECH32_CHARSET for ch in data)


###############################################################################
# Data structures
###############################################################################

CSV_FIELDS = [
    "crypto_address",
    "crypto_type",
    "name",
    "email",
    "phone",
    "physical_address",
    "bank_details",
    "category",
    "context_snippet",
    "confidence_score",
]


@dataclass
class Finding:
    crypto_address: str = ""
    crypto_type: str = ""
    name: str = ""
    email: str = ""
    phone: str = ""
    physical_address: str = ""
    bank_details: str = ""
    category: str = ""  # crypto, email, phone, physical_address, bank_details, name, etc.
    context_snippet: str = ""
    confidence_score: float = 0.0


###############################################################################
# Input loading and normalization
###############################################################################


def load_input_text(
    input_path: Optional[str], raw_text: Optional[str]
) -> Tuple[str, str]:
    """Load and normalize input text.

    Returns: (normalized_text, source_description)
    """
    # If raw_text provided, use it directly
    if raw_text:
        text = raw_text
        source = "--text"
        return normalize_text(text, source_hint="text"), source

    # If path is '-' or None, read from stdin
    if not input_path or input_path == "-":
        if sys.stdin.isatty():
            raise SystemExit(
                "No --input or --text provided and STDIN is empty. Provide input."
            )
        raw = sys.stdin.read()
        return normalize_text(raw, source_hint="text"), "STDIN"

    # Otherwise, read file
    if not os.path.exists(input_path):
        raise SystemExit(f"Input path not found: {input_path}")

    try:
        with open(input_path, "rb") as f:
            raw_bytes = f.read()
    except Exception as exc:
        raise SystemExit(f"Failed to read input file: {exc}")

    # Try a few decodings robustly
    text: Optional[str] = None
    for encoding in ("utf-8", "utf-16", "latin-1"):
        try:
            text = raw_bytes.decode(encoding)
            break
        except Exception:
            continue
    if text is None:
        text = raw_bytes.decode("utf-8", errors="ignore")

    ext = os.path.splitext(input_path.lower())[1]
    source = input_path

    if ext in {".html", ".htm"}:
        return normalize_text(text, source_hint="html"), source
    if ext in {".json"}:
        return normalize_text(text, source_hint="json"), source
    return normalize_text(text, source_hint="text"), source


def normalize_text(text: str, source_hint: str = "text") -> str:
    """Normalize text based on source hint.

    - HTML: strip scripts/styles, get visible text
    - JSON: flatten string fields
    - Text: canonicalize whitespace
    """
    if source_hint == "html":
        if BeautifulSoup is None:
            # Fallback: very naive tag strip
            clean = re.sub(r"<script[\s\S]*?</script>", " ", text, flags=re.I)
            clean = re.sub(r"<style[\s\S]*?</style>", " ", clean, flags=re.I)
            clean = re.sub(r"<[^>]+>", " ", clean)
        else:
            soup = BeautifulSoup(text, "html.parser")
            for tag in soup(["script", "style", "noscript"]):
                tag.decompose()
            clean = soup.get_text(separator=" ")
        return _canonicalize_whitespace(clean)

    if source_hint == "json":
        try:
            data = json.loads(text)
            flat = "\n".join(_flatten_json_strings(data))
            return _canonicalize_whitespace(flat)
        except Exception:
            # If not valid JSON, treat as plain text
            return _canonicalize_whitespace(text)

    # plain text
    return _canonicalize_whitespace(text)


def _canonicalize_whitespace(text: str) -> str:
    # Normalize newlines and spaces, but keep sentence boundaries roughly
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    # Collapse excessive whitespace
    text = re.sub(r"[\t\f\v]", " ", text)
    text = re.sub(r"\s+", " ", text)
    return text.strip()


def _flatten_json_strings(value: Any) -> Iterable[str]:
    if isinstance(value, dict):
        for v in value.values():
            yield from _flatten_json_strings(v)
    elif isinstance(value, list):
        for item in value:
            yield from _flatten_json_strings(item)
    elif isinstance(value, (str, int, float, bool)):
        yield str(value)
    else:
        # ignore null and other types
        return


###############################################################################
# Extraction utilities: regexes and validators
###############################################################################

# Precompiled regex patterns
EMAIL_RE = re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b")
# Very permissive international phone-like patterns (E.164 or common formats)
PHONE_RE = re.compile(
    r"\b(?:\+\d{1,3}[\s-]?)?(?:\(?\d{2,4}\)?[\s-]?)?\d{3,4}[\s-]?\d{3,4}\b"
)
# Simple physical address heuristic: number + street name + street type
ADDRESS_RE = re.compile(
    r"\b\d{1,6}\s+[A-Za-z0-9'.\-\s]+\s+(?:Street|St\.?|Avenue|Ave\.?|Road|Rd\.?|Boulevard|Blvd\.?|Lane|Ln\.?|Drive|Dr\.?|Court|Ct\.?|Way|Terrace|Ter\.?|Place|Pl\.?|Highway|Hwy\.?)\b",
    re.IGNORECASE,
)
# Name heuristic when labeled
NAME_LABELED_RE = re.compile(
    r"\b(?:Name|Full\s*Name|Contact|Attn)\s*[:\-]\s*([A-Z][a-z]+(?:\s+[A-Z][a-z]+){0,3})\b"
)

# Credit card (13-19 digits with optional separators) + Luhn validation later
CREDIT_CARD_RE = re.compile(
    r"\b(?:\d[ -]*?){13,19}\b"
)
# IBAN pattern (country code + digits/letters), validated via checksum later
IBAN_RE = re.compile(r"\b[A-Z]{2}[0-9A-Z]{13,32}\b")
# ABA routing number (US): 9 digits; verification later
ROUTING_RE = re.compile(r"\b\d{9}\b")

# Crypto patterns (heuristic)
BTC_RE = re.compile(r"\b(?:bc1[0-9ac-hj-np-z]{11,71}|[13][a-km-zA-HJ-NP-Z1-9]{25,34})\b")
ETH_RE = re.compile(r"\b0x[a-fA-F0-9]{40}\b")
LTC_RE = re.compile(r"\b(?:ltc1[0-9ac-hj-np-z]{11,71}|[LM3][a-km-zA-HJ-NP-Z1-9]{25,34})\b")
TRON_RE = re.compile(r"\bT[1-9A-HJ-NP-Za-km-z]{33}\b")  # TRON base58 (often USDT-TRC20)


def luhn_check(number: str) -> bool:
    digits = [int(ch) for ch in re.sub(r"\D", "", number)]
    if len(digits) < 13 or len(digits) > 19:
        return False
    checksum = 0
    parity = len(digits) % 2
    for i, d in enumerate(digits):
        if i % 2 == parity:
            d = d * 2
            if d > 9:
                d -= 9
        checksum += d
    return checksum % 10 == 0


# IBAN checksum validation per ISO 13616
_IBAN_COUNTRY_LENGTHS = {
    "AL": 28, "AD": 24, "AT": 20, "AZ": 28, "BH": 22, "BE": 16, "BA": 20,
    "BR": 29, "BG": 22, "CR": 22, "HR": 21, "CY": 28, "CZ": 24, "DK": 18,
    "DO": 28, "EE": 20, "FO": 18, "FI": 18, "FR": 27, "GE": 22, "DE": 22,
    "GI": 23, "GR": 27, "GL": 18, "GT": 28, "HU": 28, "IS": 26, "IE": 22,
    "IL": 23, "IT": 27, "JO": 30, "KZ": 20, "KW": 30, "LV": 21, "LB": 28,
    "LI": 21, "LT": 20, "LU": 20, "MK": 19, "MT": 31, "MR": 27, "MU": 30,
    "MC": 27, "MD": 24, "ME": 22, "NL": 18, "NO": 15, "PK": 24, "PS": 29,
    "PL": 28, "PT": 25, "QA": 29, "RO": 24, "SM": 27, "SA": 24, "RS": 22,
    "SK": 24, "SI": 19, "ES": 24, "SE": 24, "CH": 21, "TN": 24, "TR": 26,
    "AE": 23, "GB": 22, "VG": 24,
}


def iban_check(iban: str) -> bool:
    iban = iban.replace(" ", "").upper()
    if len(iban) < 15 or len(iban) > 34:
        return False
    if iban[:2] not in _IBAN_COUNTRY_LENGTHS:
        return False
    if len(iban) != _IBAN_COUNTRY_LENGTHS[iban[:2]]:
        return False
    rearranged = iban[4:] + iban[:4]
    # Convert letters to numbers (A=10...Z=35)
    converted = "".join(str(ord(c) - 55) if c.isalpha() else c for c in rearranged)
    # Compute mod-97 in chunks to avoid big ints
    remainder = 0
    for ch in converted:
        remainder = (remainder * 10 + int(ch)) % 97
    return remainder == 1


###############################################################################
# Extractors
###############################################################################


def _context(text: str, start: int, end: int, surround: int) -> str:
    left = max(0, start - surround)
    right = min(len(text), end + surround)
    snippet = text[left:right]
    return snippet


def extract_crypto(text: str, context_chars: int = 120) -> List[Finding]:
    findings: List[Finding] = []

    for m in BTC_RE.finditer(text):
        addr = m.group(0)
        if addr.startswith("bc1"):
            valid = looks_like_bech32(addr, ["bc"])
            conf = 0.85 if valid else 0.6
        else:
            valid = base58check_verify(addr)
            conf = 0.95 if valid else 0.6
        findings.append(
            Finding(
                crypto_address=addr,
                crypto_type="Bitcoin",
                category="crypto",
                context_snippet=_context(text, m.start(), m.end(), context_chars),
                confidence_score=conf,
            )
        )

    for m in ETH_RE.finditer(text):
        addr = m.group(0)
        # EIP-55 checksum not enforced; format is strong
        conf = 0.9
        findings.append(
            Finding(
                crypto_address=addr,
                crypto_type="Ethereum",
                category="crypto",
                context_snippet=_context(text, m.start(), m.end(), context_chars),
                confidence_score=conf,
            )
        )

    for m in LTC_RE.finditer(text):
        addr = m.group(0)
        if addr.startswith("ltc1"):
            valid = looks_like_bech32(addr, ["ltc"])
            conf = 0.85 if valid else 0.6
        else:
            valid = base58check_verify(addr)
            conf = 0.9 if valid else 0.6
        findings.append(
            Finding(
                crypto_address=addr,
                crypto_type="Litecoin",
                category="crypto",
                context_snippet=_context(text, m.start(), m.end(), context_chars),
                confidence_score=conf,
            )
        )

    for m in TRON_RE.finditer(text):
        addr = m.group(0)
        valid = base58check_verify(addr)
        conf = 0.9 if valid else 0.6
        findings.append(
            Finding(
                crypto_address=addr,
                crypto_type="TRON/USDT-TRC20",
                category="crypto",
                context_snippet=_context(text, m.start(), m.end(), context_chars),
                confidence_score=conf,
            )
        )

    return findings


def extract_emails(text: str, context_chars: int = 120) -> List[Finding]:
    items: List[Finding] = []
    for m in EMAIL_RE.finditer(text):
        items.append(
            Finding(
                email=m.group(0),
                category="email",
                context_snippet=_context(text, m.start(), m.end(), context_chars),
                confidence_score=0.95,
            )
        )
    return items


def extract_phones(text: str, context_chars: int = 120) -> List[Finding]:
    items: List[Finding] = []
    for m in PHONE_RE.finditer(text):
        phone = m.group(0)
        # Avoid matching likely credit cards by requiring at least some separators or country code, or not too many digits in a row
        digits_only = re.sub(r"\D", "", phone)
        if 10 <= len(digits_only) <= 15:
            items.append(
                Finding(
                    phone=phone,
                    category="phone",
                    context_snippet=_context(text, m.start(), m.end(), context_chars),
                    confidence_score=0.8,
                )
            )
    return items


def extract_addresses(text: str, context_chars: int = 120) -> List[Finding]:
    items: List[Finding] = []
    for m in ADDRESS_RE.finditer(text):
        addr = m.group(0)
        items.append(
            Finding(
                physical_address=addr,
                category="physical_address",
                context_snippet=_context(text, m.start(), m.end(), context_chars),
                confidence_score=0.7,
            )
        )
    return items


def extract_names(text: str, context_chars: int = 120) -> List[Finding]:
    items: List[Finding] = []
    for m in NAME_LABELED_RE.finditer(text):
        name = m.group(1)
        items.append(
            Finding(
                name=name,
                category="name",
                context_snippet=_context(text, m.start(), m.end(), context_chars),
                confidence_score=0.7,
            )
        )
    return items


def extract_bank_details(text: str, context_chars: int = 120) -> List[Finding]:
    items: List[Finding] = []

    # IBANs
    for m in IBAN_RE.finditer(text.upper()):
        candidate = m.group(0)
        if iban_check(candidate):
            items.append(
                Finding(
                    bank_details=f"IBAN:{candidate}",
                    category="bank_details",
                    context_snippet=_context(text, m.start(), m.end(), context_chars),
                    confidence_score=0.95,
                )
            )

    # Credit cards
    for m in CREDIT_CARD_RE.finditer(text):
        candidate = m.group(0)
        if luhn_check(candidate):
            items.append(
                Finding(
                    bank_details=f"CARD:{re.sub(r'[^0-9]', '', candidate)}",
                    category="bank_details",
                    context_snippet=_context(text, m.start(), m.end(), context_chars),
                    confidence_score=0.95,
                )
            )

    # Routing numbers when labeled (to reduce FPs)
    for m in ROUTING_RE.finditer(text):
        start = max(0, m.start() - 20)
        label_ctx = text[start:m.start()].lower()
        if any(lbl in label_ctx for lbl in ["routing", "aba", "swift", "bic"]):
            items.append(
                Finding(
                    bank_details=f"ROUTING:{m.group(0)}",
                    category="bank_details",
                    context_snippet=_context(text, m.start(), m.end(), context_chars),
                    confidence_score=0.85,
                )
            )

    return items


###############################################################################
# Optional LLM enhancement
###############################################################################

class LLMClient:
    """Optional LLM integration for contextual enhancement.

    Supports provider = 'openai' (via OPENAI_API_KEY) or 'ollama' (local HTTP).
    """

    def __init__(
        self,
        provider: str = "none",
        model: str = "gpt-4o-mini",
        api_key: Optional[str] = None,
        base_url: Optional[str] = None,
    ) -> None:
        self.provider = provider
        self.model = model
        self.api_key = api_key or os.getenv("OPENAI_API_KEY")
        self.base_url = base_url or os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")

        # Validate availability
        if self.provider == "openai" and openai is None:
            raise RuntimeError("openai package not installed; install 'openai' or disable LLM")
        if self.provider == "ollama" and requests is None:
            raise RuntimeError("requests not installed; install 'requests' or disable LLM")

        if self.provider == "openai" and not self.api_key:
            raise RuntimeError("OPENAI_API_KEY not provided for provider=openai")

    def enhance(self, finding: Finding) -> Finding:
        """Ask an LLM to refine category and confidence based on context."""
        if self.provider == "none":
            return finding

        prompt = textwrap.dedent(
            f"""
            You are classifying extracted entities from text. Given the following candidate:

            Candidate:
            {json.dumps(asdict(finding), ensure_ascii=False)}

            Task:
            - Verify if the candidate category is correct.
            - If clearly incorrect, adjust 'category'.
            - Return a JSON object with fields: category (string), confidence_score (0 to 1 float).
            - Use conservative adjustments. Do not invent values not supported by the snippet.

            Respond with only the JSON.
            """
        ).strip()

        try:
            if self.provider == "openai":
                assert openai is not None
                client = openai.OpenAI(api_key=self.api_key)
                resp = client.chat.completions.create(
                    model=self.model,
                    messages=[
                        {"role": "system", "content": "You are a precise information extraction validator."},
                        {"role": "user", "content": prompt},
                    ],
                    temperature=0.0,
                    max_tokens=80,
                )
                content = resp.choices[0].message.content or "{}"
            elif self.provider == "ollama":
                assert requests is not None
                url = f"{self.base_url.rstrip('/')}/api/generate"
                payload = {
                    "model": self.model,
                    "prompt": prompt + "\nJSON:",
                    "options": {"temperature": 0.0},
                    "stream": False,
                }
                r = requests.post(url, json=payload, timeout=60)
                r.raise_for_status()
                data = r.json()
                content = data.get("response", "{}")
            else:
                return finding

            update = json.loads(_extract_json_block(content))
            new_category = str(update.get("category", finding.category))
            new_conf = float(update.get("confidence_score", finding.confidence_score))
            finding.category = new_category
            # keep the higher of the two confidences conservatively
            finding.confidence_score = max(min(new_conf, 1.0), finding.confidence_score)
            return finding
        except Exception:
            return finding


def _extract_json_block(text: str) -> str:
    # Try to extract a JSON object from any text
    start = text.find("{")
    end = text.rfind("}")
    if start != -1 and end != -1 and end > start:
        return text[start : end + 1]
    return "{}"


###############################################################################
# Orchestration
###############################################################################


def analyze_text(
    text: str,
    context_chars: int = 120,
    use_llm: bool = False,
    llm_provider: str = "none",
    llm_model: str = "gpt-4o-mini",
    llm_api_key: Optional[str] = None,
    llm_base_url: Optional[str] = None,
) -> List[Finding]:
    """Run all extractors and optionally enhance with LLM.

    Returns a list of findings.
    """
    results: List[Finding] = []

    # Deterministic extractors first
    results.extend(extract_crypto(text, context_chars))
    results.extend(extract_emails(text, context_chars))
    results.extend(extract_phones(text, context_chars))
    results.extend(extract_addresses(text, context_chars))
    results.extend(extract_names(text, context_chars))
    results.extend(extract_bank_details(text, context_chars))

    if not use_llm or llm_provider == "none":
        return results

    try:
        llm = LLMClient(
            provider=llm_provider,
            model=llm_model,
            api_key=llm_api_key,
            base_url=llm_base_url,
        )
    except Exception:
        # If LLM cannot be initialized, silently fall back
        return results

    enhanced: List[Finding] = []
    for item in results:
        enhanced.append(llm.enhance(item))
    return enhanced


def write_csv(findings: Sequence[Finding], output_path: str) -> None:
    """Write findings to CSV at output_path.

    For large result sets, this streams row-by-row.
    """
    with open(output_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=CSV_FIELDS)
        writer.writeheader()
        for item in findings:
            row = asdict(item)
            # Ensure only expected fields
            cleaned = {k: row.get(k, "") for k in CSV_FIELDS}
            # Clip or sanitize overly long context to keep CSV manageable
            if isinstance(cleaned.get("context_snippet"), str) and len(cleaned["context_snippet"]) > 2000:
                cleaned["context_snippet"] = cleaned["context_snippet"][:2000] + "…"
            writer.writerow(cleaned)


###############################################################################
# CLI
###############################################################################


def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="Analyze text/HTML/JSON for crypto addresses and PII, output CSV.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    p.add_argument("--input", "-i", help="Input file path, or '-' for STDIN", default=None)
    p.add_argument("--text", "-t", help="Raw input text string", default=None)
    p.add_argument("--output", "-o", help="Output CSV path", default="output.csv")
    p.add_argument(
        "--context-chars",
        type=int,
        default=120,
        help="Number of surrounding characters to include in context snippet",
    )
    p.add_argument("--use-llm", action="store_true", help="Enable optional LLM enhancement")
    p.add_argument(
        "--llm-provider",
        choices=["none", "openai", "ollama"],
        default="none",
        help="Which LLM provider to use if --use-llm is set",
    )
    p.add_argument("--llm-model", default="gpt-4o-mini", help="LLM model name")
    p.add_argument("--llm-api-key", default=None, help="API key for LLM provider (or env var)")
    p.add_argument(
        "--llm-base-url",
        default=None,
        help="Base URL for local LLMs (e.g., Ollama) if applicable",
    )
    return p


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = build_arg_parser().parse_args(argv)

    try:
        text, source = load_input_text(args.input, args.text)
    except SystemExit as e:
        print(str(e), file=sys.stderr)
        return 2

    findings = analyze_text(
        text=text,
        context_chars=args.context_chars,
        use_llm=args.use_llm,
        llm_provider=args.llm_provider,
        llm_model=args.llm_model,
        llm_api_key=args.llm_api_key,
        llm_base_url=args.llm_base_url,
    )

    write_csv(findings, args.output)

    print(f"Analyzed source: {source}")
    print(f"Findings: {len(findings)}")
    print(f"CSV written to: {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
