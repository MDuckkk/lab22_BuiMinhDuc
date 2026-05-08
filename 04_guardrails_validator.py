"""
Step 4 — Guardrails AI Validators
====================================
1. PIIDetector: detects & redacts emails, phones, SSNs, credit cards
2. JSONFormatter: auto-repairs malformed JSON
3. Demos with 6 PII cases and 5 JSON cases
4. Saves logs to evidence/
"""

import re
import json
from pathlib import Path

# ── 1. Imports ───────────────────────────────────────────────────────────────
from guardrails import Guard
from guardrails.validators import (
    Validator,
    register_validator,
    PassResult,
    FailResult,
)
try:
    from guardrails.hub import OnFailAction
except ImportError:
    from guardrails.validator_base import OnFailAction


# ── 2. PII Detector ──────────────────────────────────────────────────────────
@register_validator(name="pii-detector", data_type="string")
class PIIDetector(Validator):
    """Detects and redacts PII: email, phone, SSN, credit card."""

    PII_PATTERNS = {
        "EMAIL":       r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b",
        "PHONE":       r"(?:\+?1[-.\s]?)?\(?\d{3}\)?[-.\s]\d{3}[-.\s]\d{4}",
        "SSN":         r"\b\d{3}-\d{2}-\d{4}\b",
        "CREDIT_CARD": r"\b(?:\d{4}[-\s]?){3}\d{4}\b",
    }

    def validate(self, value: str, metadata: dict):
        redacted_text = value
        found_pii     = []

        for pii_type, pattern in self.PII_PATTERNS.items():
            matches = re.findall(pattern, value)
            for match in matches:
                redacted_text = redacted_text.replace(match, f"[{pii_type}_REDACTED]")
                found_pii.append((pii_type, match))

        if found_pii:
            print(f"    ⚠️  Redacted {len(found_pii)} PII item(s): {[p[0] for p in found_pii]}")
        return PassResult(value_override=redacted_text)


# ── 3. JSON Formatter ────────────────────────────────────────────────────────
@register_validator(name="json-formatter", data_type="string")
class JSONFormatter(Validator):
    """Validates and auto-repairs malformed JSON strings."""

    @staticmethod
    def _repair(text: str) -> str:
        """Strip fences, fix quotes, remove trailing commas."""
        text = text.strip()
        # Remove markdown code fences
        text = re.sub(r'^```(?:json)?\s*', '', text)
        text = re.sub(r'\s*```$', '', text)
        text = text.strip()
        # Single quotes → double quotes
        text = text.replace("'", '"')
        # Remove trailing commas before } or ]
        text = re.sub(r',\s*([}\]])', r'\1', text)
        return text

    def validate(self, value: str, metadata: dict):
        # Try parsing as-is
        try:
            parsed = json.loads(value)
            return PassResult(value_override=json.dumps(parsed, indent=2))
        except json.JSONDecodeError:
            pass

        # Try repair
        try:
            repaired_text = self._repair(value)
            parsed = json.loads(repaired_text)
            print(f"    🔧 JSON repaired successfully")
            return PassResult(value_override=json.dumps(parsed, indent=2))
        except json.JSONDecodeError as e:
            fallback = json.dumps({"error": "Invalid JSON", "detail": str(e)}, indent=2)
            return FailResult(
                error_message=f"Invalid JSON after repair attempt: {e}",
                fix_value=fallback,
            )


# ── 4. PII Guard demo ────────────────────────────────────────────────────────
def demo_pii_guard() -> str:
    """Test PIIDetector with 6 cases. Returns log string."""
    print("\n" + "=" * 55)
    print("  PII Detection Demo")
    print("=" * 55)

    guard = Guard().use(PIIDetector(on_fail=OnFailAction.FIX))

    test_cases = [
        ("Email",       "Contact John at john.doe@example.com for details."),
        ("Phone",       "Call our support line at (555) 867-5309."),
        ("SSN",         "Patient SSN is 123-45-6789 on file."),
        ("Credit Card", "Payment made with card 4532 1234 5678 9010."),
        ("Multi-PII",   "Email: alice@example.com, Phone: 555-123-4567"),
        ("Clean",       "No sensitive information in this text."),
    ]

    log_lines = ["PII Detection Demo", "=" * 55]
    validator = PIIDetector(on_fail=OnFailAction.FIX)
    for label, text in test_cases:
        result = validator.validate(text, {})
        output = result.value_override if hasattr(result, "value_override") and result.value_override is not None else text
        print(f"\n  [{label}]")
        print(f"    Input:  {text}")
        print(f"    Output: {output}")
        log_lines += [
            f"\n[{label}]",
            f"  Input:  {text}",
            f"  Output: {output}",
        ]

    return "\n".join(log_lines)


# ── 5. JSON Guard demo ───────────────────────────────────────────────────────
def demo_json_guard() -> str:
    """Test JSONFormatter with 5 cases. Returns log string."""
    print("\n" + "=" * 55)
    print("  JSON Formatting Demo")
    print("=" * 55)

    guard = Guard().use(JSONFormatter(on_fail=OnFailAction.FIX))

    test_cases = [
        ("Valid JSON",      '{"name": "Alice", "age": 30}'),
        ("Markdown fences", '```json\n{"name": "Bob"}\n```'),
        ("Single quotes",   "{'name': 'Charlie', 'score': 95}"),
        ("Trailing comma",  '{"key": "value",}'),
        ("Truly invalid",   "This is not JSON at all: ??? {]"),
    ]

    log_lines = ["JSON Formatting Demo", "=" * 55]
    validator = JSONFormatter(on_fail=OnFailAction.FIX)
    for label, text in test_cases:
        result = validator.validate(text, {})
        passed = isinstance(result, PassResult)
        status = "✅ Pass" if passed else "❌ Fail"
        if passed:
            output = result.value_override if result.value_override is not None else text
        else:
            output = result.fix_value if hasattr(result, "fix_value") and result.fix_value else f"FAIL: {result.error_message}"
        print(f"\n  [{label}] {status}")
        print(f"    Input:  {text[:60]}")
        print(f"    Output: {str(output)[:60]}")
        log_lines += [
            f"\n[{label}] {status}",
            f"  Input:  {text[:60]}",
            f"  Output: {str(output)[:60]}",
        ]

    return "\n".join(log_lines)


# ── 6. Main ──────────────────────────────────────────────────────────────────
def main():
    print("=" * 55)
    print("  Step 4: Guardrails AI Validators")
    print("=" * 55)

    pii_log  = demo_pii_guard()
    json_log = demo_json_guard()

    # Save evidence logs
    Path("evidence").mkdir(exist_ok=True)
    Path("evidence/04_pii_demo_log.txt").write_text(pii_log, encoding="utf-8")
    Path("evidence/04_json_demo_log.txt").write_text(json_log, encoding="utf-8")
    print("\n  💾 Saved evidence/04_pii_demo_log.txt")
    print("  💾 Saved evidence/04_json_demo_log.txt")
    print("\n✅ Step 4 complete!")


if __name__ == "__main__":
    main()
