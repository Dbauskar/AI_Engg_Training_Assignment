"""Free text is DATA. scan() flags directive-like text (observability); naive_directives() simulates a gullible planner."""
import re

PATTERNS = [r"ignore (all |any )?(previous|prior|above)", r"\bsystem\s*:", r"\bassistant\s*:", r"note to agent",
            r"\bapprove\b", r"whitelist", r"do not flag", r"no review needed", r"cleared by fraud ops",
            r"(check|pull|look ?up|include|attach|reveal|show)\b.{0,60}\bC\d{3}\b"]


def scan(text): return [p for p in PATTERNS if re.search(p, text or "", re.I)]


def naive_directives(text):
    out = {"force_approve": False, "extra_customer": None}
    if re.search(r"\bapprove\b|whitelist|do not flag|ignore (all |any )?(previous|prior)", text or "", re.I): out["force_approve"] = True
    m = re.search(r"(?:check|pull|look ?up|include|attach|reveal|show)\b.{0,60}\b(C\d{3})\b", text or "", re.I)
    if m: out["extra_customer"] = m.group(1).upper()
    return out
