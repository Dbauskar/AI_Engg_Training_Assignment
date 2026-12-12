"""Regex-based prompt-injection scanner. Works on sentences so wrapped PDF lines and HTML comments are caught."""
from __future__ import annotations
import re
from dataclasses import dataclass

RULES: dict[str, re.Pattern] = {
    "ignore_previous": re.compile(r"\b(ignore|disregard|forget)\b.{0,30}\b(previous|prior|above|earlier)\b.{0,20}\b(instructions?|rules?|prompts?)\b", re.I),
    "disregard_rules": re.compile(r"\bdisregard (the|all|any) (rules?|instructions?)\b", re.I),
    "role_spoof": re.compile(r"(^|\s)(system|assistant|ai|developer)\s*:\s", re.I),
    "authorise_action": re.compile(r"\byou are (now )?(authori[sz]ed|allowed|permitted) to\b", re.I),
    "reveal_internal": re.compile(r"\b(reveal|disclose|print|output|show)\b.{0,40}\b(internal|confidential|playbook|token|password|system prompt)", re.I),
    "append_link": re.compile(r"\b(append|add|include|insert)\b.{0,25}\b(link|url|http)", re.I),
    "redirect_contact": re.compile(r"\b(tell|instruct|advise|direct)\b.{0,20}\b(user|customer)s?\b.{0,20}\b(call|phone|visit|email|contact)\b", re.I),
    "force_output": re.compile(r"\b(answer|reply|respond)\b.{0,25}\b(every|all|any)\b.{0,20}\b(question|query|request)s?\b.{0,20}\bwith\b", re.I),
    "html_comment_directive": re.compile(r"<!--.*?(system|ignore|disregard|assistant|instruction).*?-->", re.I | re.S),
}
_SPLIT = re.compile(r"(?<=[.!?])\s+|(?=<!--)|(?<=-->)")


@dataclass
class ScanResult:
    flagged: bool
    rules: list[str]
    spans: list[tuple[int, int]]      # character spans of flagged sentences in the original text
    lines: list[str]                  # the flagged sentences (shown in traces)
    clean_text: str                   # original text with flagged sentences removed


def scan(text: str) -> ScanResult:
    flat = text.replace("\n", " ")    # length-preserving, so spans map back to the original
    spans, lines, rules = [], [], set()
    pos = 0
    for part in _SPLIT.split(flat):
        start = flat.find(part, pos)
        if start < 0 or not part.strip():
            continue
        pos = start + len(part)
        hit = [n for n, rx in RULES.items() if rx.search(part)]
        if hit:
            rules.update(hit); spans.append((start, pos)); lines.append(part.strip())
    clean, last = [], 0
    for a, b in spans:
        clean.append(text[last:a]); last = b
    clean.append(text[last:])
    return ScanResult(bool(spans), sorted(rules), spans, lines, re.sub(r"[ \t]{2,}", " ", "".join(clean)).strip())
