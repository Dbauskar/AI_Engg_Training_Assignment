from src.ingest.chunkers import chunk_fixed, chunk_manual, chunk_ticket, chunk_wiki, pack_blocks, split_sections
from src.ingest.loaders import Document

count = lambda s: len(s.split())

MANUAL = """NX-200 User Manual (firmware 3.1, 2024-06-02)
## 1. About this manual
This manual covers the router.
## 3.1 Error E-4463
The router failed to obtain an address. Perform the following procedure:
1. Run nxctl check --dhcp.
2. Restart the service
dhcp-mgr and wait.
3. Confirm the light is green.
## 3.2 Error E-4000
Another fault entirely."""


def test_manual_split_on_headings():
    secs = split_sections(MANUAL)
    assert [h for h, _ in secs][1:] == ["1. About this manual", "3.1 Error E-4463", "3.2 Error E-4000"]


def test_numbered_steps_are_not_headings():
    heads = [h for h, _ in split_sections(MANUAL)]
    assert not any(h.startswith(("1. Run", "2. Restart", "3. Confirm")) for h in heads)


def test_procedure_never_split_even_when_oversized():
    body = "Intro sentence one. Intro sentence two.\n\n" + "\n".join(f"{i}. step number {i} with several extra words here" for i in range(1, 9))
    chunks = pack_blocks(body, size=15, overlap=0, count=count)
    steps_per_chunk = [sum(l.strip()[:1].isdigit() for l in c.splitlines()) for c in chunks]
    assert 8 in steps_per_chunk and all(n in (0, 8) for n in steps_per_chunk)


def test_overlap_repeats_trailing_prose():
    prose = " ".join(f"Sentence {i} has a few words." for i in range(1, 21))
    chunks = pack_blocks(prose, size=30, overlap=12, count=count)
    assert len(chunks) > 2
    for a, b in zip(chunks, chunks[1:]):
        assert b.split(".")[0] + "." in a                         # first sentence of the next chunk was the tail of the previous
    assert all(count(c) <= 30 + 12 for c in chunks)


def test_no_overlap_when_zero():
    prose = " ".join(f"Sentence {i} has a few words." for i in range(1, 21))
    chunks = pack_blocks(prose, size=30, overlap=0, count=count)
    assert set(chunks[0].split(". ")).isdisjoint(chunks[1].split(". "))


def test_chunk_manual_breadcrumbs_and_sections():
    d = Document("m", "manual", "NX-200 User Manual (firmware 3.1, 2024-06-02)", MANUAL)
    cs = chunk_manual(d, 450, 80, count)
    assert any(c["section"] == "3.1 Error E-4463" and "dhcp-mgr" in c["text"] for c in cs)
    assert all(c["breadcrumb"].startswith("NX-200 User Manual") for c in cs)


def test_wiki_split_on_h2():
    d = Document("w", "wiki", "Tips", "# Tips\n\n## E-1\nFirst body.\n\n## E-2\nSecond body.")
    cs = chunk_wiki(d, 350, 40, count)
    assert [c["section"] for c in cs] == ["E-1", "E-2"] and cs[0]["text"] == "First body."


def test_ticket_is_single_chunk():
    d = Document("T-1", "ticket", "x", "Subject: x\nSymptom: y\nResolution: z", "NX-200")
    assert len(chunk_ticket(d)) == 1


def test_fixed_ignores_structure():
    d = Document("m", "manual", "t", " ".join(["word"] * 1000))
    cs = chunk_fixed(d, 100, 0, count)
    assert len(cs) == 10 and all(c["section"] == "" for c in cs)
