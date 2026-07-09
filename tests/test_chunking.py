from rag_pipeline.chunking import chunk_document
from rag_pipeline.documents import Document


def test_short_document_is_single_chunk():
    doc = Document(text="One short paragraph.", metadata={"source": "a.md"})
    chunks = chunk_document(doc, chunk_size=200, overlap=20)
    assert len(chunks) == 1
    assert chunks[0].source == "a.md"


def test_paragraphs_are_packed_up_to_chunk_size():
    paras = [f"Paragraph number {i} with some words in it." for i in range(20)]
    doc = Document(text="\n\n".join(paras))
    chunks = chunk_document(doc, chunk_size=150, overlap=0)
    assert len(chunks) > 1
    assert all(len(c.text) <= 200 for c in chunks)


def test_overlap_carries_tail_of_previous_chunk():
    paras = ["A" * 100, "B" * 100, "C" * 100]
    doc = Document(text="\n\n".join(paras))
    chunks = chunk_document(doc, chunk_size=110, overlap=30)
    assert len(chunks) == 3
    assert chunks[1].text.startswith("A" * 30)


def test_oversized_paragraph_splits_on_sentences():
    long_para = " ".join(f"Sentence number {i} ends here." for i in range(60))
    doc = Document(text=long_para)
    chunks = chunk_document(doc, chunk_size=200, overlap=0)
    assert len(chunks) > 1
    assert all(len(c.text) < 400 for c in chunks)


def test_chunk_metadata_has_index_and_total():
    doc = Document(text="\n\n".join(["word " * 50] * 4), metadata={"source": "x"})
    chunks = chunk_document(doc, chunk_size=120, overlap=0)
    assert chunks[0].metadata["chunk_index"] == 0
    assert chunks[0].metadata["total_chunks"] == len(chunks)
