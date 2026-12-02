"""
Reads the documents uploaded on the /admin page (saved in data/uploads/ in the GitHub repo)
and turns them into chunks, the same way chunker.py does for PDFs and web_loader.py for pages.

Supported: .pdf, .docx (Word), .txt and .md.
Each chunk's name starts with the company ("Transaccelors document (price-list.pdf): ..."),
so the "only search this company" filter in the search keeps these chunks.
"""
from pathlib import Path

from langchain_core.documents import Document

from chunker import _load_pdf, _split_documents, _prefix_source_file, table_to_chunks

ALLOWED_TYPES = (".pdf", ".docx", ".txt", ".md")


def document_name(company, filename):
    """'transaccelors', 'price-list.pdf' -> 'Transaccelors document (price-list.pdf)'"""
    return f"{company.capitalize()} document ({filename})" if company else f"Document ({filename})"


def _word_file(path):
    """Prose and tables of a Word file: (text, [rows of each table])."""
    import docx  # only needed when there is a Word file
    doc = docx.Document(path)
    text = "\n\n".join(p.text.strip() for p in doc.paragraphs if p.text.strip())
    tables = [[[cell.text for cell in row.cells] for row in table.rows] for table in doc.tables]
    return text, tables


def _load_one(path, company, chunk_size, chunk_overlap, max_table_chars):
    name = document_name(company, path.name)
    suffix = path.suffix.lower()
    table_docs = []

    if suffix == ".pdf":
        prose_docs, table_docs = _load_pdf(path, max_table_chars)
        for doc in prose_docs + table_docs:
            doc.metadata["source_file"] = name
    elif suffix == ".docx":
        text, tables = _word_file(path)
        meta = {"source_file": name, "page": 1}
        prose_docs = [Document(page_content=text, metadata={**meta, "type": "text"})] if text else []
        for t_idx, rows in enumerate(tables):
            for c_idx, piece in enumerate(table_to_chunks(rows, max_table_chars)):
                table_docs.append(Document(page_content=piece, metadata={
                    **meta, "type": "table", "table_index": t_idx, "part": c_idx}))
    else:  # .txt / .md
        text = path.read_text(encoding="utf-8", errors="replace").strip()
        prose_docs = [Document(page_content=text, metadata={"source_file": name, "page": 1, "type": "text"})] if text else []

    chunks = _split_documents(prose_docs, chunk_size=chunk_size, chunk_overlap=chunk_overlap)
    return chunks + _prefix_source_file(table_docs)


def load_uploaded_files(folder, company, chunk_size, chunk_overlap, max_table_chars=1500):
    """Chunks of every supported file in folder. A file that cannot be read is skipped
    (with a warning), so one broken upload never stops the chatbot from starting."""
    folder = Path(folder)
    files = sorted(p for p in folder.glob("*") if p.is_file() and p.suffix.lower() in ALLOWED_TYPES) \
        if folder.exists() else []
    if not files:
        print(f"No uploaded documents in {folder}")
        return []

    chunks = []
    for path in files:
        try:
            file_chunks = _load_one(path, company, chunk_size, chunk_overlap, max_table_chars)
        except Exception as error:
            print(f"WARNING: could not read uploaded file {path.name}: {error}")
            continue
        if not file_chunks:
            print(f"WARNING: no text found in uploaded file {path.name} (a scanned PDF?)")
        chunks.extend(file_chunks)
    print(f"Uploaded documents: {len(files)} file(s), {len(chunks)} chunks\n")
    return chunks
