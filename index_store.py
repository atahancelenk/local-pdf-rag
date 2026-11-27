"""Build and load local FAISS indexes, one completed PDF at a time."""

import hashlib
import json
import os
from pathlib import Path
import shutil
import tempfile

import faiss
import pymupdf
from langchain_community.docstore.in_memory import InMemoryDocstore
from langchain_community.vectorstores import FAISS
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter


INDEX_ROOT = Path(__file__).resolve().parent / "data" / "indexes"
CHUNK_SIZE = 1000
CHUNK_OVERLAP = 150
BATCH_SIZE = 8
DEFAULT_COLLECTION = "Genel"
ALL_COLLECTIONS = "Tümü"


def model_directory(model: str) -> Path:
    key = hashlib.sha256(model.encode("utf-8")).hexdigest()[:16]
    return INDEX_ROOT / key


def _collection_state(model: str) -> dict:
    path = model_directory(model) / "collections.json"
    if not path.exists():
        return {"names": [DEFAULT_COLLECTION], "assignments": {}}
    data = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise ValueError("Koleksiyon kayıtları okunamadı.")
    if "names" in data and "assignments" in data:
        if not isinstance(data["names"], list) or not isinstance(data["assignments"], dict):
            raise ValueError("Koleksiyon kayıtları okunamadı.")
        return data
    # Önceki sürüm yalnızca PDF -> koleksiyon eşlemesini kaydediyordu.
    names = [DEFAULT_COLLECTION, *sorted({name for name in data.values() if isinstance(name, str) and name != DEFAULT_COLLECTION}, key=str.casefold)]
    return {"names": names, "assignments": data}


def _validate_collection(collection: str) -> str:
    name = collection.strip()
    if not name or len(name) > 60 or name.casefold() == ALL_COLLECTIONS.casefold():
        raise ValueError("1–60 karakterlik bir koleksiyon adı girin; 'Tümü' ayrılmıştır.")
    return name


def _save_collection_state(model: str, state: dict) -> None:
    parent = model_directory(model)
    parent.mkdir(parents=True, exist_ok=True)
    fd, temporary = tempfile.mkstemp(prefix=".collections-", suffix=".json", dir=parent)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as file:
            json.dump(state, file, ensure_ascii=False, indent=2)
        os.replace(temporary, parent / "collections.json")
    finally:
        if os.path.exists(temporary):
            os.remove(temporary)


def list_collections(model: str) -> list[str]:
    return _collection_state(model)["names"]


def create_collection(model: str, collection: str) -> None:
    name = _validate_collection(collection)
    state = _collection_state(model)
    if any(existing.casefold() == name.casefold() for existing in state["names"]):
        raise ValueError("Bu koleksiyon zaten var.")
    state["names"].append(name)
    _save_collection_state(model, state)


def rename_collection(model: str, old_name: str, new_name: str) -> None:
    name = _validate_collection(new_name)
    state = _collection_state(model)
    if old_name == DEFAULT_COLLECTION or old_name not in state["names"]:
        raise ValueError("Bu koleksiyon yeniden adlandırılamaz.")
    if any(existing != old_name and existing.casefold() == name.casefold() for existing in state["names"]):
        raise ValueError("Bu koleksiyon adı zaten kullanılıyor.")
    state["names"][state["names"].index(old_name)] = name
    state["assignments"] = {index_id: (name if assigned == old_name else assigned) for index_id, assigned in state["assignments"].items()}
    _save_collection_state(model, state)


def delete_collection(model: str, collection: str) -> int:
    state = _collection_state(model)
    if collection == DEFAULT_COLLECTION or collection not in state["names"]:
        raise ValueError("Bu koleksiyon silinemez.")
    state["names"].remove(collection)
    moved = 0
    for index_id, assigned in state["assignments"].items():
        if assigned == collection:
            state["assignments"][index_id] = DEFAULT_COLLECTION
            moved += 1
    _save_collection_state(model, state)
    return moved


def set_collection(model: str, index_id: str, collection: str) -> None:
    name = _validate_collection(collection)
    if index_id != Path(index_id).name or not (model_directory(model) / index_id / "index.faiss").is_file():
        raise ValueError("Kaydedilmiş PDF bulunamadı.")
    state = _collection_state(model)
    if name not in state["names"]:
        raise ValueError("Önce koleksiyonu oluşturun.")
    state["assignments"][index_id] = name
    _save_collection_state(model, state)


def list_indexes(model: str) -> list[dict]:
    parent = model_directory(model)
    found = []
    if not parent.exists():
        return found
    assignments = _collection_state(model)["assignments"]
    for directory in parent.iterdir():
        if not directory.is_dir() or not (directory / "index.faiss").is_file():
            continue
        try:
            metadata = json.loads((directory / "documents.json").read_text(encoding="utf-8"))
            if metadata["model"] == model and metadata["chunk_size"] == CHUNK_SIZE and metadata["chunk_overlap"] == CHUNK_OVERLAP:
                found.append({"id": directory.name, "path": directory, "source": metadata["source"], "pages": metadata["pages"], "chunks": len(metadata["documents"]), "collection": assignments.get(directory.name, DEFAULT_COLLECTION)})
        except (OSError, ValueError, KeyError, TypeError):
            continue
    return sorted(found, key=lambda item: item["source"].casefold())


def _write_index(vectorstore: FAISS, directory: Path, model: str, source: str, pages: int) -> None:
    faiss.write_index(vectorstore.index, str(directory / "index.faiss"))
    documents = []
    for position in range(vectorstore.index.ntotal):
        doc_id = vectorstore.index_to_docstore_id[position]
        doc = vectorstore.docstore.search(doc_id)
        documents.append({"id": doc_id, "page_content": doc.page_content, "metadata": doc.metadata})
    payload = {
        "model": model,
        "source": source,
        "pages": pages,
        "chunk_size": CHUNK_SIZE,
        "chunk_overlap": CHUNK_OVERLAP,
        "documents": documents,
    }
    (directory / "documents.json").write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")


def _load_index(directory: Path, embeddings) -> FAISS:
    payload = json.loads((directory / "documents.json").read_text(encoding="utf-8"))
    index = faiss.read_index(str(directory / "index.faiss"))
    documents = payload["documents"]
    if index.ntotal != len(documents):
        raise ValueError(f"Eksik veya bozuk indeks: {directory}")
    docstore = InMemoryDocstore({item["id"]: Document(page_content=item["page_content"], metadata=item["metadata"]) for item in documents})
    mapping = {position: item["id"] for position, item in enumerate(documents)}
    return FAISS(embedding_function=embeddings, index=index, docstore=docstore, index_to_docstore_id=mapping)


def load_all_indexes(model: str, embeddings) -> tuple[FAISS | None, list[dict]]:
    stores, entries = load_indexes(model, embeddings)
    combined = None
    for entry in entries:
        part = stores[entry["id"]]
        if combined is None:
            combined = part
        else:
            combined.merge_from(part)
    return combined, entries


def load_indexes(model: str, embeddings) -> tuple[dict[str, FAISS], list[dict]]:
    entries = list_indexes(model)
    return {entry["id"]: _load_index(entry["path"], embeddings) for entry in entries}, entries


def search_indexes(stores: dict[str, FAISS], entries: list[dict], embeddings, collection: str, query: str, k: int) -> list[Document]:
    selected = [entry for entry in entries if collection == ALL_COLLECTIONS or entry["collection"] == collection]
    if not selected:
        return []
    query_vector = embeddings.embed_query(query)
    matches = []
    for entry in selected:
        matches.extend(stores[entry["id"]].similarity_search_with_score_by_vector(query_vector, k=k))
    matches.sort(key=lambda match: match[1])
    return [document for document, _ in matches[:k]]


def index_pdf(data: bytes, source: str, model: str, embeddings, progress=None, collection: str = DEFAULT_COLLECTION) -> tuple[bool, int]:
    """Return (created, chunk_count). Only completed files become visible."""
    collection = _validate_collection(collection)
    if collection not in list_collections(model):
        raise ValueError("Önce koleksiyonu oluşturun.")
    parent = model_directory(model)
    parent.mkdir(parents=True, exist_ok=True)
    file_hash = hashlib.sha256(data).hexdigest()
    target = parent / f"{file_hash}-{CHUNK_SIZE}-{CHUNK_OVERLAP}"
    if (target / "index.faiss").is_file() and (target / "documents.json").is_file():
        metadata = json.loads((target / "documents.json").read_text(encoding="utf-8"))
        set_collection(model, target.name, collection)
        return False, len(metadata["documents"])

    stage = Path(tempfile.mkdtemp(prefix=".building-", dir=parent))
    try:
        splitter = RecursiveCharacterTextSplitter(chunk_size=CHUNK_SIZE, chunk_overlap=CHUNK_OVERLAP)
        vectorstore = None
        batch = []
        with pymupdf.open(stream=data, filetype="pdf") as pdf:
            page_count = len(pdf)
            for page_number, page in enumerate(pdf):
                text = page.get_text()
                if text.strip():
                    batch.extend(splitter.split_documents([Document(page_content=text, metadata={"source": source, "page": page_number})]))
                while len(batch) >= BATCH_SIZE:
                    current, batch = batch[:BATCH_SIZE], batch[BATCH_SIZE:]
                    if vectorstore is None:
                        vectorstore = FAISS.from_documents(current, embeddings)
                    else:
                        vectorstore.add_documents(current)
                if progress and (page_number + 1) % 10 == 0:
                    progress(page_number + 1, page_count)
            if batch:
                if vectorstore is None:
                    vectorstore = FAISS.from_documents(batch, embeddings)
                else:
                    vectorstore.add_documents(batch)
        if progress:
            progress(page_count, page_count)
        if vectorstore is None:
            raise ValueError("PDF'de seçilebilir metin bulunamadı; taranmış PDF için OCR gerekir.")
        count = vectorstore.index.ntotal
        _write_index(vectorstore, stage, model, source, page_count)
        if target.exists():
            shutil.rmtree(target)
        os.replace(stage, target)
        set_collection(model, target.name, collection)
        return True, count
    finally:
        if stage.exists():
            shutil.rmtree(stage)
