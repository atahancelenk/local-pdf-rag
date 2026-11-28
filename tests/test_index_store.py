import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import pymupdf
from langchain_core.embeddings import Embeddings

import index_store


class FakeEmbeddings(Embeddings):
    def embed_documents(self, texts):
        return [self.embed_query(text) for text in texts]

    def embed_query(self, text):
        lowered = text.lower()
        return [float(lowered.count("ankara")), float(lowered.count("izmir")), 1.0]


def make_pdf(text, pages=1):
    pdf = pymupdf.open()
    for _ in range(pages):
        page = pdf.new_page()
        if text:
            page.insert_text((72, 72), text)
    data = pdf.tobytes()
    pdf.close()
    return data


class IndexStoreTests(unittest.TestCase):
    def test_completed_pdf_survives_reload_and_is_not_reindexed(self):
        with tempfile.TemporaryDirectory() as temporary:
            with patch.object(index_store, "INDEX_ROOT", Path(temporary)):
                embeddings = FakeEmbeddings()
                data = make_pdf("Ankara baskenttir. Izmir bir sehirdir.")
                self.assertEqual(index_store.index_pdf(data, "ornek.pdf", "test-model", embeddings), (True, 1))
                self.assertEqual(index_store.index_pdf(data, "ornek.pdf", "test-model", embeddings), (False, 1))
                second = make_pdf("Izmir Ege bolgesindedir.")
                self.assertEqual(index_store.index_pdf(second, "ikinci.pdf", "test-model", embeddings), (True, 1))
                restored, files = index_store.load_all_indexes("test-model", embeddings)
                self.assertEqual(len(files), 2)
                self.assertEqual({item["source"] for item in files}, {"ornek.pdf", "ikinci.pdf"})
                self.assertEqual(restored.similarity_search("Ankara", k=1)[0].metadata["page"], 0)

    def test_empty_pdf_is_not_saved(self):
        with tempfile.TemporaryDirectory() as temporary:
            with patch.object(index_store, "INDEX_ROOT", Path(temporary)):
                with self.assertRaisesRegex(ValueError, "seçilebilir metin"):
                    index_store.index_pdf(make_pdf(""), "bos.pdf", "test-model", FakeEmbeddings())
                self.assertEqual(index_store.list_indexes("test-model"), [])

    def test_multiple_embedding_batches_are_saved(self):
        with tempfile.TemporaryDirectory() as temporary:
            with patch.object(index_store, "INDEX_ROOT", Path(temporary)):
                embeddings = FakeEmbeddings()
                created, chunks = index_store.index_pdf(make_pdf("Ankara", pages=20), "uzun.pdf", "test-model", embeddings)
                restored, _ = index_store.load_all_indexes("test-model", embeddings)
                self.assertTrue(created)
                self.assertEqual(chunks, 20)
                self.assertEqual(restored.index.ntotal, 20)

    def test_collections_filter_search_without_reindexing(self):
        with tempfile.TemporaryDirectory() as temporary:
            with patch.object(index_store, "INDEX_ROOT", Path(temporary)):
                embeddings = FakeEmbeddings()
                first_pdf = make_pdf("Ankara baskenttir.")
                index_store.index_pdf(first_pdf, "a.pdf", "test-model", embeddings)
                index_store.index_pdf(make_pdf("Izmir Ege bolgesindedir."), "b.pdf", "test-model", embeddings)
                before = index_store.list_indexes("test-model")
                self.assertEqual({item["collection"] for item in before}, {index_store.DEFAULT_COLLECTION})
                ids = {item["source"]: item["id"] for item in before}
                index_store.create_collection("test-model", "A")
                index_store.create_collection("test-model", "B")
                index_store.set_collection("test-model", ids["a.pdf"], "A")
                index_store.set_collection("test-model", ids["b.pdf"], "B")
                stores, entries = index_store.load_indexes("test-model", embeddings)
                self.assertEqual(index_store.search_indexes(stores, entries, embeddings, "A", "Izmir", 1)[0].metadata["source"], "a.pdf")
                self.assertEqual(index_store.search_indexes(stores, entries, embeddings, "B", "Izmir", 1)[0].metadata["source"], "b.pdf")
                self.assertEqual(index_store.search_indexes(stores, entries, embeddings, index_store.ALL_COLLECTIONS, "Izmir", 1)[0].metadata["source"], "b.pdf")
                self.assertEqual(index_store.index_pdf(first_pdf, "a.pdf", "test-model", embeddings, collection="A"), (False, 1))

    def test_old_index_without_collection_file_defaults_to_general(self):
        with tempfile.TemporaryDirectory() as temporary:
            with patch.object(index_store, "INDEX_ROOT", Path(temporary)):
                index_store.index_pdf(make_pdf("Ankara"), "eski.pdf", "test-model", FakeEmbeddings())
                (index_store.model_directory("test-model") / "collections.json").unlink()
                self.assertEqual(index_store.list_indexes("test-model")[0]["collection"], index_store.DEFAULT_COLLECTION)

    def test_collection_create_rename_delete_keeps_pdf_index(self):
        with tempfile.TemporaryDirectory() as temporary:
            with patch.object(index_store, "INDEX_ROOT", Path(temporary)):
                embeddings = FakeEmbeddings()
                index_store.create_collection("test-model", "A Konusu")
                self.assertEqual(index_store.list_collections("test-model"), ["Genel", "A Konusu"])
                index_store.index_pdf(make_pdf("Ankara"), "a.pdf", "test-model", embeddings, collection="A Konusu")
                index_store.rename_collection("test-model", "A Konusu", "Yeni A")
                self.assertEqual(index_store.list_indexes("test-model")[0]["collection"], "Yeni A")
                self.assertEqual(index_store.delete_collection("test-model", "Yeni A"), 1)
                self.assertEqual(index_store.list_collections("test-model"), ["Genel"])
                stores, entries = index_store.load_indexes("test-model", embeddings)
                self.assertEqual(entries[0]["collection"], "Genel")
                self.assertEqual(len(stores), 1)

    def test_previous_flat_collection_map_is_migrated(self):
        with tempfile.TemporaryDirectory() as temporary:
            with patch.object(index_store, "INDEX_ROOT", Path(temporary)):
                index_store.index_pdf(make_pdf("Ankara"), "a.pdf", "test-model", FakeEmbeddings())
                index_id = index_store.list_indexes("test-model")[0]["id"]
                path = index_store.model_directory("test-model") / "collections.json"
                path.write_text('{"' + index_id + '": "A"}', encoding="utf-8")
                self.assertEqual(index_store.list_collections("test-model"), ["Genel", "A"])
                self.assertEqual(index_store.list_indexes("test-model")[0]["collection"], "A")
                index_store.rename_collection("test-model", "A", "B")
                self.assertEqual(index_store.list_indexes("test-model")[0]["collection"], "B")


if __name__ == "__main__":
    unittest.main()
