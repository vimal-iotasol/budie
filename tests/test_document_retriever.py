from __future__ import annotations

import tempfile
import unittest
import json
from pathlib import Path

from src.config_loader import load_config
from src.document_retriever import DocumentRetriever, chunk_markdown, index_documents
from src.llm_engine import LLMWorker


class TestDocumentRetriever(unittest.TestCase):
    def test_context_is_attached_only_for_live_ollama(self) -> None:
        class FakeRetriever:
            calls = 0

            def retrieve(self, query: str) -> str:
                self.calls += 1
                return "[Source: incident.md]\nIncident API reference"

        retriever = FakeRetriever()
        local_worker = LLMWorker(
            provider="ollama",
            system_prompt="Base prompt",
            document_retriever=retriever,
        )
        local_worker.ask("How do incidents work?")
        local_worker._attach_document_context()
        self.assertIn("Incident API reference", local_worker.system_prompt)
        self.assertEqual(retriever.calls, 1)

        cloud_worker = LLMWorker(
            provider="openrouter",
            system_prompt="Base prompt",
            document_retriever=retriever,
        )
        cloud_worker.ask("How do incidents work?")
        cloud_worker._attach_document_context()
        self.assertEqual(cloud_worker.system_prompt, "Base prompt")
        self.assertEqual(retriever.calls, 1)

        local_worker._mock_mode = True
        local_worker.system_prompt = "Base prompt"
        local_worker._attach_document_context()
        self.assertEqual(local_worker.system_prompt, "Base prompt")
        self.assertEqual(retriever.calls, 1)

    def test_chunk_markdown_preserves_content_and_limits_size(self) -> None:
        text = "# API Reference\n\n" + ("incident update endpoint " * 300)
        chunks = chunk_markdown(text, max_chars=500, overlap=50)

        self.assertGreater(len(chunks), 1)
        self.assertTrue(all(len(chunk) <= 500 for chunk in chunks))
        self.assertIn("# API Reference", chunks[0])
        self.assertTrue(all("incident" in chunk for chunk in chunks[1:]))

    def test_index_retrieve_update_and_delete(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            docs = root / "docs"
            docs.mkdir()
            target = docs / "incident-api.md"
            unrelated = docs / "catalog.md"
            target.write_text(
                "# Incident API\n\nUse the incident REST API to update records and set assignment groups.",
                encoding="utf-8",
            )
            unrelated.write_text(
                "# Service Catalog\n\nCreate catalog items and request workflows.",
                encoding="utf-8",
            )
            index_path = root / "index.sqlite3"

            document_count, passage_count = index_documents(docs, index_path)
            self.assertEqual(document_count, 2)
            self.assertGreaterEqual(passage_count, 2)

            retriever = DocumentRetriever(index_path, top_k=2, max_context_chars=4000)
            result = retriever.retrieve("How do I update incident records with the REST API?")
            self.assertIn("incident-api.md", result)
            self.assertIn("incident REST API", result)
            self.assertIn("[Source:", result)

            target.write_text(
                "# Incident API\n\nUse the change request API to modify change records and approvals.",
                encoding="utf-8",
            )
            unrelated.unlink()
            document_count, _ = index_documents(docs, index_path)
            self.assertEqual(document_count, 1)

            updated_result = retriever.retrieve("change request approvals")
            self.assertIn("incident-api.md", updated_result)
            self.assertNotIn("catalog.md", updated_result)
            self.assertEqual(retriever.retrieve("catalog workflows"), "")

    def test_missing_index_returns_no_context(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            retriever = DocumentRetriever(Path(temp_dir) / "not-built.sqlite3")
            self.assertEqual(retriever.retrieve("incident API"), "")

    def test_knowledge_is_disabled_by_default_and_survives_settings_save(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            config_path = root / "config.json"
            config_path.write_text(json.dumps({"knowledge": {"enabled": True}}), encoding="utf-8")

            config = load_config(root)
            self.assertTrue(config.knowledge.enabled)
            self.assertEqual(config.knowledge.docs_dir, "ServiceNowDocs/markdown")

            config.update_window_settings(target_window="Browser", save_to_disk=True)
            saved = json.loads(config_path.read_text(encoding="utf-8"))
            self.assertTrue(saved["knowledge"]["enabled"])

            config_path.write_text("{}", encoding="utf-8")
            self.assertFalse(load_config(root).knowledge.enabled)


if __name__ == "__main__":
    unittest.main()