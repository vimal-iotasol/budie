from __future__ import annotations

import tempfile
import unittest
import json
from pathlib import Path

from src.config_loader import load_config
from src.document_retriever import DocumentRetriever, chunk_markdown, index_documents
from src.llm_engine import LLMWorker


class TestDocumentRetriever(unittest.TestCase):
    def test_context_is_attached_first_for_all_providers(self) -> None:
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
        docs_signals: list[str] = []
        local_worker.doc_context_found.connect(docs_signals.append)
        local_worker.ask("How do incidents work?")
        local_worker._attach_document_context()
        self.assertIn("Incident API reference", local_worker.system_prompt)
        self.assertTrue(local_worker.system_prompt.startswith("### Retrieved ServiceNow Documentation"))
        self.assertEqual(retriever.calls, 1)
        self.assertEqual(len(docs_signals), 1)

        # Also verify idempotency (second call doesn't re-query)
        local_worker._attach_document_context()
        self.assertEqual(retriever.calls, 1)

        # Cloud providers (e.g. openrouter, nvidia) ALSO search ServiceNowDocs first!
        cloud_worker = LLMWorker(
            provider="openrouter",
            api_key="sk-test",
            system_prompt="Base prompt",
            document_retriever=retriever,
        )
        cloud_worker.ask("How do incidents work?")
        cloud_worker._attach_document_context()
        self.assertIn("Incident API reference", cloud_worker.system_prompt)
        self.assertEqual(retriever.calls, 2)

        # Offline / mock mode ALSO prioritizes ServiceNowDocs grounded answers!
        mock_worker = LLMWorker(
            provider="mock",
            system_prompt="Base prompt",
            document_retriever=retriever,
        )
        mock_worker.ask("How do incidents work?")
        mock_worker._attach_document_context()
        self.assertEqual(retriever.calls, 3)
        ans = mock_worker._generate_grounded_answer("How do incidents work?")
        self.assertIn("Incident API reference", ans)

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
            retriever.close()

    def test_yaml_frontmatter_ranking_and_disk_fallback(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            docs = root / "ServiceNowDocs" / "markdown"
            docs.mkdir(parents=True)
            (docs / "business-rules.md").write_text(
                "---\n"
                "title: Business Rules\n"
                "description: Server-side JavaScript configured to run when a record is displayed, inserted, updated, or deleted.\n"
                "keywords: [business rule, before, after, async, display]\n"
                "---\n\n"
                "# Business Rules\n\n"
                "A business rule runs on the server before or after database operations.\n",
                encoding="utf-8",
            )
            # Even BEFORE building the SQLite index, disk fallback finds matching files cleanly
            retriever_fallback = DocumentRetriever(root / "missing.sqlite3", top_k=2, docs_dir=docs)
            fallback_hits = retriever_fallback.retrieve_hits("How does a business rule work?")
            self.assertGreaterEqual(len(fallback_hits), 1)
            self.assertEqual(fallback_hits[0].title, "Business Rules")
            self.assertIn("server", fallback_hits[0].summary.lower())

            # Pure behavioral question (no technical terms matching docs) returns no false hit
            self.assertEqual(retriever_fallback.retrieve_hits("Tell me about yourself"), [])

    def test_knowledge_auto_enables_when_servicenowdocs_present(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            config_path = root / "config.json"
            config_path.write_text("{}", encoding="utf-8")

            # Disabled when neither ServiceNowDocs nor explicit knowledge flag exists
            self.assertFalse(load_config(root).knowledge.enabled)

            # Auto-enabled the moment ServiceNowDocs/markdown is placed in the root directory
            (root / "ServiceNowDocs" / "markdown").mkdir(parents=True)
            self.assertTrue(load_config(root).knowledge.enabled)

            # Respects explicit disable
            config_path.write_text(json.dumps({"knowledge": {"enabled": False}}), encoding="utf-8")
            self.assertFalse(load_config(root).knowledge.enabled)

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

    def test_stream_directory_indexing_filtering_and_deletion(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            backend_dir = root / "backend_docs"
            cloud_dir = root / "cloud_docs"
            backend_dir.mkdir()
            cloud_dir.mkdir()

            (backend_dir / "caching.md").write_text(
                "# Distributed Caching\n\nUse Redis singleflight coalescing and jittered TTL to prevent cache stampedes at scale.\n",
                encoding="utf-8",
            )
            (cloud_dir / "k8s_scaling.md").write_text(
                "# Kubernetes Pod Scaling\n\nConfigure Horizontal Pod Autoscaler for Kubernetes deployments to prevent stampedes at scale.\n",
                encoding="utf-8",
            )

            index_path = root / "kb.sqlite3"
            retriever = DocumentRetriever(index_path, top_k=2, max_context_chars=4000)
            docs_b, pass_b = retriever.index_directory_into_stream(backend_dir, stream="Backend & System Design")
            docs_c, pass_c = retriever.index_directory_into_stream(cloud_dir, stream="Cloud, DevOps & Kubernetes")
            self.assertEqual(docs_b, 1)
            self.assertGreaterEqual(pass_b, 1)
            self.assertEqual(docs_c, 1)
            self.assertGreaterEqual(pass_c, 1)

            streams = retriever.list_streams()
            names = {s["stream"] for s in streams}
            self.assertIn("Backend & System Design", names)
            self.assertIn("Cloud, DevOps & Kubernetes", names)

            # Active stream prioritizes matching stream documents
            retriever.set_active_stream("Backend & System Design")
            hits_b = retriever.retrieve_hits("How do I prevent stampedes at scale?")
            self.assertEqual(len(hits_b), 1)
            self.assertEqual(hits_b[0].stream, "Backend & System Design")
            self.assertIn("Redis singleflight", hits_b[0].content)

            retriever.set_active_stream("Cloud, DevOps & Kubernetes")
            hits_c = retriever.retrieve_hits("How does k8s pod deployment handle stampedes at scale?")
            self.assertGreaterEqual(len(hits_c), 1)
            self.assertEqual(hits_c[0].stream, "Cloud, DevOps & Kubernetes")

            removed = retriever.delete_stream("Cloud, DevOps & Kubernetes")
            self.assertEqual(removed, 1)
            remaining = {s["stream"] for s in retriever.list_streams()}
            self.assertEqual(remaining, {"Backend & System Design"})
            retriever.close()

    def test_settings_ui_kb_tab_indexes_and_activates_stream(self) -> None:
        from PyQt6.QtWidgets import QApplication
        from src.ui_overlay import CareerContextDialog

        app = QApplication.instance() or QApplication([])
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            (root / "config.json").write_text("{}", encoding="utf-8")
            stack_dir = root / "python_ml_docs"
            stack_dir.mkdir()
            (stack_dir / "rag_pipeline.md").write_text(
                "# RAG Optimization\n\nCombine BM25 lexical search with cross-encoder reranking for Python LLM APIs.\n",
                encoding="utf-8",
            )

            cfg = load_config(root)
            cfg.update_knowledge_settings(enabled=False, active_stream="", save_to_disk=True)
            retriever = DocumentRetriever(root / "kb_ui.sqlite3")
            dlg = CareerContextDialog(cfg, parent=None, theme="light", retriever=retriever)
            dlg.show()

            indexed_events: list[tuple[str, int, int]] = []
            saved_events: list[tuple[bool, str]] = []
            dlg.kb_indexed.connect(lambda s, d, p: indexed_events.append((s, d, p)))
            dlg.kb_settings_saved.connect(lambda en, st: saved_events.append((en, st)))

            dlg.combo_kb_stream.setEditText("Python, Data & AI/ML")
            dlg._start_kb_indexing(stream_name="Python, Data & AI/ML", folder_path=str(stack_dir))

            # Wait up to 3s for background KBIndexWorker completion
            import time
            deadline = time.time() + 3.0
            while time.time() < deadline and not indexed_events:
                app.processEvents()
                time.sleep(0.02)

            self.assertEqual(indexed_events, [("Python, Data & AI/ML", 1, 1)])
            self.assertTrue(dlg.chk_kb_enabled.isChecked())
            self.assertIn(("True", "Python, Data & AI/ML"), [(str(e), s) for e, s in saved_events])
            self.assertIn("BM25 lexical search", retriever.retrieve("How to optimize Python RAG APIs?"))

            # Persist settings via config.update_knowledge_settings
            cfg.update_knowledge_settings(enabled=True, active_stream="Python, Data & AI/ML")
            reloaded = load_config(root)
            self.assertTrue(reloaded.knowledge.enabled)
            self.assertEqual(reloaded.knowledge.active_stream, "Python, Data & AI/ML")

            dlg.close()
            retriever.close()


if __name__ == "__main__":
    unittest.main()