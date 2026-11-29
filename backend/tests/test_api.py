import json
import os
import shutil
import sys
import tempfile
import unittest
from unittest.mock import patch

from fastapi.testclient import TestClient
from langchain_community.chat_models.fake import FakeListChatModel

# Ensure backend directory is in sys.path
BACKEND_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, BACKEND_DIR)

import rag_pipeline
import vector_store
from main import app

SAMPLE_PDF = os.path.join(os.path.dirname(os.path.abspath(__file__)), "fixtures", "sample_doc.pdf")


class TestDocuMindAPI(unittest.TestCase):

    @classmethod
    def setUpClass(cls):
        cls.tmp_dir = tempfile.mkdtemp(prefix="documind_test_db_")
        cls._orig_db_path = vector_store.CHROMA_DB_PATH
        vector_store.CHROMA_DB_PATH = cls.tmp_dir

        cls._client_cm = TestClient(app)
        cls.client = cls._client_cm.__enter__()

    @classmethod
    def tearDownClass(cls):
        cls._client_cm.__exit__(None, None, None)
        vector_store.CHROMA_DB_PATH = cls._orig_db_path
        shutil.rmtree(cls.tmp_dir, ignore_errors=True)

    def setUp(self):
        vector_store.reset_vector_store()
        rag_pipeline.reset_chain(None)

    def _upload_sample_pdf(self):
        if not os.path.exists(SAMPLE_PDF):
            self.skipTest("sample_doc.pdf fixture not found")
        with open(SAMPLE_PDF, "rb") as f:
            return self.client.post(
                "/upload",
                files={"file": ("sample_doc.pdf", f, "application/pdf")},
            )

    def test_health_endpoint(self):
        response = self.client.get("/health")
        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json(), {"message": "DocuMind API is running!", "status": "ok"})

    def test_list_documents_empty(self):
        response = self.client.get("/documents")
        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json(), {"documents": [], "count": 0})

    def test_upload_rejects_non_pdf(self):
        response = self.client.post(
            "/upload",
            files={"file": ("notes.txt", b"hello world", "text/plain")},
        )
        self.assertEqual(response.status_code, 400)

    def test_chat_requires_uploaded_documents(self):
        resp = self.client.post("/chat", json={"question": "What is this about?"})
        self.assertEqual(resp.status_code, 200)
        self.assertEqual(resp.json()["sources"], [])
        self.assertIn("upload", resp.json()["answer"].lower())

        stream_resp = self.client.post("/chat/stream", json={"question": "What is this about?"})
        self.assertEqual(stream_resp.status_code, 400)

    def test_delete_nonexistent_document_returns_404(self):
        response = self.client.delete("/documents/does_not_exist.pdf")
        self.assertEqual(response.status_code, 404)

    @patch("rag_pipeline.get_llm")
    def test_upload_chat_stream_and_delete_lifecycle(self, mock_get_llm):
        upload_resp = self._upload_sample_pdf()
        self.assertEqual(upload_resp.status_code, 200)
        upload_data = upload_resp.json()
        self.assertTrue(upload_data["success"])
        self.assertEqual(upload_data["filename"], "sample_doc.pdf")
        self.assertGreater(upload_data["chunks"], 0)

        docs_resp = self.client.get("/documents")
        self.assertEqual(docs_resp.status_code, 200)
        self.assertEqual(docs_resp.json()["documents"], ["sample_doc.pdf"])

        # JSON chat should invoke the mocked LLM and return grounded citations
        mock_get_llm.return_value = FakeListChatModel(
            responses=["Retention policy requires 30 days storage."]
        )
        chat_resp = self.client.post(
            "/chat",
            json={"question": "What is the retention policy?"},
            headers={"X-Session-ID": "10000000-1000-4000-8000-100000000000"},
        )
        self.assertEqual(chat_resp.status_code, 200)
        self.assertTrue(mock_get_llm.called)
        chat_data = chat_resp.json()
        self.assertEqual(chat_data["answer"], "Retention policy requires 30 days storage.")
        self.assertGreater(len(chat_data["sources"]), 0)
        self.assertEqual(chat_data["sources"][0]["file"], "sample_doc.pdf")

        # Streaming endpoint should emit sources, token(s), and done SSE events
        mock_get_llm.return_value = FakeListChatModel(
            responses=["Streamed grounded response."]
        )
        stream_resp = self.client.post(
            "/chat/stream",
            json={"question": "Summarize the scope."},
            headers={"X-Session-ID": "stream-session-1"},
        )
        self.assertEqual(stream_resp.status_code, 200)
        events = []
        for block in stream_resp.text.strip().split("\n\n"):
            if block.startswith("data: "):
                events.append(json.loads(block[len("data: "):]))
        event_types = [e["type"] for e in events]
        self.assertIn("sources", event_types)
        self.assertIn("token", event_types)
        self.assertEqual(event_types[-1], "done")

        # Clear just chat history; document must remain indexed
        clear_chat_resp = self.client.delete(
            "/chat",
            headers={"X-Session-ID": "stream-session-1"},
        )
        self.assertEqual(clear_chat_resp.status_code, 200)
        self.assertEqual(self.client.get("/documents").json()["documents"], ["sample_doc.pdf"])

        # Delete document once -> 200; delete again -> 404
        del_resp = self.client.delete("/documents/sample_doc.pdf")
        self.assertEqual(del_resp.status_code, 200)
        self.assertTrue(del_resp.json()["success"])

        del_again = self.client.delete("/documents/sample_doc.pdf")
        self.assertEqual(del_again.status_code, 404)

    def test_reset_all_endpoint(self):
        self._upload_sample_pdf()
        self.assertEqual(self.client.get("/documents").json()["count"], 1)

        response = self.client.delete("/reset")
        self.assertEqual(response.status_code, 200)
        self.assertTrue(response.json()["success"])
        self.assertEqual(self.client.get("/documents").json()["count"], 0)

    @patch("rag_pipeline.get_llm")
    def test_unanswerable_abstention_contract(self, mock_get_llm):
        self._upload_sample_pdf()
        mock_get_llm.return_value = FakeListChatModel(
            responses=["I couldn't find that information in your uploaded documents."]
        )
        response = self.client.post(
            "/chat",
            json={"question": "What is the Kubernetes autoscaling threshold?"},
        )
        self.assertEqual(response.status_code, 200)
        self.assertIn("couldn't find", response.json()["answer"].lower())
        self.assertIn("I couldn't find that information in your uploaded documents.", rag_pipeline.SYSTEM_PROMPT)


if __name__ == "__main__":
    unittest.main()
