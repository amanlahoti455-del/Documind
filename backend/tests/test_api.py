import os
import sys
import unittest
from unittest.mock import patch

from fastapi.testclient import TestClient
from langchain_community.chat_models.fake import FakeListChatModel

# Ensure backend directory is in sys.path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from main import app


class TestDocuMindAPI(unittest.TestCase):

    @classmethod
    def setUpClass(cls):
        cls.client = TestClient(app)

    @patch("rag_pipeline.get_llm")
    def test_health_endpoint(self, mock_get_llm):
        response = self.client.get("/health")
        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json(), {"message": "DocuMind API is running!", "status": "ok"})

    @patch("rag_pipeline.get_llm")
    def test_list_documents_initially(self, mock_get_llm):
        response = self.client.get("/documents")
        self.assertEqual(response.status_code, 200)
        self.assertIn("documents", response.json())

    @patch("rag_pipeline.get_llm")
    def test_upload_pdf_document(self, mock_get_llm):
        fixture_path = os.path.join(
            os.path.dirname(os.path.abspath(__file__)), "fixtures", "sample_doc.pdf"
        )
        if not os.path.exists(fixture_path):
            self.skipTest("sample_doc.pdf fixture not found")

        with open(fixture_path, "rb") as f:
            response = self.client.post(
                "/upload",
                files={"file": ("sample_doc.pdf", f, "application/pdf")},
            )
        self.assertEqual(response.status_code, 200)
        data = response.json()
        self.assertTrue(data["success"])
        self.assertEqual(data["filename"], "sample_doc.pdf")

    @patch("rag_pipeline.get_llm")
    def test_chat_json_endpoint(self, mock_get_llm):
        fake_llm = FakeListChatModel(responses=["Retention policy requires 30 days storage."])
        mock_get_llm.return_value = fake_llm

        response = self.client.post(
            "/chat",
            json={"question": "What is the retention policy?"},
            headers={"X-Session-ID": "10000000-1000-4000-8000-100000000000"},
        )
        self.assertEqual(response.status_code, 200)
        data = response.json()
        self.assertIn("answer", data)
        self.assertIn("sources", data)

    @patch("rag_pipeline.get_llm")
    def test_delete_single_document(self, mock_get_llm):
        response = self.client.delete("/documents/sample_doc.pdf")
        self.assertEqual(response.status_code, 200)
        self.assertTrue(response.json()["success"])

        docs_resp = self.client.get("/documents")
        self.assertNotIn("sample_doc.pdf", docs_resp.json()["documents"])

    @patch("rag_pipeline.get_llm")
    def test_reset_all_endpoint(self, mock_get_llm):
        response = self.client.delete("/reset")
        self.assertEqual(response.status_code, 200)
        self.assertTrue(response.json()["success"])


if __name__ == "__main__":
    unittest.main()
