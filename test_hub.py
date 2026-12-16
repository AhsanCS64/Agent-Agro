import unittest
from unittest.mock import patch

from hub_source import parse_location, download_checkpoint, EntryNotFoundError, HFValidationError


class HubTest(unittest.TestCase):
    def test_repo(self):
        for value in ["owner/model", " owner/model/ ", "https://huggingface.co/owner/model/",
                      "hf.co/owner/model.git", '"owner/model"', "owner/model/agent-agro.pth"]:
            self.assertEqual(parse_location(value), ("owner/model", "agent-agro.pth", None))

    def test_links(self):
        for action in ("resolve", "blob"):
            link = f"https://huggingface.co/owner/model/{action}/main/sub/test.pth?download=true"
            self.assertEqual(parse_location(link), ("owner/model", "sub/test.pth", "main"))
        self.assertEqual(parse_location("owner/model/tree/main"), ("owner/model", "agent-agro.pth", "main"))

    def test_invalid(self):
        for value in ["https://example.com/user/model", "a b/model", "owner/model/../test.pth"]:
            with self.assertRaises(HFValidationError):
                parse_location(value)

    @patch("hub_source.list_repo_files", return_value=["model.keras", "sub/weights.pth"])
    @patch("hub_source.hf_hub_download", side_effect=[EntryNotFoundError("missing"), "local"])
    def test_fallback(self, download, listing):
        self.assertEqual(download_checkpoint("owner/model"), "local")
        download.assert_called_with("owner/model", "sub/weights.pth", revision=None)

    @patch("hub_source.hf_hub_download", return_value="local")
    def test_public(self, download):
        download_checkpoint("https://huggingface.co/Archmage64/AgentAgro")
        download.assert_called_once_with("Archmage64/AgentAgro",
            "ai-capstone-pytorch-best-model-20250713.pth", revision=None, token=False)
