"""Gemini provider: no network. Run:  python -m unittest tests.test_gemini -v"""
import json
import unittest

from app import complaints, llm_gemini
from app.prompts import COUNTS_ONLY
from app.tools import TOOL_DEFS


class GeminiProvider(unittest.TestCase):
    def test_all_tools_are_declared_without_claude_only_keys(self):
        decls = llm_gemini._tools()[0].function_declarations
        self.assertEqual([d.name for d in decls], [t["name"] for t in TOOL_DEFS])
        text = json.dumps([d.parameters_json_schema for d in decls])
        self.assertNotIn('"additionalProperties"', text)
        self.assertNotIn('"strict"', text)
        self.assertIn('"required"', text)

    def test_counts_only_rule_follows_the_role(self):
        token = complaints.FULL_TEXT.set(False)
        try:
            self.assertEqual(COUNTS_ONLY in llm_gemini._system(), complaints.available())
            complaints.FULL_TEXT.set(True)
            self.assertNotIn(COUNTS_ONLY, llm_gemini._system())
        finally:
            complaints.FULL_TEXT.reset(token)


if __name__ == "__main__":
    unittest.main()
