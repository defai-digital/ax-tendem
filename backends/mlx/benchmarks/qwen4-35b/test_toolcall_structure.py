import unittest
from typing import ClassVar

from native_tool_panel import normalize_schema
from toolcall_structure import call_blocks, native_value, status


class ToolStructureTest(unittest.TestCase):
    schemas: ClassVar = {
        "Get Info": {
            "type": "object",
            "required": ["s"],
            "properties": {
                "s": {"type": "string"},
                "n": {"type": "integer"},
                "items": {"type": "array", "items": {"type": "boolean"}},
            },
        },
        "extra.call": {"type": "object", "properties": {}},
    }
    gold = '[Get Info(s="01",n=2)]'
    xml = """<tool_call>
<function=Get Info>
<parameter=n>
2
</parameter>
<parameter=s>
01
</parameter>
</function>
</tool_call>"""

    def test_equivalent_formats(self):
        self.assertEqual(status(self.gold, self.xml, self.schemas, "native"), "match")
        self.assertEqual(
            status(self.gold, " [ Get Info(n=2, s='01') ] ", self.schemas, "bracket"),
            "match",
        )

    def test_complete_response(self):
        for text in (
            self.xml[:-1],
            self.xml + " text",
            "text " + self.xml,
            self.xml.replace("<tool_call>", ""),
            self.xml.replace("Get Info", "unknown"),
            self.xml.replace("</function>", "<parameter=n>2</parameter></function>"),
            self.xml.replace("01", "<tool_call></tool_call>"),
        ):
            with self.subTest(text=text):
                self.assertEqual(
                    status(self.gold, text, self.schemas, "native"), "invalid_response"
                )
        self.assertEqual(
            status(self.gold, self.xml * 2, self.schemas, "native"), "different_calls"
        )
        self.assertEqual(
            status(
                '[Get Info(s="a"),extra.call()]',
                '[extra.call(),Get Info(s="a")]',
                self.schemas,
                "bracket",
            ),
            "different_calls",
        )

    def test_preamble_metric_preserves_extra_and_damaged_calls(self):
        for before, after, match in [
            ("Here are the calls.", "", True),
            ("<function=bad>", "", False),
            ("", self.xml, False),
            ("", " extra text", False),
        ]:
            payload = call_blocks(before + self.xml + after)
            self.assertEqual(
                status(self.gold, payload, self.schemas, "native") == "match", match
            )

    def test_declared_slash_name(self):
        schema = {"venues/get-stats": {"type": "object", "properties": {}}}
        gold = "[venues/get-stats()]"
        self.assertEqual(status(gold, gold, schema, "bracket"), "match")
        self.assertEqual(
            status(gold, "[get-stats()]", schema, "bracket"), "invalid_response"
        )
        self.assertEqual(
            status(gold, "[venues/get-stats(), Hidden()]", schema, "bracket"),
            "invalid_response",
        )

    def test_types_and_schema(self):
        for text in (
            '[Get Info(s="01",s="01")]',
            '[Get Info(s="01",n=true)]',
            "[Get Info()]",
            '[Get Info(s="01",unknown=1)]',
            '[Get Info(s="01",items=[1])]',
            '[Get Info(s="01",n=NaN)]',
        ):
            self.assertEqual(
                status(self.gold, text, self.schemas, "bracket"), "invalid_response"
            )
            self.assertEqual(
                status(text, text, self.schemas, "bracket"), "unsupported_reference"
            )
        self.assertEqual(
            status(self.gold, self.xml.replace("01", "1"), self.schemas, "native"),
            "different_calls",
        )

    def test_union_tool_parameter_has_typed_or_ambiguous_result(self):
        spec = {"type": ["string", "integer"], "enum": ["40s", 40]}
        schema = {"f": {"type": "object", "properties": {"age": spec}}}

        def grade(gold, wire):
            xml = f"<tool_call><function=f><parameter=age>{wire}</parameter></function></tool_call>"
            return status(f"[f(age={gold})]", xml, schema, "native")

        self.assertEqual(grade('"40s"', "40s"), "match")
        self.assertEqual(grade("40", "40"), "match")
        self.assertEqual(grade("40", "false"), "invalid_response")
        self.assertEqual(grade("true", "true"), "unsupported_reference")
        del spec["enum"]
        self.assertEqual(grade("40", "40"), "ambiguous_response")

    def test_nested_duplicates(self):
        schemas = {
            "f": {
                "type": "object",
                "properties": {
                    "o": {"type": "object", "properties": {"x": {"type": "integer"}}}
                },
            }
        }
        self.assertEqual(
            status('[f(o={"x":1})]', '[f(o={"x":1,"x":1})]', schemas, "bracket"),
            "invalid_response",
        )

    def test_qwen_framing_preserves_string_content(self):
        self.assertEqual(
            status(self.gold, self.xml.replace("01", " 01"), self.schemas, "native"),
            "different_calls",
        )
        self.assertEqual(
            status(self.gold, self.xml.replace("01", "\n01\n"), self.schemas, "native"),
            "different_calls",
        )

    def test_single_line_feed_is_not_a_pair_of_delimiters(self):
        spec = {"type": "string"}
        for raw, expected in [
            ("\n", "\n"),
            ("\n\n", ""),
            ("\nA", "\nA"),
            ("A\n", "A\n"),
            ("\n\nA\n\n", "\nA\n"),
        ]:
            self.assertEqual(native_value(raw, spec), expected)

    def test_type_aliases_leave_source_intact(self):
        old = {
            "type": "dict",
            "properties": {"q": {"type": "list", "items": {"type": "int"}}},
        }
        new = normalize_schema(old)
        self.assertEqual(new["properties"]["q"]["items"]["type"], "integer")
        self.assertEqual(old["properties"]["q"]["items"]["type"], "int")
