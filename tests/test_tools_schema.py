from hrc_slm.tools import schema as s


def test_ten_tools_partitioned():
    assert (
        len(s.TOOLS) == 10
    )  # what pipeline v2 sends; v3 adds sum_transactions (tests/test_sum_transactions.py)
    assert s.READ_TOOLS | s.WRITE_TOOLS == set(s.TOOLS_BY_NAME)
    assert not (s.READ_TOOLS & s.WRITE_TOOLS)
    assert len(s.READ_TOOLS) == 7 and len(s.WRITE_TOOLS) == 4
    assert s.READ_TOOLS - {t["name"] for t in s.TOOLS} == {"sum_transactions"}


def test_schemas_strict():
    for t in [*s.TOOLS, *s.V3_EXTRA_TOOLS]:
        sch = t["input_schema"]
        assert sch["additionalProperties"] is False
        assert set(sch["required"]) <= set(sch["properties"])
        assert len(t["description"]) > 40


def test_exporters():
    a = s.to_anthropic_tools()
    o = s.to_openai_tools()
    assert [x["name"] for x in a] == [x["function"]["name"] for x in o]
    assert all(x["type"] == "function" and x["function"]["parameters"]["type"] == "object" for x in o)
    assert all("route" not in x and "write" not in x for x in a)
    a[0]["input_schema"]["properties"]["zzz"] = 1
    assert "zzz" not in s.TOOLS[0]["input_schema"]["properties"]


def test_write_tools_name_confirmation():
    for n in s.WRITE_TOOLS:
        assert "confirm" in s.TOOLS_BY_NAME[n]["description"].lower()
