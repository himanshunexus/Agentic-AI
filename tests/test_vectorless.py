from tree_index import build_tree_from_markdown, compress, find_nodes, flatten, format_tree
from vectorless_rag import HERE, TreeSearchResult, vectorless_rag

MD = (HERE / "sample_docs" / "handbook.md").read_text()


def test_tree_structure():
    tree = build_tree_from_markdown(MD)
    assert [n.title for n in tree][0] == "Acme Employee Handbook"
    titles = [n.title for n in flatten(tree)]
    assert "2.2 Sick Leave" in titles and len(titles) == 14
    sick = next(n for n in flatten(tree) if n.title == "2.2 Sick Leave")
    assert "doctor's note" in sick.text and sick.level == 3
    assert "Sick Leave" in format_tree(tree)


def test_compress_has_no_full_text():
    tree = build_tree_from_markdown(MD)
    flat = compress(tree, summary_chars=20)
    assert "children" in flat[0] and len(flat[0]["children"][0]["preview"]) <= 20


def test_pipeline_with_fakes():
    tree = build_tree_from_markdown(MD)
    sick_id = next(n.node_id for n in flatten(tree) if n.title == "2.2 Sick Leave")
    seen = {}

    def fake_json(prompt, schema):
        return TreeSearchResult(thinking="sick leave section", node_ids=[sick_id])

    def fake_text(prompt):
        seen["prompt"] = prompt
        return "10 days."

    assert vectorless_rag("sick days?", tree, verbose=False, json_fn=fake_json, text_fn=fake_text) == "10 days."
    assert "doctor's note" in seen["prompt"] and "Annual Leave" not in seen["prompt"]
    assert [n.title for n in find_nodes(tree, [sick_id])] == ["2.2 Sick Leave"]
