import json, subprocess, sys


def test_keep_label_merge_style(tmp_path):
    a = {"kind": "metric", "xlabel": "x", "arms": {"a0": {"label": "A"}, "a1": {"label": "B"}},
         "records": [{"arm": "a0", "x": 1, "y": 1}, {"arm": "a1", "x": 1, "y": 2}], "legend_cell": True}
    b = {"kind": "metric", "xlabel": "x", "arms": {"a6": {"label": "M"}}, "records": [{"arm": "a6", "x": 1, "y": 3}]}
    pa, pb, out = tmp_path / "a.json", tmp_path / "b.json", tmp_path / "o.json"
    pa.write_text(json.dumps(a)); pb.write_text(json.dumps(b))
    subprocess.run([sys.executable, "tools/spec_override.py", str(pa), str(out), "--keep", "a0", "--label", "a0=Z",
                    "--merge", "%s:a6:m" % pb, "--style", "m=grey/v", "--drop", "legend_cell"], check=True)
    o = json.loads(out.read_text())
    assert list(o["arms"]) == ["a0", "m"] and o["arms"]["a0"]["label"] == "Z"
    assert o["arms"]["m"]["color"] == "grey" and "legend_cell" not in o
    assert sorted(r["arm"] for r in o["records"]) == ["a0", "m"]
