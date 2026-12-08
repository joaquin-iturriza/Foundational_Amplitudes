import os, sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".claude", "hooks"))
import send_check  # noqa: E402

TABLE = ("uuddg ddg curve: median error against D_train.\n\n| D_train | median error |\n|---|---|\n"
         "| 1e4 | 0.31 |\n| 1e5 | 0.12 |\n| 1e6 | 0.05 |\n")


def test_table_caption_gets_note():
    assert send_check.table_note({"files": ["a.png"], "caption": TABLE})


def test_escaped_newlines_table_gets_note():
    assert send_check.table_note({"caption": TABLE.replace("\n", "\\n")})


def test_plain_caption_no_note():
    assert not send_check.table_note({"caption": "x axis: D_train; y axis: median error. It falls from 0.31 to 0.05."})
