"""One line per study in STUDIES.md: id, status, and its next steps' waits. Printed at session start and after a
compaction, so the main session resumes from the files instead of from a summary."""
import re, sys

def index(text):
    out = []
    for sec in re.split(r"\n(?=## )", text)[1:]:
        head = sec.splitlines()[0][3:].split(":")[0]
        st = re.search(r"^- status: (.*)$", sec, re.M)
        waits = re.findall(r"(ready|waits on [^\n;)]*)", sec.split("- next", 1)[1] if "- next" in sec else "")
        out.append(f"{head}: {st.group(1) if st else '?'}" + (f" | {'; '.join(dict.fromkeys(waits))}" if waits else ""))
    return out

if __name__ == "__main__":
    lines = index(open(sys.argv[1] if len(sys.argv) > 1 else "STUDIES.md").read())
    assert lines, "no sections found"
    print("STUDIES.md (resume from these sections; read a section whole before acting on it):")
    print("\n".join("  " + l[:300] for l in lines))  # full detail is in the section
