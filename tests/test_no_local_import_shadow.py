"""A function-local `import X` of a module the file already imports at top level makes X local to the whole function,
so any use of X above that line raises UnboundLocalError (probes FA-ccin2p3-ac989bce and FA-ccin2p3-ac264120 failed
on `import json` this way). A re-import in a branch not taken fails the same way at a later use, so the one-loop generation path re-imports
none at all."""
import ast, os

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
FILES = ["datagen.py", "tools/nlo_virtual_pipeline.py", "mg5_pipeline_final.py"]


def shadowing_imports(path):
    tree = ast.parse(open(path).read())
    top = {(a.asname or a.name).split(".")[0] for n in tree.body if isinstance(n, ast.Import) for a in n.names}
    bad = []
    for f in ast.walk(tree):
        if isinstance(f, (ast.FunctionDef, ast.AsyncFunctionDef)):
            for n in ast.walk(f):
                if isinstance(n, ast.Import):
                    bad += [f"{path}:{n.lineno} {f.name}: import {a.name}" for a in n.names
                            if (a.asname or a.name).split(".")[0] in top]
    return bad


def test_no_local_import_shadow():
    bad = [b for p in FILES for b in shadowing_imports(os.path.join(ROOT, p))]
    assert not bad, "\n".join(bad)


if __name__ == "__main__":
    test_no_local_import_shadow(); print("ok")
