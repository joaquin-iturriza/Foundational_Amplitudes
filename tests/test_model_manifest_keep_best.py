"""model_manifest list: a finished fine-tune's best checkpoint is kept unless the run saved per-event predictions (D149 deleted
the best checkpoints of runs drawn only in MSE; D627 needs them)."""
import contextlib, io, os, sys, tempfile, time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "analysis", "storage"))
import model_manifest as mm


def _run(t, name, preds):
    d = os.path.join(t, "runs", "tp3_x", name)
    os.makedirs(d)
    for f in ("config.yaml", "model_run0_best.pt.gz", "model_run0_final.pt.gz") + (("preds_test.npz",) if preds else ()):
        open(os.path.join(d, f), "w").write("pretrained_path: /some/parent\n")
        old = time.time() - 10 * 86400
        os.utime(os.path.join(d, f), (old, old))
    return d


def main():
    with tempfile.TemporaryDirectory() as t:
        _run(t, "nopreds", False); _run(t, "withpreds", True)
        mm.RUN_ROOTS = [os.path.join(t, "runs")]
        mm.LOWD = None
        mm.all_parents = lambda: set(); mm.queue_names = lambda: set(); mm.item_globs = lambda: []
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            mm.cmd_list()
        dec = {}
        for l in buf.getvalue().splitlines():
            c = l.split("\t")
            if len(c) > 6 and c[0] in ("keep", "delete"):
                dec[(os.path.basename(c[5]), os.path.basename(c[1]))] = c[0]
        assert dec[("nopreds", "model_run0_best.pt.gz")] == "keep", dec
        assert dec[("nopreds", "model_run0_final.pt.gz")] == "delete", dec
        assert dec[("withpreds", "model_run0_best.pt.gz")] == "delete", dec
    print("ok")


if __name__ == "__main__":
    main()
