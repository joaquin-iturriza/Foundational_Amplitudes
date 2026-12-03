"""analysis/extrap_explain/cpu_census.py: kernel families; unmeasured nodes are never compared as families."""
import os, sys
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "analysis", "extrap_explain"))
import cpu_census as c


def test_family():
    assert c.family("ccwgslurm0110") == c.family("ccwgislurm0100") == c.family("ccwslurm0143") == c.family("A") == "A"
    assert c.family("ccwslurm0025") == c.family("ccwslurm0040") == "B"
    for n in ("ccwslurm0100", "ccwgslurm0201", "b9g47n2003.cern.ch", "jean-zay-iam01", "H100"):
        assert c.family(n) == "unmeasured", n
    assert c.family(None) == "unknown"


if __name__ == "__main__":
    test_family(); print("ok")
