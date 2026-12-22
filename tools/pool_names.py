"""Pool-name rules shared by the run (experiment.py) and tools that read saved configs without the training stack
(tools/cfg_check.py): this module imports only tools.kit_hardps (numpy)."""
import re

from tools import kit_hardps


def is_loop_pool(name):
    """A loop pool by name: catalog <entry>_nlo / loop-induced <entry>_loop, or a two-loop-file loop target
    (tools/kit_hardps.TWOLOOP: kit_ho_gg_tt__vb2, ...), or a KIT one-loop virtual target (kit_ee_tt__virt_finite[__hard])."""
    return (re.search(r"_(nlo|loop)(_|$)", name) is not None or kit_hardps.is_loop_target(name)
            or (kit_hardps.is_kit(name) and kit_hardps.parse(name)[1].startswith("virt")))
