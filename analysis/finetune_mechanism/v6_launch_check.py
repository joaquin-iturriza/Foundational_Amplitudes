# finetune_mechanism step [4] (design v6.1): Hydra --cfg job of each v6 arm's trial command (sweep/run_trial.build_command)
# against its v5 run's config.yaml, key by key. Usage: .venv-cpu/bin/python analysis/finetune_mechanism/v6_launch_check.py <dir>
# <cc_project_dir> with <dir>/base/config.yaml = runs/kit/kit_A_uq_zgggg_me2_n500000_t12500/config.yaml and
# <dir>/<v5 run>.yaml (runs/ftmech_zng4g_<v5 run>/config.yaml) read from CC; <cc_project_dir> is CC's checkout, the
# ${PROJECT_DIR} the configs' paths resolve to there (`site where`), so the composed paths compare equal to the v5 runs'.
# Writes data/v6_launch_check.txt.
import sys, os, subprocess, yaml
sys.path.insert(0, '.'); S, CC = sys.argv[1], sys.argv[2]
lines = []
import sweep.run_trial as rt
rt._rerooted_base_paths = lambda base: []
def flat(d, p=''):
    o = {}
    for k, v in d.items():
        if isinstance(v, dict): o.update(flat(v, p + str(k) + '.'))
        else: o[p + str(k)] = v
    return o
arms = {'scrseed_b128': 'scrseed_b128_s42', 'ftnosetps_b128': 'ftnosetps_b128_s48', 'ftnosetpreps_b128': 'ftnosetpreps_b128_s45'}
# skipped: the run's own names and paths, and the fields run.py fills from the recipe at run time (data.dataset,
# data.amp_orders) and from warm_start_idx's resolution (0 in a saved run, null in the command), the same for both runs
skip = {'run_dir', 'run_name', 'training.result_path', 'exp_name', 'base_dir', 'training.is_dyhpo_run', 'data.dataset', 'data.amp_orders', 'warm_start_idx'}
for arm, v5 in arms.items():
    cfg = yaml.safe_load(open(f'sweep/sweep_config_ftmech_zng4g_deflr_{arm}.yaml'))
    cfg['paths'] = {'project_dir': os.getcwd()}
    t = cfg['fidelity_schedule']['t_steps'][0]
    cmd = rt.build_command(cfg, {'training.lr': 0.01}, '/x/run', 0, '/x/r.json', t, increment_steps=t)
    cmd = [os.path.abspath('.venv-cpu/bin/python')] + cmd[1:]
    i = cmd.index('--config-path'); cmd[i + 1] = S + '/base'
    cmd = [c.replace('${PROJECT_DIR}', CC) for c in cmd]
    out = subprocess.run(cmd + ['--cfg', 'job'], capture_output=True, text=True)
    if out.returncode: lines.append(f'{arm} FAILED {out.stderr[-800:]}'); continue
    a = flat(yaml.safe_load(open(f'{S}/{v5}.yaml'))); b = flat(yaml.safe_load(out.stdout))
    lines.append(f'=== {arm} vs v5 {v5}')
    for k in sorted(set(a) | set(b)):
        if k in skip: continue
        va, vb = a.get(k, '<absent>'), b.get(k, '<absent>')
        if str(va) != str(vb): lines.append(f'   {k} : {str(va)[:70]} -> {str(vb)[:70]}')
open('analysis/finetune_mechanism/data/v6_launch_check.txt', 'w').write('\n'.join(lines) + '\n')
print('\n'.join(lines))
