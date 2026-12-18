# Foundational_Amplitudes

A foundation model for tree and loop scattering amplitudes: one Lorentz-equivariant transformer (μP L-GATr slim,
`models/lgatr_slim_mup.py`; `model=lloca` for μP LLoCa) pretrained jointly on many processes (catalog_v4,
`recipes/gen_catalog_v4.py`), then fine-tuned to new processes and orders. Entry point `run.py` (Hydra, `config/`).
Sweeps in `sweep/` (DyHPO, `sweep/drive.py`). Results in `docs/results.tex`. Work in `~/work/FA` on `trunk`. There
is a CPU env `.venv-cpu` for tests; GPUs exist only on the sites.

## How to fix and how to design

Joaquin, 2026-12-18: "Build it correctly, not only in the sense that the last mistake is patched, but look at it as a
whole, and really make sure that it won't have a problem in the future."

- A fix or a design (code, a tool, a hook, a rule, a study's setup) starts from the purpose of the whole piece, not
  the last failure. Write down every case it must handle (normal use, each way it can fail, a restart or crash,
  two things at once, Joaquin present or away). For each case, say what handles it and which existing pieces it
  touches. Fix the cause that produced the mistake, so the whole class goes, never only the instance.
- Before replacing or removing a piece, say what it was for, whether it worked (with evidence) and how it failed;
  its purpose is kept unless Joaquin drops it.
- A design of a tool, hook, agent or rule goes through the design-reviewer with that case list before it is built.
  Finished work goes through words-check (Joaquin's words and this section, nothing of ours) before it is reported
  as done, and its list goes to him unedited.

## How work runs

- `STUDIES.md` holds one section per study: Joaquin's words, the question, the status, the runs in flight, the next
  steps (`ready` / `waits on <runs>` / `waits on Joaquin`) and the questions to him. Code, data and figures live
  in `analysis/<study>/`. Findings go only in `docs/results.tex`; the section points to them. No other tracking file.
- The main session talks to Joaquin, keeps STUDIES.md current and directs agents; it does a study's work itself
  (code edits, analyses, tests, submissions) only when Joaquin specifically asks it to (2026-12-18). It starts a fresh
  `study-worker` agent per study, or per independent part, in parallel. A worker reads the section and
  folder, does what is ready, writes back, and ends.
- The main session wakes on two things only: a worker ending (its report) and a batch's `site wait` ending. No
  heartbeat, no event watcher.
- A worker that submits jobs writes their run ids into the section and goes on with every step that does not need
  them; it ends when only waiting steps are left. The main session then runs one `site wait <run ids>` in the
  background per batch; when it ends, a fresh worker takes the steps that waited on those runs. Take the next step
  when the result and Joaquin's framing make it obvious; wait for him only when the choice is his.
- Context: an agent cannot see how full its context is, so a hook (`context_note.py`) tells it. A worker past 300k
  tokens (auto-compaction is at 500k) writes where it stands into the section and ends; a fresh one continues from
  it. Keep each worker to one piece of work so most end long before. The main session writes Joaquin's words and
  answers into STUDIES.md when he says them, not later; after a compaction it resumes from the study index the
  session-start hook prints, and reads a section whole before acting on it.

## Talking to Joaquin

- Start every message with "Joaquin". Answer his question first, then do the work it unblocks.
- A result comes self-contained:
  - his words that asked for it, with their date;
  - the earlier result on the same question;
  - the design: what against what, data, seeds;
  - the answer, with numbers and the figure of the quantity he asked about (plots, not tables);
  - what it changes next.
- Name things by what they are, never by an internal code. A quantity is written as its formula.
- Ask only what no rule and no decision of his settles. A request that reads two ways is asked back before anything
  runs. Every message that has a question for him ends with every question still open to him, numbered and in full (2026-12-18). Work they do not block goes on.
- A disagreement is said openly, with its reason, before acting. His explicit instructions are done as said, never
  narrowed. A run he asks for means every arm, seed and setting of its design.
- When he points out a mistake: no apology. Find the cause, fix it where it would recur, then fix the instance, and
  say what changed and how it was tested.
- State GPU cost (wall × GPUs) when you submit; do not ask for it first. Each submission report names the exact
  config (path at a commit).

## Figures

- One figure per result with all its arms. Legend inside the axes, every axis a formula, short arm names that say
  what differs, absolute values on a log scale where many arms are compared. Saved as .png and .pdf through
  `plot_style` (`tools/plot.py`).
- The caption stands alone: process, setting, every axis and legend entry defined.
- Look at every figure at low resolution before sending it. If Joaquin is away, a fresh agent that has only the PNG,
  the caption and his question must be able to say what it shows. If he is iterating with you live, skip that.

## Results

- Judge on med|log(|M|²_pred/|M|²_true)| with delta plots, true-against-predicted distributions with a ratio panel,
  and per-region errors; MSE(log|M|²) only beside it. Read every run at its best checkpoint on `val_loss_no_reg`.
  Fit scaling as L(C) = A·C^(−α) + L_∞.
- Every number comes from a committed script. A number in `docs/results.tex` carries `% src:` and `% claim:` lines.
- Compare only against the reference he gave. A result that falls short is reported as falling short.
- A claim about current state (a run, a setting, a cause) is read from its source in that turn, or marked
  "not checked".

## Clusters and data

- Sites (CC-IN2P3, Jean Zay, lxplus) only through `site`: `sync`, `submit`, `pick`, `runs`, `logs`, `fetch`,
  `copy`, `wait`. Never ssh, scp, rsync or edit on a cluster by hand. Use every site that is up, Jean Zay included
  (`--allow-jeanzay`). Login nodes take only submissions and short reads; longer CPU work is a `site run --job`.
- Never delete costly cluster data: runs, checkpoints, results, hard-to-make data. Results are pruned only by
  `scripts/prune_site.sh`. Our own cheap-to-rebuild debris is deleted with a manifest (`tools/delete_debris.py`)
  and reported.
- No hardcoded paths: Python uses `siteconf`, configs use `${oc.env:DATA_DIR}`.
- A site that does not answer is retried once, then reported once with the hop that fails.

## Code and git

- `trunk` only; never touch `main` (made by `scripts/publish_main.sh`). Bigger changes go in a worktree under
  `worktrees/`, removed with `scripts/remove_worktree.sh`.
- Commit small, only your own files, by name: `git commit -m "..." -- <paths>`. Run the tests a change touches, in
  `.venv-cpu`.
- No commit, file or message carries attribution to Claude, Anthropic or an AI. Commits are Joaquin's.
- KIT two-loop values never go into the repo (D901, D903).
- Maintained models: μP L-GATr slim, μP LLoCa, μP L-GATr only. Hyperparameter questions go through a DyHPO sweep
  over the template's space (`sweep/sweep_config_jeanzay_template.yaml`), never a hand grid.
- The lab LLM (`python3 tools/labllm.py`) is a cheap first reader for code lookups and logs; its key is used as is.

## Reference (read when the task needs it)

`.claude/context/`: fa-canonical-setup (run defaults), fa-sweeps-and-hpo, fa-data, fa-model, fa-run-and-config,
fa-generation, fa-catalog-reference, fa-sites-and-paths, fa-performance, fa-figures, fa-results-notes, fa-testing,
fa-git-and-release. Joaquin's standing decisions: `site decisions --project FA`.
