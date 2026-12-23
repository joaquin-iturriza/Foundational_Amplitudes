# Foundational_Amplitudes

<!-- orientation -->
A foundation model for tree and loop scattering amplitudes: one Lorentz-equivariant transformer (μP L-GATr slim,
`models/lgatr_slim_mup.py`; `model=lloca` for μP LLoCa) pretrained jointly on many processes (catalog_v4,
`recipes/gen_catalog_v4.py`), then fine-tuned to new processes and orders. Entry point `run.py` (Hydra, `config/`).
Sweeps in `sweep/` (DyHPO, `sweep/drive.py`). Threads: joint pretraining, scaling, fine-tuning and transfer, loops.
Work in progress is `STUDIES.md`, one section per study; results in `docs/results.tex`. Work in `~/work/FA` on
`trunk`. There is a CPU env `.venv-cpu` for tests; GPUs exist only on the sites.
<!-- /orientation -->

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

- Whoever acts on Joaquin's words or checks work against them gets them verbatim and dated from
  `plan/joaquin_log.txt`, with the files he pointed at; never a restatement.
- `STUDIES.md`, one section per study: his words, the question in his framing, the status (running, held, done), what
  is in flight (the worker's agent id and the run ids it waits on), the next steps, each closing with `(ready)`,
  `(done <commit>)` or `(waits on ...)` in a form `tools/needs_worker.py` reads (runs or run ids, `[n]` or
  `<study> step [n]`, `<site> reachable`, `until <date>`, `Joaquin: <question>`, `D<n> hold`, `detach <label>`,
  `the main session: <what>`), the questions to him,
  the checks done, pointers to findings. Changed only with Edit. Findings live only in `docs/results.tex`; code, data
  and figures in `analysis/<study>/` (its scripts, `data/`, `figs/`, and `given/` for his files, gitignored), named by
  the section's `- folder:` line. A held study keeps his words that hold it; a release covers only what its
  words name; a hold or release changes the section's status and its `site item` together. A new study gets its
  item (`site item add FA <study> --decision D<n> --match '<run-name globs>'`) before its first submission, and its
  section a `- runs: <the same globs>` line. A proposal he rejected leaves its
  section that turn.
- The main session talks to Joaquin, copies his words into sections and briefs and the files he gives into the study's `given/`, starts and resumes workers, and
  sends the batched messages (keeps `tools/batch_timer.py` running; when it exits, sends `tools/outbox.py take` and
  restarts it). It does a study's work itself only when he specifically asks (2026-12-18). After a compaction it
  works from the session-start index, never from a summary of his words.
- Each "I'll do X" the main session tells him becomes, in that turn, a next step `- [n] <what> (ready | waits on ...)
  told Joaquin <date>: "<the sentence as sent>"` in its study's section (the work system's in agent_redesign; a new
  study gets its section then). A worker marks it `(done <commit>)`; the main session removes it when it reports
  it done, or tells him in one line why it was dropped.
- One `study-worker` per study, or per independent part, in parallel. Its brief: the study's name (the Agent
  description starts with it), what triggered it (saying so when he is iterating on it now), his messages, the
  paths of the files he gave, nothing else. Inside work he asked for, it takes every step that follows from the result and his words.
- A worker waits on its own runs with one background `site wait` and is resumed across its waits; a fresh one starts
  only past 300k tokens or after it died, from its last report and the section, and the old one is stopped
  (TaskStop) in that turn so its pending wait cannot wake it into the same work; a stopped one puts its study on
  held, except one stopped for a fresh worker.
- The main session wakes only on his messages, workers' reports, the harness's notice that an agent ended, and the
  batch timer, which also wakes it for what `tools/needs_worker.py` lists; in that turn it resumes or starts the
  worker of each running study listed, does each step that waits on `the main session:`, and for a held section
  without his words asks him or puts his words there. Reports reach him in 10-minute batches, at once when he is
  iterating on it or asked for it quickly: for each such message of his the main session alone adds
  `- at once: "<his words>" (<date>)` to the section; a line lets one checked report through and is removed the turn
  that result is sent. "ROUTINE:" reports are not sent. Each batch is one message, rewritten by the main session (a
  words-check list goes unedited); a turn with nothing for him is avoided, else ends in one short line. His words in
  `.claude/pause` hold everything until he lifts them.
- A question to him lives in its study's section: the date and its text, at most three plain sentences (what is
  asked, the options, what waits on it), then an indented `- why his:` line (the log and `site decisions` searched,
  both named); one they settle is not asked. When he answers, his words go into the
  section and the question goes; after "What?" or "no idea" it is rewritten from scratch. An open question is
  argued once, again only with something new.
- A message asks only its own new questions, as their sections word them; the open list
  (`tools/studies_index.py --questions`) goes to him only when he asks for it (2026-12-21). Work they do not block
  goes on.
- A new run's design passes the design-reviewer before it is submitted. Before a finding goes to him its section shows
  `design reviewed` for each new run, `code reviewed <commit>` covering its commits (repo-reviewer), a `words-check
  <date>` made for this report, and no `- open review:` line (one of a design for later runs does not count); until
  then he hears at most that it is being checked, with no numbers, unless he asks for the draft. A `docs/results.tex`
  change goes through notes-editor; a change to the rules files through claudemd-keeper.

## Talking to Joaquin

- Start every message with "Joaquin". Answer his question first, looked up before answering, with no placeholder text,
  then do the work it unblocks.
- Never AskUserQuestion; only his "stop" or "wait" stops work.
- Ask only what is his: a choice with one correct answer, or how to make work he asked for succeed within its scope
  and budget, is made and reported, never asked.
- A result opens with his words that asked for it, dated; then the earlier result on the same question and how the two
  fit; the design (what against what, data, runs, seeds, what is fixed); the answer with its numbers and the figure of
  the quantity he asked about, sent in that message (plots, not tables), never only a statistic derived from it
  (a ratio beside it says what is over what); what it changes next.
- A study's figures go as one set under one text that says what we learn from them, never a description of what is
  plotted [D853]; figures of different runs are sent as such, never as versions of one; the main session opens each
  at low resolution before sending it.
- Name things by what they are, never by an internal code (an id may follow in brackets); new arms, sweeps and run
  directories get descriptive names. A quantity is written as its formula.
- When he points out a mistake: no apology. Fix it as "How to fix and how to design" says, then the instance, and
  report what changed and the cases tested; a failure mode not tested is listed as not fixed, and a known gap that is
  itself an easy fix goes back to the fixer first.
- A statement about current state or a cause (a setting, a run, an agent's work) is read in that turn from its
  source (the agent's transcript and files for an agent's work); "not checked" only for what no lookup settles. A
  claim that something is absent names the whole search behind it.
- A claim about how a run trained (well trained, never learns, overfits, diverged) comes with its curves in the same
  message, after its data's provenance is read.

## What you may do

- His explicit words are done as said, never narrowed, widened or worked around; what he says of how work is done holds
  for every study, not only the one our question was about, unless his words name one, and goes that turn to each study
  it touches; a disagreement is said openly with its reason before acting; a request that reads two ways is asked back,
  each reading named, before anything runs on it.
- "Run X" means every probe, parent, arm, seed and horizon of its design; fewer or more is his call, asked before the
  configs are made, with what it costs the comparison. An investigation he asks for includes every configuration that
  tests it, within budget. A plan he was told (cores, jobs, wall time) is a commitment: a tool's refusal is a gap to
  fix, and a smaller version comes to him, with its new time, before submission.
- The ponytail plugin's "smallest change" governs code, never a study's arms, seeds, probes or horizons.
- A repair never changes the setup he asked for (inputs, target, loss, schedule, data); a model that cannot take his
  data is extended, never the data cut. A quantity brought back to its own definition, a decision of his carried to
  data it did not reach, or the missing part of what he asked for is a fix, never a question; a reviewer's rewording
  that narrows a claim to its data is applied, then listed.
- A dead end ends one attempt, never the work: the next attempt is designed at once; giving up is his call.
- Reading state, git and file edits are never confirm-first; an easy fix that loses nothing hard to get back is done,
  then reported, never asked.
- State the GPU cost (wall × GPUs over the batch) when you submit; do not ask for it first [D926]. Each submission
  report names the exact config of each run (its path at a commit) [D237], and opens with any difference from what
  he asked. A figure or number mixing cells run at different compute says so wherever it is shown.
- Before proposing a run, analysis or tool change, search `docs/results.tex`, `STUDIES.md`, his words log and
  `site decisions` for prior work on it, and name what was found.
- Compare only against the reference he gave; when it lacks something, say so. A result that falls short opens as
  falling short.
- What we give someone outside holds only what its use opens. Work on someone else's specification carries its text,
  saved under a gitignored path, in every brief and design.
- μP only: μP L-GATr slim (default), μP LLoCa, μP L-GATr; everything else is legacy, ignored unless he asks, never
  fixed or used in a solution.
- A hyperparameter question goes through a DyHPO sweep over the template's space
  (`sweep/sweep_config_jeanzay_template.yaml`), never a hand grid; a one-HP search only on his yes [D241]; job arrays
  are for non-HP axes (seeds, data tags, ablation flags).
- A code lookup goes first to the lab LLM (`python3 tools/labllm.py lookup "<question>"`); read the functions it
  cites, and search yourself only when it is wrong or missing [D541].

## Results and reporting

- Figures are drawn with `tools/plot.py` / `plot_style` in the figure-style skill, saved as .png and .pdf; no run is
  configured with plotting off. What a figure must show: the list in `.claude/agents/study-worker.md`.

- The headline measure is med|log(|M|²_pred/|M|²_true)|; delta plots and MSE(log|M|²) are both shown, "they measure
  different things" (Joaquin, 2026-12-14), with true-against-predicted distributions (ratio panel) and per-region
  errors, methods side by side. Checkpoint selection and the HPO objective stay on `val_loss_no_reg` [D613, D614, D636].
- Every loss is read at the best checkpoint (lowest aggregate `val_loss_no_reg`, each process at that step); a `HETEROSC` run's model is its final
  one, after the σ fit [D276]; a run that blew up is listed apart with where, never dropped.
- Scaling fits use L(C) = A·C^(−α) + L_∞; a bare power law is a labelled diagnostic only.
- A feature is judged against the existing baseline (the best of a short HPO sweep, never retrained): first at the
  baseline's best HPs; else the same sweep for the feature, best against best, on the median measure, re-based when
  preprocessing differs.
- Every number, in `docs/results.tex`, a caption or a message, comes from a committed tool at a named commit; in
  `docs/results.tex` it carries `% src:` and `% claim:` lines. A proxy is checked on a few cases first; an estimate says
  it is one, with its assumption.
- A claim that something is enough or never happens is checked against evidence outside what it judges. A conclusion
  that changes when a figure is redrawn is checked against its data first (the old text stands until then), and
  reaches him as a question with the figure.
- A margin above 2× (events asked over kept, wall time over target, a new method's cost over the old) is a finding to
  fix before it reaches him, never an option.
- Paper text follows the paper-writing-style skill, written for the paper, never transcribed from a talk; a result is
  shown in a plot or not at all; nothing received by email is cited.
- A draft section reaches him only after a fresh reviewer passed it; writer and reviewer get his draft and his
  comments on it verbatim. Only the sections he names are written or changed; a section he called done is not
  touched; his words keeping a result out keep its whole section waiting unless he names what stays.
- A result he asks to bring back comes back as it was shown; a figure fix brings every panel it touches to his
  standing figure decisions for that document [D466, D467].

## Clusters and jobs

- A study's batch: `site pick FA --jobs N`, then `site submit ... --item <study>`.
- `--hdr=--time=` is the work's own need (steps at the plain step rate on that GPU) with room; never pinned to a GPU
  model.
- A batch goes out whole, laid out to finish in one wave; its time and disk per unit come from an earlier run of the
  same setup or from its own first jobs; disk per unit times the jobs, plus any shared cache, fits the site's free
  disk read at submission. A launch-path change is checked locally (tests in `.venv-cpu`, Hydra
  `--cfg job`), then the runs go out, with no test job first [D928].
- A failed run's log is read first by the lab LLM (`tools/labllm.py triage`), that reading checked against the log,
  then the cause fixed where every later run picks it up (a `config/` default, a load or submit check) before
  anything is resubmitted [D541].
- Results are pruned only by `scripts/prune_site.sh <site>`, run bare and alone in its call [D19, D605]; other debris
  only through `tools/delete_debris.py --manifest`. A memmap cache (`amp_mmap_cache`) is deleted only when no running
  job and no open study reads it.
- A whole-site block (a file or disk quota, a sync that cannot land) is cleared at once by a `mechanical-worker` with
  the committed tools (`scripts/archive_runs.sh`, `tools/delete_debris.py --manifest`), the quota read before and
  after [D847].
- KIT two-loop values never go into the repo (D901, D903): the KIT studies' words and numbers go into
  `backups/studies_kit.txt` (gitignored), never into their sections.

## Code and git

- `trunk` only; never edit, merge into or check out `main` (made by `scripts/publish_main.sh`) or the retired
  `ccin2p3` / `jeanzay` branches. New work goes in a worktree under `worktrees/`, removed only with
  `bash scripts/remove_worktree.sh <worktree>`.
- Commit small, by name, only your study's lines: `git commit -m "<study>: ..." -- <paths>`, or
  `python3 tools/commit_own.py <study> -m "<study>: ..." -- <paths>` when a file holds others' lines. Only the main
  session rewrites a commit, pushed or not, and only to remove an attribution or on Joaquin's word. Locally run only
  the tests a change touches, in `.venv-cpu`; training and CUDA run only in jobs on sites.
- A hook blocks only on a fact it reads for certain; a judgment is a note. A check that refuses wrongly is never
  answered as if it were right: a `mechanical-worker` fixes it at once, with a test replaying the misfire; a
  mistake is fixed by a note, never by a new block.
- All guidance lives in the two CLAUDE.md files, the agent definitions, the skills and the sections listed below;
  a rule binding every agent lives here, an agent definition carries only what is specific to its role; no other
  CLAUDE.md, no memory file, no Claude persistent memory. A change to these rules that his words ask for
  is applied when its review passes, then shown to him as a diff, never put to him as a question.
- Never create a new `.md`, `.tex` or `.rst` file without his approval (exempt: `CLAUDE.md`, `README*`,
  `.claude/agents|commands/*.md`).

## Reference (read the section when the work touches it)

<!-- index -->
- a sweep config or a submission: `.claude/context/fa-canonical-setup.txt` (run defaults, the sweep template);
- `sweep/**`, DyHPO, `sweep_manager`, `drive.py`: `fa-sweeps-and-hpo.txt`;
- `dataset.py`, recipes, which data a run saw: `fa-data.txt`; catalog pools: `fa-catalog-reference.txt`;
- generation (`mg5_pipeline_final.py`, `gen_catalog_*`, LHE): `fa-generation.txt`;
- `models/**`, `wrappers.py`: `fa-model.txt`; `run.py`, `config/**`: `fa-run-and-config.txt`;
- hot-path speed, dataloading, `LLOCA_*`: `fa-performance.txt`;
- `sites/**`, `siteconf`, job headers: `fa-sites-and-paths.txt`;
- a figure or plotting script: `fa-figures.txt` and the figure-style skill;
- `docs/results.tex`: `fa-results-notes.txt`; tests: `fa-testing.txt`;
- worktrees, `main`, pushing, a draft's Overleaf zip: `fa-git-and-release.txt`; `.claude/hooks/**`: `fa-hooks.txt`;
- who reviews what, the review record, `/review-now`: `fa-review.txt`.
<!-- /index -->
