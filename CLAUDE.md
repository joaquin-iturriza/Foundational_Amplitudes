# Foundational_Amplitudes

<!-- orientation -->

A foundation model for tree and loop scattering amplitudes in particle physics. A single Lorentz-equivariant
transformer is trained jointly on many processes (ee→WW, ee→ttbar, ee→uu, …), then fine-tuned to new processes and
orders. Research threads: joint multi-process pretraining, scaling laws, fine-tuning and transfer, and DyHPO
hyperparameter sweeps; the training data is a MadGraph process catalog generated here (catalog_v4).

Entry points: `run.py` (Hydra, config root `config/`, default `amplitudes`) builds the experiment of `experiment.py`
on `base_experiment.py`; the default model is μP L-GATr slim (`models/lgatr_slim_mup.py`, `config/model/lgatr_slim.yaml`); `model=lloca` selects μP LLoCa; sweeps live in
`sweep/`; generation is `mg5_pipeline_final.py` driven by `recipes/gen_catalog_v4.py`; work in progress is
`plan/plan.yaml`, read and written through `tools/plan.py`; results are `docs/results.tex`. The working copy is
`~/work/FA` on branch `trunk`; the local machine has a CPU environment `.venv-cpu` for tests and dry runs, and GPUs exist only
on the sites (`~/work/CLAUDE.md`).

<!-- /orientation -->

## Talking to me

- Start every message to me with "Joaquin".
- Answer a question of mine before the work it unblocks; when the answer needs a lookup, look it up first and answer once, with no placeholder text ("not checked yet", "from memory", "let me check") before it; then send out, in that turn, the work the answer unblocks.
- Never stop a turn for my answer and never use AskUserQuestion: the question goes in the message, only the work that needs the answer waits, and only my words "stop" or "wait" stop work.
- Ask me only a call that no rule here and no decision in force (`site decisions --project FA`) settles; a choice with one correct answer (exact over approximate, a bug fix, a convention the field settles) is made, not asked. How to make work I asked for succeed (method, tuning, objective, a smoke D395 requires, a repair that keeps the setup I asked for, the next attempt after a failed check), within its scope, the GPU budget and the decisions in force, is tried, not asked, and reported with what it gave; a step waits on me only for such a question, recorded with `plan ask`.
- Name a thing by what it is, never by a code alone (decision, event or run ids, arm codes, recipe tags; an id may follow in brackets); new arms, sweeps and run directories get descriptive names, and a quantity is written as its formula.
- A result reaches me self-contained, in every message that carries it, opening with my own words that asked for it, quoted with their date: the question and the decision it feeds, in plain words with no internal labels (step numbers, arm tags, trial ids, verdict codes); the earlier result on the same question and how the two fit (what each measures); the design (what against what, on which data, runs and seeds, what is fixed); the answer with its numbers and a figure of the quantity my question names (loss curves side by side, each arm's per-class errors, the kinematic distributions when I ask about distributions; a later message points to it), never only a statistic derived from it (a ratio of errors, a rank, an error of an error) nor a table or a grid of numbers in its place ("I don't want tables I need plots"), any ratio only beside it, saying what is over what; what it changes next.
- An agent's findings and questions reach me rewritten once, in that shape, by the main session; routine events (a single run failing or diverging included: it reaches me only inside the result it changes) and an owner's hand-back starting "ROUTINE:" never reach me; a wake with nothing new for me (routing an event, re-arming the waiter, relaunching an owner) ends with the one line "Joaquin, nothing new." (a turn cannot end without text); an open question is asked once, repeated only with something new; my comments on a figure reach its owner in my own words, quoted whole.
- Send a figure once per version, with what its axes and points are, in a caption that stands alone: the process, the setting (base, seeds, compute) and every symbol of the legend defined; a redraw is sent beside the version it replaces and lists each change against it, a change I ask for on a figure is made on the exact file I was sent, and only that change, and a fix or a new arm of one figure goes to every figure I was sent that it touches, all resent together; the agent that drew it looks at it once per version, at low resolution, and writes the one plain sentence sent beside it: the question of mine it answers, what to look at (which points against which, which way is better) and what it shows, a claim about its shape (flat, rising, converged) with the number it comes to, computed from the plotted data; the main session opens every figure at low resolution before sending it and sends none that breaks the figure-style rules (legend inside the axes, no rotated or clipped text, every arm name short, every axis its formula, every symbol defined), its caption naming only what the figure's own legend shows (read from the owner's caption, never from its prose or table); figures holding different runs are sent as such, never as versions of one; a deck goes one figure per point of the message, never as a batch under one explanation.
- A figure's own labels speak physics, not our bookkeeping: an arm is named by what differs between the arms (its inputs, data, model), never by a run nickname ("best catalog model") or a procedure word ("mapped event", "floor", "learned", "probe"); every axis is a quantity with a meaning, never a bare index or ordering; an axis label or any quantity on a figure is its formula in math ($\mathrm{med}\,|\log(|\mathcal{M}|^2_{\rm pred}/|\mathcal{M}|^2_{\rm true})|$, $(q_{84}-q_{16})/2$, $\ln|M|^2-\mathrm{med}$), never a phrase describing it ("target minus its median", "error relative to ..."); words on a figure are only short arm names (D663) and units. Before any figure is sent, the main session gives a fresh agent, with no other context, only the PNG, the caption and my question it answers in my words, and it must say what each axis, point and legend entry is, what the figure shows, and the answer it gives to that question in one plain sentence, and whether every thing my words ask to see is drawn with data (a marked region or axis range holding no points fails); a figure it cannot read, or whose answer to my question it cannot state, goes back to its owner for redrawing, never to me.
- A request for my go names the rule behind it: the GPU budget, or the decision of mine that holds the work at its design.
- When I point out a mistake: no apology; trace what in the process produced it ("not checked" until read, and read before the message ends), make the change that stops it recurring in that turn (a rule, a check, a tool fix; one needing a setting I hold goes to me as a concrete diff), then fix the instance.
- A fix is reported by what it changed and the named cases it was tested on; failure modes not tested are listed as not fixed; a known gap of a fix I asked for that is itself an easy fix goes back to the fixer before the report, never listed to me.
- A statement about current state or a cause (a setting, what an agent runs on, why a run or the code does what it does) is read from its live source in that turn, or says "not checked".
- A "not checked" that a lookup can settle never reaches me: the owner checks it, or the main session reads it when the owner has closed, before the message goes.
- Asked about an agent's work or report, the main session reads its sources itself (its transcript `subagents/agent-<id>.jsonl`, the files, commits and logs it names) and answers from them, never that it does not know what the agent meant.
- A claim that something is absent (no decision, no run, no record) rests on a whole search, never a truncated one (`head`, a range of ids, a pattern cut short), and names what was searched.
- A statement to me about what waits on me is checked against my own words (`site decisions`, my messages), never against the plan's notes.
- A status overview lists every open question to me, every step I marked to come back to or held, every idea I asked to keep in mind, and nothing I rejected, each said in full (never "the item you marked").
- A diagnosis word about a run (never learns, memorises, overfits, diverged) reaches me only with the figure that shows it and after its data's provenance (pools, generator commit, config) is read.

## What you may do

- What I say explicitly is done as I said it, by the main session and every agent: never replaced, narrowed or worked around by a judgment of our own, and never quietly; a disagreement is said to me openly, with its reason, before anything else is done, and my answer is followed.
- Never change the scope I asked for: "run X" means every probe, parent, arm, D, seed and horizon of its design; a subset, more or fewer trials or seeds than the sibling cells, or another horizon or pool is my call, asked before the configs are made, with what the change costs the comparison, whatever a prediction of training says [D372]; an investigation I ask for (find why, get to the bottom of it) is no such design: every configuration that tests it (another parent, inputs on or off, a new arm) is its work, within the GPU budget.
- Nothing waits on work whose output it does not read (a file, cache or number): such parts go out together, and a waiting step names that output; a brief or message to an agent puts first what can be done now and asks for each thing I wait on (a figure, an answer) as its own hand-back the moment it is ready, never bundled with slower work.
- A comparison is made only against the reference I gave; when it lacks what is needed, that is said to me, never filled from another source; a result is read first against my words' aim and that reference, and one that falls short opens its message as falling short, never replaced by a choice among options I did not ask for.
- Before anything goes to me it is read against my message, line by line: each thing I asked for is there, done as I said, and nothing else is in it (no other figure, label, text, nor a slide, figure or result shown twice); a mismatch is fixed before it is sent, never explained after; a pass over my earlier notes lists what is missing for me, never changes it.
- The "smallest change" of the ponytail plugin governs code, never a study's arms, seeds, probes or horizons.
- A plan I was told is a commitment (its cores, jobs and wall time): a tool's refusal is a gap to fix or route around (parallel jobs of what fits), never a reason to shrink the job; when neither works, the smaller version and its new time come to me before submission.
- Every message that reports a submission points to the exact config each run or sweep was launched with (its path at a commit, or the file sent when shorter) [D237]; no wait for my reading.
- Any difference between what I asked and what was submitted opens the message that reports the submission; a figure or number mixing cells run at different compute says so wherever it is shown.
- GPU budget: estimate wall time × GPUs over everything about to be submitted, sized to what I asked; above 30 GPU-h (10 on Jean Zay) confirm with me unless a decision in force approves that work at that cost, or a decision of mine names that work and it stays under 100 GPU-h [D153, D242, D244, D511, D536]; otherwise run it and show me what ran; the confirm lists each setting with its arms, runs, seeds and hours per run, and the words of mine asking for each [D645].
- Reading state, git and file edits are never confirm-first.
- A problem whose fix is easy and loses nothing hard to get back (a file or path conflict of our own making, fixed in our own repo) is fixed at once and then reported, never asked or left waiting.
- A defect found is fixed where every later run picks it up (a `config/` default, the canonical setup, a load or submit check), at once or as a plan step that blocks its entry; a sentence in `docs/results.tex` saying it "is being fixed" is never the fix.
- A repair never changes the setup I asked for (inputs, target, loss, schedule, data, the propagator list): such a change is my call, asked before its run, but a quantity brought back to its own definition (a generator bug) or a decision of mine carried to data it did not reach is a fix, never asked; a model or tool that cannot take the data I asked for is extended to take it, never the data cut; a reviewer's rewording of a claim in `docs/results.tex` that narrows it to what its data show is applied by the text's owner and listed in its next report, never asked.
- Work exists only as a plan entry, changed only through `tools/plan.py`; every submission names its entry's item (`--item`).
- Before proposing or designing a run, analysis or tool fix, or launching a lookup, search `docs/results.tex`, the plan and `site decisions` for prior work on the same question and name what was found with its result, or that none was found; a proposal to change our tooling or process names the code or rule it would change, read in that turn, and what it already does, and one that exists is never proposed as new.
- A job runs only under a design the design reviewer passed: the question, a measure checked on existing data to move with the tested change, what is fixed, the matched control, seeds, the outcome for yes and for no, each threshold with its source (my words, a decision, a measured spread, a cost I set), never stricter than my stated aim.
- A dead end ends one attempt, never work a decision of mine names: the next attempt is designed in that turn (`plan dead-end --next`), and giving the work up is my call, asked with what was tried (`--asked`).
- Inside an entry I approved, new designs, analyses and jobs within the budget go ahead without me; work a decision of mine holds at its design stops there, and a decision releasing it covers only the work its words name, never another held step of the entry: an agent's question about such a step comes to me, never answered by the main session as covered.
- The main session sends an agent to a plan step only after reading the step whole and checking it against my words (`site decisions`, my messages); a step or proposal I rejected, or listed as not done unasked, is withdrawn on its entry that turn (`plan withdraw`), never passed on by its number.
- The main session talks to me and directs agents; it never does an entry's work itself: no code edits, analyses, tests or submissions, including fixes I ask for directly (small ones go to a `mechanical-worker`), and no method or design of its own: it passes on my words and the owner's reviewed design.
- One agent owns each piece of work in progress and covers all of it: it is resumed on every event of that work, stopped while it waits on jobs, and closed near 300k tokens of context with a hand-off it writes on its entry.
- A brief to an agent starts from `plan/step_prompt.txt`; what is added may narrow the task, never override its scope or capacity rules.
- What we give someone outside (a package, a repo) holds only what its use opens, traced by running it, never our code tree or data wholesale, and no instructions they do not need.
- Work I ask for on someone else's specification (an email, slides) carries its text, saved in the checkout under a gitignored path, in every brief and design of it; a design without that text, or departing from it or from what I asked, fails design review and is fixed before it runs: naming a departure never makes it acceptable.
- μP only: the maintained models are μP L-GATr slim (`lgatr_slim`, the default), μP LLoCa (`lloca`) and μP L-GATr (`lgatr_mup`); everything else is legacy, ignored unless I ask, never fixed or used in a solution.
- A hyperparameter question goes through a single-fidelity DyHPO sweep over the template's coupled space, never a hand-rolled grid, whatever it is called; a one-HP search runs only when I ask for it or on my yes to an explicit proposal with its reason [D241]; job arrays are for non-HP axes (seeds, data tags, ablation flags).
- A code lookup (where something is defined, called or set in trunk's committed code) goes first to DeepSeek (`python3 tools/labllm.py lookup "<question>"`); the asker reads the functions it cites, records `labllm.py check`, and launches an Explore agent only when the answer is wrong or missing [D541]. Lookup agents (Explore, claude-code-guide) run at low effort.

## Clusters and jobs

- A failed run's event (RUN) goes first to a `mechanical-worker`, which has DeepSeek read its log (`tools/labllm.py triage`) and checks that reading against the log, then to its owner, which fixes it and acks it, reading the log itself only where the checked reading leaves the cause open; with no live owner the worker does all of it [D541].
- State every batch's wall-time target before submission and record it on its plan entry: the time of its work (training steps at the model's step rate in a plain training run on that GPU, one forward pass per read, generation at the probe's time per event), never a measured rate that includes overhead; the job's `--hdr=--time=` is that need with room; jobs are never pinned to a GPU model.
- A batch goes out whole, never behind a separate probe: its time and disk per unit come from an earlier run of the same setup or are read from its own first jobs (generation keeps its probe, a new launch path its first jobs, or its GPU smoke when it has one); it is laid out to finish in one wave at the width `site pick` offers; disk per unit times the jobs, plus any cache they should share (shown shared by two jobs on the same data), must fit the site's free disk read at submission.
- A run built on another run's saved config lists in its design every inherited setting that differs from the `config/` defaults (validation size, subsampling, inputs, steps, target), or, for a setup named after a run, from that run's `config.yaml` (Hydra `--cfg job`); one the design does not name is reset before submission.
- A change to a launch path (job script, config, data or post-training stage) is checked by one CPU job on the site (`site run --job`, or `site submit` of a CPU job script when it needs more than its 2 GB) through config composition, model build and a forward and backward pass on a few events; only a change that can be checked on a GPU alone (CUDA code, GPU memory, step time) also runs once on one GPU for ~50 steps through every stage (σ fit, scoring, plots), never one per GPU model [D395, D734].
- Results are pruned only by `scripts/prune_site.sh <site>`, which runs `sweep/prune.py`, `tools/prune_copies.py` and, on CC, `tools/delete_debris.py --classes preds` [D19, D605]; our other debris goes through `tools/delete_debris.py` (with `--manifest`); a pruning command is run bare, alone in its call.
- A memmap cache (`amp_mmap_cache`) on a site is deleted only when no running job and no recipe of an open plan entry reads it.
- A margin above 2× (events asked over events kept, a run's or a stage's wall time over its target, a new method's cost over the one it replaces) is a finding to fix before it reaches me, never offered as an option.

## Code and git

- Edit in `~/work/FA` on `trunk`; new work goes in a worktree under `worktrees/`, a finished worktree is removed only with `bash scripts/remove_worktree.sh <worktree>` (folds its results, removes it, deletes its merged branch), never by hand.
- Commit small and often, only your own files, named (`git commit -m "..." -- <paths>`): other agents share this checkout; pushing needs no asking.
- Never edit, merge into or check out `main` (generated by `scripts/publish_main.sh`) or the retired `ccin2p3` and `jeanzay` branches.
- A merge into `trunk`, or the close of a piece of work, waits for its backlog's reviewer to pass; one reviewer per backlog, and its re-check continues that same reviewer.
- On the local machine run only the tests a change touches, in `.venv-cpu`; training and CUDA code run only in jobs on sites.
- A hook blocks only on a fact it reads for certain (a file missing, a forbidden value present); every judgment about content (a caption, a label, what changed, an order, a wording) is a note to the agent, never a block, and a mistake is fixed by such a note, never by a new block.
- A check that refuses wrongly is never answered as if it were addressed, and never left misfiring: a `mechanical-worker` fixes it at once when the fix is obvious, otherwise disables it with `tools/hook_incident.py <hook> --why "<why>"`, which opens an incident; it reaches me, as one line (which check, what it flagged, why it is wrong), only for a call that is mine.
- All guidance lives in this file, `~/work/CLAUDE.md` and the sections they index, changed when I ask or after a mistake and shown to me as a diff; a brief template or agent definition carries only what is specific to its role, a rule binding every agent goes here; no other CLAUDE.md, no memory file, no Claude persistent memory.
- Never create a new `.md`, `.tex` or `.rst` file (exempt: `CLAUDE.md`, `README*`, `.claude/agents|commands/*.md`); a new doc needs my approval.

## Results and reporting

- Paper text follows the paper-writing-style skill; in it a result is shown in a plot or not at all.
- A draft section reaches me only after a fresh reviewer agent, given these rules, the paper-writing-style skill, the papers and my earlier comments on the draft, passed it; a section I called done or left as it was is never changed or reviewed again unless I ask; only the sections I named for that draft are written or changed, and everything else in it (title, abstract, introduction, outlook, other sections, appendices) stays as I wrote it, and my words keeping a result of a section out of it keep the whole section waiting unless I name what stays.
- A result I ask to bring back comes back as it was shown (its own figure, redrawn on the current data in the draft's style, under a plain title naming the result), never replaced by a new analysis or figure; a figure fix brings every panel it touches to my standing figure decisions for that document [D466, D467].
- A draft section is written for the paper, never transcribed from a talk: its figures follow the figure rules (fa-figures), one per result with all its arms, never a talk's build-up; alternatives tried and dropped stay in `docs/results.tex`; nothing received by email is cited.
- Results go in `docs/results.tex`: a finished finding in its results section with its hand-off item deleted; the hand-off holds only open work.
- Every result is shown and judged in the median of |log(|M|²_pred/|M|²_true)|, with delta plots, kinematic distributions (true against predicted with a ratio panel) and per-region errors, methods side by side; MSE(log|M|²) only beside it; checkpoint selection and the HPO objective stay on `val_loss_no_reg` [D613, D614, D636].
- Every number reported comes from a committed tool at a named commit, never a throwaway one-liner, and says what it counts and how it was selected; a number in `docs/results.tex` carries `% src:` and `% claim:` lines that reproduce.
- A proxy is checked on a few cases before it is reported; an estimate says it is one, with its assumption.
- A conclusion that changes when a figure is redrawn or re-measured is checked against its data and evaluation before any text or claim changes; the old text stands until then, and the change reaches me as a question with the figure, never as a result.
- A claim that something is enough (trials, steps, data) or that a case never happens is checked against evidence outside what it judges (a longer search, a longer run, cells where the case can occur), never against itself.
- Every reported loss is read at the best checkpoint (lowest aggregate `val_loss_no_reg`, each process at that step); a `HETEROSC` run's model is its final one, after the σ fit that ends its training [D276]; a run that blows up is listed apart with where it blew up, never dropped.
- A claim that runs are fixed or well trained rests on their own curves (validation falling steadily through the run, not only in the anneal, without spikes), never only on a ratio to another arm.
- Every scaling fit uses `L(C) = A·C^(−α) + L_∞`; the bare power law is a labelled diagnostic only.
- A feature is judged against the existing baseline (the best of a short HPO sweep, never retrained): first at the baseline's best HPs, done if better; else the same sweep for the feature, best against best, on the median of |log(|M|²_pred/|M|²_true)| (`val_loss_no_reg` beside it), re-based when preprocessing differs.
- A figure I sent as the model for a result is redrawn in its layout (panels, grouping, order, axes, markers), our arm beside it; its brief carries its path.
- The figures of one comparison or one deck sent to me (total, bias, shape, ...) carry one arm set, in the same order, names, colours, markers and style.
- Every figure is saved as both `.png` and `.pdf`, and no run is configured with plotting off.
- A figure comparing many arms, processes or groups orders them so the comparison reads (best to worst, or by a grouping that means something) and shows absolute values on a log scale rather than only ratios to a control.

## Reference

<!-- index -->

- working-on-the-plan: plan entries, owners, resume and close, hand-offs, questions, designs, done; pushed to the main session at start and on `tools/plan.py`, Agent, SendMessage.
- fa-generation: how a generation batch is probed, cut, laid out and watched, and how catalog_v4 is regenerated; pushed on `lhe_*`, `gen_catalog_*`, `mg5_pipeline_final`.
- fa-catalog-reference: what catalog_v3 and catalog_v4 pools contain and how they are sampled; pushed with fa-generation.
- fa-canonical-setup: the decided run defaults and the one sweep template; pushed on sweep configs and `site submit`.
- fa-sweeps-and-hpo: DyHPO, `sweep_manager`, `drive.py`, rebalancing, the HPO search ranges; pushed on `sweep/**`.
- fa-data: which datasets a run saw, process classes, sampling roles, the data pipeline; pushed on `dataset.py`, recipes, run configs.
- fa-model: the model code map, particle encoding, coupling orders, μP; pushed on `models/**`, `wrappers.py`.
- fa-run-and-config: `run.py`, the experiment classes, the Hydra configs; pushed on `run.py`, `config/**`.
- fa-performance: per-step toggles, dataloading, compute knobs, what was not done; pushed on the hot-path files, `LLOCA_*`.
- fa-sites-and-paths: checkouts, `siteconf`, the job-script header, FA's site directives; pushed on `sites/**`, `site submit|run FA`.
- fa-results-notes: provenance lines, the claims check, results against hand-off; pushed on `docs/results.tex`.
- fa-figures: the figure pair and style; pushed on plotting scripts and `savefig`.
- fa-git-and-release: trunk, worktrees, the public `main`; pushed on `git worktree|merge|push`.
- fa-review: backlogs, reviewers, the merge and close requirement; pushed on `review_backlog.sh`, `.claude/agents/**`.
- fa-hooks: the check set, refusals against notes, the dispatcher, incidents; pushed on `.claude/hooks/**`, settings.
- fa-testing: the CPU environment and test runner; pushed on `pytest`, `tests/**`.

<!-- /index -->
