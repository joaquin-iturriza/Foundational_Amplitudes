# Studies

One section per study. A fresh agent continues a study from its section and its folder (`analysis/<study>/`, or
the paths the section names). Keep each section current: status, runs in flight, next steps (each `ready`,
`waits on <run ids>` or `waits on Joaquin`), questions to Joaquin, checks. Findings go to `docs/results.tex`; a section
only points to them. Full pre-rebuild history: `git show 89a51067d:plan/plan.yaml`.

## agent_redesign: the redesign of how agents work on this project

- folder: analysis/agent_redesign/
- status: running
- question: Does the implemented redesign (hooks, review, supervisor, owners and hand-offs, rules-only CLAUDE.md with pushed sections) hold on tonight's real states and in live use?
- his words:
  - "everything else I believe looks good I believe, you can start" (2026-10-30T04:46, D186)
  - "Great, yes, run that matched trial." (2026-10-31T00:16, D203)
  - "Apply the trial exemption" (2026-10-31T00:38, D211)
  - "So right now, we let things that are running finish, but nothing else gets done except two things: The catalog4 + pp beams mixtures, smart sampling arm, we see the results of the mixtures, we see using the het loss the places where the network is uncertain, and decide what to do then, but nothing more than that." (2026-10-31T04:23, D221)
  - "Yes, please do that now then." (2026-10-31T04:35, D224)
  - "So right now, we let things that are running finish, but nothing else gets done except two things: The catalog4 + pp beams mixtures, smart sampling arm, we see the results of the mixtures, we see using the het loss the places where the network is uncertain, and decide what to do then, but nothing more than that." (2026-10-31T04:23, D225)
  - "The agent redesign also, seems like those are quick fixes. the cold read agent stays held for now." (2026-11-04T18:44, D268)
  - "Yes, continue, I stopped you to say something" (2026-11-04T18:49, D272)
  - "Yes, register the fix, I don't see how it is my call if I asked you to do implement the fix." (2026-11-04T21:07, D281)
  - "why are you asking me, of course" (2026-11-06T19:52, D321)
  - "I'm not really sure how you are counting the token usage here, but indeed 10 minutes seems reasonable, though we should keep track of the usage before and after." (2026-11-07T16:59, D330)
  - "Yes, please clean up the repo, this is unacceptable, make sure things are set up so this can't happen again" (2026-11-09T22:54, D334)
  - "I already answered the sweep template question many weeks ago, yes, the template should be fixed" (2026-11-10T00:42, D346)
  - "8k is fine." (2026-11-10T00:52, D347)
  - "Yes, please delete those flat quota copies." (2026-11-12T03:30, D410)
  - "The 10 min batch is fine." (2026-11-12T14:37, D416)
  - "Yes, let's see how we do now and decide after, since it's a substantial change" (2026-11-19T10:38, D500)
  - "Okay, I think now it ran" (2026-11-19T17:51, D504)
  - "Yes, make that change" (2026-11-24T13:41, D536)
  - "But I'm explicitly asking you to do it, what else does the classifier need?" (2026-11-24T14:11, D543)
  - "Yes, build a to e" (2026-12-04T11:07, D779)
  - "1. stay parked for now" (2026-12-14T17:34, D939)
- decisions: D186, D203, D211, D221, D224, D225, D268, D272, D281, D321, D330, D334, D346, D347, D410, D416, D500, D504, D536, D543, D779, D939, D926
- next steps:
  - [38] Send Joaquin the held figures and findings, each cold-read, one per message (ft_edge traj x2 + arms, dan_on_v4 delta/dist PP4, hp_defaults lr_sens_batch/scale_wd_steps, zng_collab context/nll_lloca_n2/curves_slim with the 177x finding 2026-12-03T22:41, target_v4 x6 after v1-legend redraw, tt_ratio_hist after its caption fix, the curve-label cause finding 2026-12-03T16:15); send_check fix 9b6c0d6ba is in (waits on 2026-12-18 the main session's call on dan_on_v4_delta_PP4's legend room (keep, or titled one-line legend on both PP4 figures; handed back 2026-12-16) and its send of the held set)
  - [40] Weekly: rerun the failure-history extraction on Joaquin's messages (commit the scratchpad extract.py/build.py as a tool first) and send him the per-class failure counts per week against the earlier weeks (waits on 2026-12-21 weekly rerun of the failure-history extraction)
  - [44] Jean Zay: move the archive tars from SCRATCH /lustre/fsn1/projects/rech/itg/ulm49ia/runs_archive_staging_20261215 to STORE runs_archive (one CPU job on the archive partition, item jz_archive_store: cp each tar, cmp against the SCRATCH copy, only then remove the SCRATCH copy) by 2026-12-29, before SCRATCH's 30-day purge; staged by the dev-QOS archive jobs of 2026-12-15 (waits on 2026-12-18 Jean Zay reachable again: read the STORE move rerun's store_move_1984184.out in the JZ checkout (3 pretrain25 tars as <name>.20261215.tar) and that SCRATCH runs_archive_staging_20261215 is empty; SCRATCH purge deadline 2026-12-29)
  - [45] Jean Zay WORK wave 2: read the 8 family-sharded plot-packing jobs (tools/pack_plots_tree.py @f5242d6a0), lfs quota after, rerun any shard with PACK_FAIL or SKIP_RECENT units once they are older than 1 h; tell extrap_explain's owner (a934e274493a8ea4a) the free count for --allow-jeanzay (waits on 2026-12-18 Jean Zay reachable again (unreachable since 2026-12-17 ~10:10): read the 8 family-sharded packing jobs' logs in SCRATCH zz_archive_20261215/pack_<jobid>.out (slurm 1984033-1984134, runs in the entry's evidence) and lfs quota -p 20305284 /lustre/fswork)
- questions to Joaquin: none
- questions closed (2026-12-18):
  - (asked 2026-12-15) the CLAUDE.md index line naming a draft's Overleaf zip, so its section is pushed on zip and overleaf_pack.py commands. Moot: the reference push (context_push) is retired (9965d65a2), so no index line triggers a push; the zip rule is in .claude/context/fa-git-and-release.txt (line 22), and the CLAUDE.md index line now names it, a rules change shown to Joaquin as a diff (CLAUDE.md: "A change to these rules is shown to Joaquin as a diff"), not a question.
  - (asked 2026-12-16) whether to clean up or move the non-FA directories on Jean Zay WORK (mg5amcnlo, conda) if plot packing did not keep WORK under 500k files. Moot: its condition does not hold; `lfs quota -p 20305284 /lustre/fswork` read 2026-12-18 gives 463,235 of 500,000 files (497,952 before the packing). Asked again, with that day's count, only if WORK nears the limit with nothing of ours left to pack or archive.
- checks: design reviewed 2026-12-15: PASS (the last passed design below)
- last hand-off (2026-12-15): Task 1, the dan_on_v4 PP4 read: FA-ccin2p3-098f576b exited 1 with AssertionError (0, probes differ) at analysis/catalog_case/dan_on_v4.py:168, because Daniel's reads SCRATCH/zz_v4_short_dan_c_best are gone on CC (`site run ccin2p3 FA -- ls`). Rerunning it needs both models' PP4 reads regenerated first (scripts/job_catalog_v3_short.sh:580 dan_c_best and :572 v4_het_long_best LONG_BEST=cov_v4_long_hpo8_cc_68224/trial_1262, mode eval, V3_AXES=PP4), then --pp4-read and --pp4-draw (analysis/catalog_case/dan_on_v4.py:40). That design got FIX twice from reviewer a6dff673f9c5b1f09: both parents need --lap-pe (experiment.py:1585), and trial_1262's sigma_stage lacks config.yaml, data_stats.json and particle_tokenizer.json on CC (on lxplus; models already copied by site copy). Task 2, step 41(a): WORK read 497952/500000 files before (`lfs quota -p 20305284 /lustre/fswork`). Archive list: plan/debris_lists/jz_arch_fams_20261215.txt (28 families) plus plan/debris_lists/jz_arch_s4bft16_20261215.txt (16 s4bft, --keep plan/debris_lists/jz_s4bft_keep_20261215.txt), commit a66544e35, built by scratchpad 791708034371/jz_select.py. Re-check zz_smoke: it was kept only because D96 names it (plan/plan.yaml:3464), and D96 approves deleting it. The JZ checkout c8b4dcfd7 lacks the keep file (`site run jeanzay FA -- git log -1`): site copy it to SCRATCH /lustre/fsn1/projects/rech/itg/ulm49ia. Submit archive_runs.sh under item jz_archive_store with --allow-jeanzay, slurm output on SCRATCH via --hdr=--output and --hdr=--error, dest @STORE@/runs_archive (as FA-jeanzay-938d7733). The per-top-level-dir file count of WORK outside the checkout is not built (not checked), and the quota after is to be read with `lfs quota -p 20305284 /lustre/fswork`. Steps 41(b) and 41(c) are done: commits cac825a8c, 37e737dc9, b94c5ddd7.
  - running: none
  - files: plan/debris_lists/jz_*_20261215.txt, analysis/catalog_case/dan_on_v4.py, scripts/job_catalog_v3_short.sh, sweep/drive.py, sweep/drive_mark.py, sweep/run_trial.py, scratchpad 791708034371/jz_select.py
- last passed design (2026-12-15): Regenerate the PP4 zero-shot reads of both models in the held dan_on_v4 PP4 figures at trunk, so the figures and their caption numbers come from reads made with the Laplacian PE basis each network trained with: Daniel's pretrained model (runs/llmcmp_c_qperp/trial_1860/sigma_stage; its reads SCRATCH/zz_v4_short_dan_c_best are gone on CC) and ours (catalog_v4 trial_1262 at 68224 steps, sigma stage; its PP4 reads of 2026-11-04 predate 3a5ebbffe). A re-read of FA-ccin2p3-561a1ca4 (catalog_case step 3, design passed 2026-11-30T02:23) and of our model's PP4 read, PP4 only. REREAD=FA-ccin2p3-561a1ca4
- latest finding (2026-12-16): 2026-12-16 dan_on_v4 PP4 redraw (coordinator's low-res check): our arm renamed 'pretrained on Sec. 5.1 catalogue' (D690; Sec. 5.1 = The pretraining processes in ~/drafts/fm_amplitudes_2026-12-08/paper.toc); plot_style asinh ratio ticks now also a label's height apart on the panel (60 over 20 overlapped), tests/test_plot_style_hist.py::test_ratio_tick_labels_do_not_touch fails before, passes after (20 pass); commit 999ebe6f4, both figures redrawn at it, both captions check_caption OK.

## draft_rewrite: rewrite of the paper draft around the new story

- folder: analysis/catalog_v4/
- status: running
- question: Rewrite the draft (the 2026-11-10 zip) into the story of D365/D354: pretraining works (data saved at 1e-4), the optimizations behind it, the ladder and star arms as they are (figs 10/11 redrawn, text: any pretraining, even unrelated, helps), the KIT NLO and hard-region benchmarks replacing the divergence section; the rest cut.
- his words:
  - "This means updating the draft, cutting a ton of stuff, and having a clear story." (2026-11-10T02:08, D365)
  - "1. Yes, they stay completely untouched." (2026-11-13T03:05, D445)
  - "1. stays as it is right now." (2026-11-15T17:24, D458)
  - "I believe the answer to this should be obvious, the range should be set to the largest of the two, why would you pick one over the other?" (2026-11-16T20:31, D462)
  - "Also we drop the heatmap for now, I think it adds nothing new." (2026-11-16T21:18, D464)
  - "1. mark it as something to maybe do later, not now." (2026-11-17T04:35, D471)
  - "4. If possible yes" (2026-12-01T20:03, D717)
  - "Dont care about the rest now" (2026-12-02T01:38, D731)
  - "I see, I believe that for the sigma driven plot and the fraction of different samplings, both delta and MSE plots should go in, they measure different things and there is no obvious answer, clearly they help with outliers and hard regions, and that is shown in the MSE, while there is no clear benefit in the deltas for the sigma sampling, and the sampling fraction is slightly worse, but this makes sense, both go in then." (2026-12-14T16:54, D938)
  - "3. I'm not really sure what's the question, I said for some we put both, we change the others, with the necessary text changes" (2026-12-14T17:34, D941)
  - "2. Just leave it like that" (2026-12-14T20:03, D948)
- decisions: D365, D445, D458, D462, D464, D471, D717, D731, D938, D941, D948, D882, D881
- next steps:
  - [3] Het loss vs MSE (Fig. 9, removed from the draft by Joaquin 2026-11-13): come back to it. The het network leaves ~1-11% of 2->2 test events unfitted with large sigma (median |Delta| better 118/146, MSE worse on most 2->2); evaluation checked, no bug; training precision not checked (waits on 2027-01-05: deferred by the 2026-11-17 decision 'mark it as something to maybe do later, not now'; kept in every status overview)
- questions to Joaquin: none
- questions closed (2026-12-18):
  - (asked 2026-11-26) whether the lab closed ssh on the relay lpnclaude03 on purpose, and another address to reach Jean Zay. Moot: Jean Zay answers through the relay; `site run jeanzay FA -- hostname` returned jean-zay2 and `lfs quota` read on 2026-12-18. It was also unrelated to this study.
- checks: design reviewed 2026-11-17: PASS (the last passed design below)
- last hand-off (2026-12-14): 2026-12-14: D938 applied in draft ~/drafts/fm_amplitudes_2026-12-08 (commits 246eabf, eaeb66f, 1ec22f3, ecac76a; 98 pages, only the 2 pre-existing errors from paper.tex:19): fig:genmix on page 22 and fig:steer on page 24 carry the MSE row above the median row with one arm set (FA cac65f621, 02032a83e), captions say what each row measures, the f=1 pole claim scoped to the MSE row (ecac76a). The six median draft figures fixed after two cold reads (FA 34bfaa507, 5baae6556; replay tests in tests/test_plot_style_hist.py). Pairs and captions for the figures still asked (draft Figs 18, 20, 21, 22) are in scratchpad medpairs/ with `python3 tools/check_caption.py` OK at 5baae6556; text medpairs/text_for_joaquin.txt, whose question still lists 14 and 16 (D938 settled them, not checked against his newer words). Fig 23 stays MSE: 161 cells missing in its median version and overall() at analysis/transfer/rung_focus.py ranks only complete curves (commit 34bfaa507 hand-back). Not done: KIT fixed ratio ranges (tools/kit_paper_figs.py:264, tools/kit_vs_mlp.py:326); page-fit flags on fig:target_zgggg, target, inputs, rung_focus, finale_synth, not checked; tests/test_figure_setup.py::test_vbeta_caption_refused failing, not checked; muon cold-read points left out by the narrowing (ratio labels taller than panels, outer truth bins at the spines, split scatter legend, y label at the image edge), not checked.
  - running: none
  - files: plot_style.py; analysis/catalog_v4/paper_sec3_figs.py; analysis/catalog_v4/kshot_level.py; analysis/divergences/plot_steering.py; analysis/divergences/plot_genmix_sweep.py; ~/drafts/fm_amplitudes_2026-12-08/paper.tex; scratchpad medpairs/ and d938/
- last passed design (2026-11-17): Fig. 15 (fig:ft, Muon against AdamW pretraining fine-tuned at small D_train) on held-out probes with low error and a large Muon/AdamW zero-shot separation (Joaquin 2026-11-17: 'just get some processes with relatively good performance, but with also good separation between muon and adam'): does the Muon pretraining's fine-tune stay below the AdamW one's at every D_train, and do both fall with D_train? Feeds the figure and the Sec. 4 optimizer sentence.
- latest finding (2026-12-15): 2026-12-15: draft ~/drafts/fm_amplitudes_2026-12-08 36b9229 (100 pp, 0 errors, no overfull vbox): stray group after \widerow at paper.tex l.19 (present since Joaquin's upload 12a7195) removed, ending the 2 build errors, the '1' above the title and the TOC overrun into the footer (TOC now ends on p2, pages from p2 on shift +1); Fig. loops_vbu [H]->[tbp], caption off the page number (p48). Fig. 32 caption checked at 150 dpi: no defect. Last full PDF sent to Joaquin: draft_1208_ratio_asinh.pdf at b6c805f (2026-12-08T14:06).

## extrap_explain: what the model does when it extrapolates: mimicking the closest process? thresholds (q q~ vs g g -> t t~ H), extra legs, closest process, explainability

- folder: analysis/extrap_explain/
- status: running
- question: When the network predicts a process it never trained on, what does it do with the kinematic distributions (D632): does it copy a close trained process (e.g. q q~ -> t t~ H trained, g g -> t t~ H predicted, or the reverse: their threshold behaviours differ, s-wave vs p-wave-like, so a copy gets the threshold wrong), does extra conditioning (quantum numbers, diagrams) change that, can it be fixed, what happens with extra legs (Z+ng, W+ng, the multi-Higgs and t t~ H families: storyline 4b), and which trained process does the network treat as closest (an established representation-similarity measure: CKA or nearest neighbours of the per-process mean embedding, attribution), and in general how it organises processes, classes and particles (explainable AI)?
- his words:
  - "We want to see what the model does when extrapolating, in particular look at what it does with the kinematic distributions, is it just mimicking a close example?" (2026-11-28T19:09, D632)
  - "4. Yes" (2026-12-09T12:02, D918)
- decisions: D632, D877, D918, D245
- next steps:
  - [2] Storyline 4b: the extrapolations of qn_embedding's 4a setups (each conditioning) to t t~ H and multi-H, with kinematic distributions, zero-shot and fine-tuned; the 'two camps' read on each: bulk accuracy and data saving (cross-section users) and the limits and low-data regime (pheno/KIT). (waits on 2026-12-18 the main session's cold read and send of the 58 storyline-4b figures (captions analysis/extrap_explain/captions/caps.json, check_caption OK 58/58 on 2026-12-17); the write-up's fine-tuned half waits on step 10)
  - [10] redesign step 9 with more of step 2's probes per family (19 + 19 in data/storyline4b.json families) so the resolution counted by targets is below 0.23 / 0.527; extra targets at D <= 100 with fewer trials (results.tex l.17151: median trial 1.2-1.3x best, below the 1.44 band); parts (b), (c) on the 5 drawn targets; Jean Zay free disk and inodes read and the ~58 GB in flight split by site; design review (waits on 2026-12-19 Jean Zay login reopened (IDRIS closed it for unpatched security flaws, no return date): 659 of 714 s4bft best trials' preds_test.npz are only there; CC's 55 already read into data/s4bft_m_ccin2p3.json)
- questions to Joaquin: none
- checks: design reviewed 2026-12-17: PASS (the last passed design below)
- last hand-off (2026-12-16): Owner a934e274493a8ea4a closed near the context limit (2026-12-16 01:30). - Step 8 stage B: B2 FA-ccin2p3-a80b32bd read nothing, 208/208 reads errored (finding 2026-12-16T00:10 on this entry: mimicB pools never audited; dc_ lhe reads resolved to the catalog's 1e5 train_lhe pool). Fixed: scripts/job_mimic_stageb_read.sh fails on any errored read (commit 1d9268cdf); mg5_pipeline_final.py lhe_pp_recipe keeps store_tag (commit 8703843bd, tests/test_store_tag.py). - In flight: 8 CC CPU audit shards of recipes/mimic_stageb_probes.yaml:train, FA-ccin2p3-05a66bb2 3f5cce7b 86179590 4018bec8 eec387f1 ec6db6db 22826f39 7cf29edf (step 8 waits on them). - Next for step 8: apply /tmp/claude-1000/s/791708034371/scratchpad/subset_pool_noborn.diff to tools/subset_pool.py (Born sidecar optional) with a born-less test; then one CC CPU job: `python tools/subset_pool.py --src recipes/mimic_stageb_dcsrc.yaml --dst recipes/mimic_stageb_dcprobes.yaml --name <dc_> --select random --seed 0` for the 8 dc_ probes (commit 0833bde3a) and `python tools/audit_pools.py recipes/mimic_stageb_dcprobes.yaml:train`; then `site submit ccin2p3 FA scripts/job_mimic_stageb_read.sh --interactive --item extrap_explain --est-gpu-hours 2 --disk-gb 1 --hdr=--time=02:00:00`; then B3 compute with --grow-factors and --grow-reads. - Step 10: detach s4bft_drive14_cc94, 14 drivers with DRIVE_SITE_MAX=ccin2p3=94 (commit c16dd2d7b, tests/test_drive_site_max.py) and --allow-jeanzay; Jean Zay quota-failed trials sit at retry in sweeps_local/s4bft_*/driver_state.json. - Step 2: unwaited 2026-12-16 (`python3 tools/plan.py show extrap_explain`: step_waits has no 2); to do per the previous hand-off (written 2026-12-15T01:31): rebuild the captions of the non-e+e- storyline4b figures with /tmp/claude-1000/-home-joaquin-work-FA/71602535-0955-42ad-a58f-23dc320798dc/scratchpad/cap/s4b7/mk.py (its e+e- text is the old 3 TeV one; the 24 per-energy figures have /tmp/claude-1000/s/791708034371/scratchpad/cap/caps_ee.json), list changes against /tmp/claude-1000/s/791708034371/scratchpad/prev_figs/, one sentence per figure, check_caption OK, hand back; then the docs/results.tex sec:extrap-copy write-up.
  - running: the 8 audit shards above; detach s4bft_drive14_cc94
  - files: scripts/job_mimic_stageb_read.sh; mg5_pipeline_final.py; tests/test_store_tag.py; sweep/drive.py; tests/test_drive_site_max.py; recipes/mimic_stageb_dcsrc.yaml; recipes/mimic_stageb_dcprobes.yaml; scratchpad subset_pool_noborn.diff, s4bft_*.sh
- last passed design (2026-12-17): Step 8 stage B (D890, Joaquin 2026-12-08 'go ahead' to generating more events for a subset of held-out processes to sharpen the closeness measure of D877), revised on the four FIX points of design-reviewer a284268665bec0f5e: with each probe and every one of its candidates grown to the events stage A's fit says the probe needs, is the truth's closest pretraining process resolved (the same in both disjoint halves, gap to the runner-up above the half-to-half spread), and what then is the copy outcome (single closest where resolved; D918's sets beside)?
- latest finding (2026-12-17): 2026-12-17: step 8 stage B copy outcome (mimic_measure.py stageb_copy @348deaf6b, data/mimic_stageb_copy.json, figs/mimic_stageb_copy). Networks settled: stage A's _rw reads = runs/catcase_v4_{qn,pid}_fullT/trial_1333 (lgatr_slim 8/16, read on JZ, interp_read.json @110f22da1); B2, B3 and the control read runs/catcase_v4_{qn,pid}_large_s42 (lgatr_slim_large 52/104, sweep_config_catcase_v4_*_large.yaml), so the design's 'stage A's parents' for B2 was wrong; the matched control (compute at stored events on the large_s42 reads, FA-ccin2p3-9dfa8aae a9035f28 8dc7bff0 4cb66b67 8d5c59cf bceab31a) has the same truth side as stage A on all 368 (to 1e-15) and resolves 44 of 158. On the 59 probes resolved with more events: P_pred = P_true on 40 (quantum numbers) and 42 (PDG ids) of 59, against 41 and ...

## fg_preproc: Suprio's F_g target preprocessing: why some held-out processes (d d~ -> ZZZ) do poorly

- folder: analysis/fg_preproc/
- status: running
- question: Suprio's F_g divides |M|^2 by a sum over unitary-gauge tree diagrams of couplings^2 x propagator denominators (tools/target_fg.py in supriodubey/FM_Amp_branch_c); it does well on most processes but poorly on some held-out ones such as d d~ -> ZZZ in Daniel's held-out set. Why? In particular, is the supervisor's reading right that the residual target ln(|M|^2/F_g) is mostly the interference between diagrams, which is harder for some processes?
- his words:
  - "Here is the latest addition to the preprocessing, from suprio. It does quite well apparently in most cases, though in a few cases with for example ZZZ in daniel's heldout it did poorly. Could you look into this preprocessing, and look into why that might be the case?" (2026-12-08T16:28, D910)
  - "1. Not yet" (2026-12-08T17:40, D912)
  - "5. We can't have a preprocessing that doesn't work for loop induced, adapt it to everything. Suprio also sent the attached pdf after we talked" (2026-12-09T12:02, D919)
  - "1. (a)" (2026-12-14T17:53, D944)
  - "Okay, so for ZZZ we have absolutely no reason to run anything, I don't understand why you kept insisting on it." (2026-12-14T20:03, D947)
- decisions: D910, D912, D919, D944, D947
- next steps:
  - [2] Finish the 4 Daniel-pool searches: all 14 failed fgft_full_danqn_dc_* trials ran on lxplus with Daniel's parent runs/catcase_dan_qn_large_s42/sigma_stage (copied CC->lxplus 2026-12-15 by mechanical-worker a48342030d05b418a, sigma_stage only); read their logs (E34131 FA-lxplus-3f0240e5, E34386, E34388, E34409; lxplus unreachable at handoff), fix (likely the incomplete parent copy), rerun with sweep/drive.py --retry-failed 'fgft_full_danqn_dc' (same 4 configs, --sites ccin2p3 lxplus); then rerun the 4 picks at seeds 42-44 (analysis/fg_preproc/ft_rerun.py), read them (ft_read.py fetch, collect, analyse) and hand back fgft_catalogue_daniel_pools_m (waits on 2026-12-18 lxplus reachable again (site run lxplus FA -- hostname; connection closed 2026-12-17 18:15))
- questions to Joaquin: none
- checks: design reviewed 2026-12-14: PASS (the last passed design below)
- last hand-off (2026-12-15): Preliminary one-seed fine-tune figures fixed and handed back (figs/fgft_{target,catalogue_our_pools}_best_{m,val}, ft_read.py @3317e6194, curves data/ft_curves_best.json from FA-ccin2p3-67fd5897); in all 14 best trials val mu-MSE flattens (rises <=14% after its min) while only the Gaussian NLL rises; checkpoint is on mu-MSE (heterosc_select mu_mse), so the NLL blow-up flags are a sigma rise (step 8). 3-seed floors read (FA-jeanzay-2e94b357, data/ft_read.json @d0d80b830): G_0 1.79 our pools (v4_udx_dxhu), 1.16 Daniel pools (dc_udx_wpvevex), both level vs 2.38. Main 3-seed read FA-jeanzay-3e0743e1 and FA-jeanzay-5acc1d67 PENDING (step 8 waits): then `python analysis/fg_preproc/ft_read.py collect ~/.local/share/ccorch/ccj_results/<run>.out`, apply blew_up to the reruns val_mse_curve (extend CURVES_SITE to rerun trials trial_904x), `analyse`, hand back the 3-seed figures at once. Step 4 done: loopflag read (finding 2026-12-15 step 4 read, figs/loopflag_levels @525c23ce4). Step 9 READY: correct results.tex hd_gg_zh_loop claims (l.292-294 m_g 12.1->6.36, m_R 4.19->0.35; l.484 low_g 12.06) from the fixed-order re-read, under step 4 passed design (a generator-bug fix: plan ask refused it as a question), % src: loopflag.py analyse @001575836; old values were the runs own end-of-run probe reads (pair_read.py fetch REMOTE), new are zero_shot_parent on the same parents, 2000 test events. Step 7: CC digest resubmitted FA-ccin2p3-c48e8a82 after site sync (E30196); then resume mechanical-worker a4b46d23356d2aaaf for the JZ copy, restamp, gate and the 4 dc4 searches.
  - running: FA-jeanzay-3e0743e1, FA-jeanzay-5acc1d67, FA-ccin2p3-c48e8a82
  - files: analysis/fg_preproc/ft_read.py; analysis/fg_preproc/loopflag.py; analysis/fg_preproc/data/ft_curves_best.json; analysis/fg_preproc/data/ft_read.json; analysis/fg_preproc/data/loopflag.json; tools/plot.py; docs/results.tex
- last passed design (2026-12-14): Joaquin 2026-12-14: 'compare how they fine tune on a few representative cases, F_g vs F_R and daniel's catalog vs our catalog with quantum numbers, that's the comparison that actually matters'; D944 '1. (a)': two separate comparisons. (i) Do pretrainings on our catalogue with the F_g target and with the F_R target, identical otherwise (they differ only in data.target_physics_fg), fine-tune differently on processes neither saw? (ii) Do pretrainings on Daniel's catalogue and on ours, both with the quantum-number embedding, identical otherwise, fine-tune differently on the same processes, beyond ...
- latest finding (2026-12-15): 2026-12-15: step 8 (carry the 13 TeV g g -> Z H re-read into sec:fg-pair) done. pair_read.refixed (aafacff35) puts loopflag.json's read in place of the pre-fix HD5 read for pair_read.analyse and fails.load. Every claim under both srcs was re-verified at aafacff35 (verify_claims 0 problems, e0723b500), so no other number of sec:fg-pair changes at its shown rounding. Redrawn: pair_fgpre_v4_m (loop-induced point m_R 4.19 -> 0.351, m_g 12.06 -> 6.357), pair_fgpre_v4_ratio_dg (held-out loop-induced 0.459 -> 1.258), fails_offset, fails_shape, fails_offset_pairs and fails_content (13 TeV ZH points); fails_parts and fails_spread unchanged (send_check --changes).

## ft_edge: why fine-tuning loses the pretraining's edge: the relative measure first, then the training trajectory and the weights

- folder: analysis/ft_edge/
- status: running
- question: Zero-shot matters as the fine-tune's starting point; why does a good pretraining not keep its edge through fine-tuning (D631)? First: is the loss of the edge an artefact of reading MSE(log|M|^2) (re-read the existing fine-tune-against-scratch cells in median |Delta|, per region, delta plots)? If the edge is really lost: what happens along the trajectory (validation and per-region error every few steps from step 0, the distance of the weights from the parent per layer, the update sizes, the loss landscape between parent and fine-tuned weights, the representations' drift (CKA per layer against the parent), the head's re-fit, the optimizer state, the learning-rate and warmup at the restart), with every explanation we can think of tested, not a few lr variations; and every result of this plan must hold for fine-tuning too.
- his words:
  - "if this is not it, and we really are not keeping the edge, then investigate the training trajectory, what the weights do across the training, really really look into anything and everything you can think of that can explain what's happening, don't run a few tests varying the lr, look at the results, say nothing and call it a day." (2026-11-28T19:09, D631)
- decisions: D631, D636
- next steps:
  - [2] Step 14 design: the width dose of the parent's target standardization on e+e- -> t t~ one loop (V/B) under D746, each width searched (step 13 design outcome (b); step 13 rerun SP/S 6.18 beyond 2.80 at SP's own best HPs, 3 seeds, data/step13r_read.json): widths between own (0.144) and the parent's (5.47), a step-13 search per width, control S trial 1915; design, review, submit (waits on until 2026-12-18T12:00 Jean Zay login works again (refused with Permission denied (publickey,...) since 2026-12-16 22:09; reported by the main session): then FTEDGE_STEP=14 python3 analysis/ft_edge/readout.py collect s14 jeanzay, collect s14 (CC's scratch trials), search_read.py --figs; readers at 264ab6b33)
- questions to Joaquin: none
- checks: design reviewed 2026-12-15: PASS (the last passed design below)
- last hand-off (2026-12-15): Step-2 group set (main session's narrowing): 16 figures analysis/ft_edge/figs/ft_edge_s2_{edge,path,weights,hps}_{arms,traj}_{bbx_zz,ee_ttbar_nlo}.png; fixes committed today in analysis/ft_edge/step2_read.py: blow-up row of >3 seeds inside its slot and points kept below it @e27afe92b/f4eff7bfa range, k_warm of an arm drawn @9e8e29d3c, distance axis relabelled to the quadrature sum it plots @19be471e8, CKA panel 0-1.18 @7db73ab14, top-right label below legend @a16404f40, k_warm short of the label @f4eff7bfa, points above a lower-right label @de6a84c0e. Final redraw at de6a84c0e was in flight (detach ftedge_s2figs7); when it ends run `bash /tmp/claude-1000/s/791708034371/scratchpad/checkcaps.sh` (captions in /tmp/claude-1000/s/791708034371/scratchpad/cap2/<group>_<kind>_<target>.txt, all 16 printed OK at f4eff7bfa; the arms ones must be re-checked on the new pngs), look at each at low resolution, then hand the set to the main session. Step 3: step 9 repeat read (finding 2026-12-15); FTEDGE_STEP=6 step2_read.py --figs (detach ftedge_s2figs5_s6read3) was in flight to list FA-jeanzay-529b15ea apart; then commit data/step6_read.json and redraw s9osh figures. Step 5: cells set s13r @e27afe92b/7c98909c6 (data/step13r_runs.json = step 11's S + step 13's SP); reread CPU job FA-ccin2p3-eefa2692 (plan wait step 5) and traj CPU job 7372 (`FTEDGE_STEP=13r python3 analysis/ft_edge/readout.py traj` reads it); when both end: `FTEDGE_STEP=13r python3 analysis/ft_edge/readout.py collect s13r`, then `FTEDGE_STEP=13r python3 analysis/ft_edge/step2_read.py --figs` (pairs SP/S, path group figure s13r_path).
  - running: detach ftedge_s2figs7, detach ftedge_s2figs5_s6read3, FA-ccin2p3-eefa2692, CC CPU job 7372 (traj s13r)
  - files: analysis/ft_edge/step2_read.py, analysis/ft_edge/cells.py, analysis/ft_edge/data/step13r_runs.json, analysis/ft_edge/data/cells.json, analysis/ft_edge/data/step6_read.json (uncommitted), tests/test_ft_edge_step2_read.py, /tmp/claude-1000/s/791708034371/scratchpad/cap2/, /tmp/claude-1000/s/791708034371/scratchpad/checkcaps.sh
- last passed design (2026-12-15): Step 14 (D631 'really really look into anything and everything you can think of that can explain what's happening'). On e+e- -> t t~ one loop (V/B) the parent's pooled target standardization that fine-tunes must use (mu 0.220, sigma 5.474, 37.5x the target's own spread 0.1459) costs a random init 6.18x at its own searched best (step 13 rerun, 3 seeds). Is the cost the width of the standardized target (the network fitting y with spread 0.027 instead of 1), and at which width does it vanish? A width dose at the target's own mean: sigma 0.361, 0.894, 2.21 (geometric steps between own 0.146 and th ...
- latest finding (2026-12-15): 2026-12-15 step 13 rerun read (FTEDGE_STEP=13r: readout.py collect s13r from reread job FA-ccin2p3-eefa2692, 6 of 6 runs with predictions; step2_read.py, data/step13r_read.json @2572b8f48). e+e- -> t t~ one loop (V/B), test median |ln| 3-seed gmeans at the best checkpoint: SP (the parent's target standardization, mu 0.220 sigma 5.474) at its own search's pick trial 1099 (batch 290, lr 2.83e-3), runs FA-ccin2p3-d0a8f9ba/7dcd969d/f7da7073 (trials 10550-10552): 5.53e-5 (seeds 6.36e-5, 3.09e-5, 8.63e-5; spread 2.80) against S at trial 1915's HPs (step 11) 8.95e-6 (spread 1.05). SP/S 6.18 beyond s 2.80; regions 3.56 (10% largest V/B), 6.32 (10% smallest y_min), 6.82 (50% smallest), 6.54 (rest), all beyond; MSE ratio 2.39. The search trial 1099's own single seed (2.97e-5, G_SP 3.53) sits at the ...

## kit_benchmark: the KIT hard phase-space benchmark and the fair NLO protocol (Bakar, Gudrun)

- folder: analysis/kit_benchmark/
- status: running
- his words:
  - "Basically all the extrapolation and divergencies study, which is the most incomprehensible section in the draft, gets superceded by what they are asking, with a clear procedure to follow and clear benchmarks." (2026-11-10T02:08, D363)
  - "we clearly haven't converged on something that does what we want, so no." (2026-11-12T00:17, D401)
  - "Why wouldn't we properly optimize those too?" (2026-11-12T18:30, D424)
  - "32 seems a bit too much, let's do 16 for now." (2026-11-12T19:02, D428)
  - "There are still things to solve before we do this" (2026-11-18T23:35, D493)
  - "But of course we need to be able to handle sign changes... what are you talking about?" (2026-11-26T12:36, D572)
  - "Okay, then let's give them the checkpoint and an easy way to run things so that they do it themselves" (2026-11-26T13:52, D573)
  - "No, no one loop fair comparison from kit for now" (2026-12-04T14:21, D790)
  - "I don't care about tt born" (2026-12-04T17:47, D806)
  - "Are they about the two loops? if no, then they don't" (2026-12-08T13:58, D889)
  - "I really don't understand what's complicated from what was asked, nothing goes public in the repo that leaks the two loop datasets numbers, end of discussion, what do you not understand?" (2026-12-08T16:10, D905)
  - "2. not for now" (2026-12-14T17:34, D940)
- decisions: D363, D401, D424, D428, D493, D572, D573, D790, D806, D786, D828, D889, D905, D893, D940
- next steps:
  - [25] Insert the drafted write-up of steps 26-33 (backups/kit_writeup_final/sec_kit_final.draft.txt, gitignored; notes-editor FIX applied 2026-12-07) into docs/results.tex after sec:kit-package as sec:kit-final, once Joaquin says KIT-benchmark-derived numbers may be committed to the public repo; before insertion: commit the rerun_final data/figures it cites, replace @<commit>, settle the 4 TODO claims (the 1.22/4.24 bar keys not in kit_zoom spread's output; soft_x R_range indexing; the 1.19 ratio; the y_cut numbers, which need tools/kit_mc_madgraph.py summary keyed by run), run verify_claims, then add sec:kit-final to done_when and close. Status 2026-12-18: the TODO claims, figures and data are done (all src @f600c3233, verify_claims NO PROBLEMS 2026-12-15; no scoring tool changed since); D889 released the public-repo condition; only the 44.7 TeV clause and the branch sentence after it (draft line ~196, marked PENDING) remain, and they read the answer. (ready: the 44.7 TeV clause reads 'worse', per the question closed 2026-12-18 below)
  - [30] Two-loop leak part 2: dry run of git filter-repo in a scratch clone removing the offending text and every scan hit, commit map, inventory and mapping tool (with test) for every reference to a rewritten SHA (runs.db, plan.yaml, results.tex src lines, analysis json commit fields, sweep configs, recipes, worktrees, retired branches, main, site checkouts), verify tree, test suite, references; plan incl. running-job safety; GitHub Support purge request draft; no push; part 3 waits on Joaquin's confirm (waits on D952 hold in force (2026-12-14T17:34, "2. not for now", covers kit_twoloop_data:git_history_rewrite): part 2 (dry run, verify, purge draft) done; part 3, the real rewrite, held until D952 is released)
- questions to Joaquin: none
- questions closed (2026-12-18):
  - (asked 2026-12-15) whether the write-up calls L-GATr slim on V/B - U with hard points worse than the earlier LLoCa network with the Maitre factor at sqrt s = 44.7 TeV (ratio 3.56) rather than level. Not his call: our own stated rule (two networks are level when their ratio stays inside the seed spread of the u u~ g networks) with the spread re-measured after the seed-reading bug fix (3.35, not 4.24) gives 'worse, just outside the seed spread' at 44.7 TeV and about 400 times better at threshold; a bug fix and a claim narrowed to its data are applied, not asked (CLAUDE.md). The log and `site decisions --project FA` hold no words of his on the level rule. The question as asked: you asked on 2026-12-04 "We can investigate that, but first we need to rerun the kit tests with our final setup instead of maitre, to make sure we are still doing good there". On the one-loop e+e- -> t t~ virtual with the hard training points added, L-GATr slim on V/B - U has a median |ln(|V|_pred/|V|_true)| of 1.59e-3 at sqrt s = 44.7 TeV against 4.45e-4 for the earlier LLoCa network with the Maitre asymptotic factor, a factor 3.56 worse, while at threshold (beta = 1.3e-4) it is 5.9e-7 against 2.3e-4, about 400 times better. We call two networks level when their ratio stays inside the spread of three repeated seeds of the u u~ g networks. That spread was re-measured after a fix to how repeated seeds are read (their median, not the first run): the widest deepest-bin spread is now a factor 3.35, not 4.24. Under 4.24 the 44.7 TeV point read as level with the earlier network; under 3.35 it is just outside, i.e. worse. Should the write-up say that with hard points V/B - U is worse than the earlier network at the highest energy (factor 3.56 against a seed spread of 3.35) and better at threshold, rather than level?
- checks: none recorded
- notes: hand-off, design and findings with their numbers: backups/studies_kit.txt (gitignored, KIT values)

## kit_twoloop_data: KIT two-loop datasets: sanity checks and how they look

- folder: analysis/kit_twoloop/
- status: running (2026-12-18: the 57 step-34 reruns COMPLETED on CC; collect CPU job FA-ccin2p3-eb464452 reads them into backups/.../fixed_batch_10.jsonl; reader extended: scratch_read.batch_cells takes ftTb/ftTU2srch/ftTLLU2srch and the D920 arm K, fixed_batch_read.py step34)
- his words:
  - "Can you look into the 2 loop data? Make sure it makes sense, show me how it looks like, etc?" (2026-12-04T11:59, D783)
  - "We can investigate that, but first we need to rerun the kit tests with our final setup instead of maitre, to make sure we are still doing good there" (2026-12-04T13:27, D796)
  - "Keep them separated." (2026-12-04T15:41, D797)
  - "Yes, as long as they are not in any way made public, they can go to the clusters." (2026-12-04T18:44, D810)
  - "Yes, that does make sense, chose the datasets in a similar well motivated way as for the 1 loop study, that makes sense for the data that we have at 2 loops" (2026-12-04T18:51, D812)
  - "3. Yes, just leave it out from now on" (2026-12-05T00:33, D827)
  - "all of them" (2026-12-08T16:15, D906)
  - "It's fine to keep the set the same if all data is used" (2026-12-08T17:40, D911)
  - "7. Search then" (2026-12-09T12:22, D920)
  - "6. I'm not sure which runs you are talking about, but probably the answer is not to retrain them for now, I don't understand what you mean by retrain exactly" (2026-12-14T17:34, D943)
- decisions: D783, D796, D797, D810, D812, D814, D827, D906, D911, D920, D943, D904, D909, D940
- next steps:
  - [9] When the cleanup worker reports the Jean Zay WORK file count down: tell Joaquin in one message (count before/after, what was freed with its manifest) with the projects.toml one-line diff adding the Jean Zay disk_watch to maintain; then resume the owners waiting on it (loop_r step 13, preproc_settle step 32, kit_twoloop_data steps 5/8, kit_benchmark step 28) (ready)
  - [31] Archive the step-23 fixed-batch run dirs that sit on Jean Zay SCRATCH (FA_RUNS_ON_SCRATCH, symlinks in runs/) to STORE with scripts/archive_runs.sh under item jz_archive_store (main session), once scratch_read/transfer_read have collected them, and no later than 2026-12-30 (SCRATCH purges files unused for 30 days) (waits on 2026-12-28: archive the fixed-batch SCRATCH run dirs (collected 2026-12-13))
  - [34] Fixed-batch K/F/M reruns of the 10 searches never rerun (8 D920 U2srch, 2 ftTb): restore their archived families from Jean Zay STORE (CPU job FA-jeanzay-e6d91e13), then submit_fixed_batch.py --only, design review, site pick, submit (waits on FA-ccin2p3-9a66fdd8 FA-ccin2p3-b21eef6e FA-ccin2p3-f5fd4838 FA-ccin2p3-b2bab154 FA-ccin2p3-61945e65 FA-ccin2p3-333fbb34 FA-ccin2p3-c11239ce FA-ccin2p3-43f1367f FA-ccin2p3-fc072369 FA-ccin2p3-5bb53c20 FA-ccin2p3-8da8d869 FA-ccin2p3-3837d61b FA-ccin2p3-484098c9 FA-ccin2p3-e44d0d48 FA-ccin2p3-9cafb5c4 FA-ccin2p3-f6e2f4dc FA-ccin2p3-55017467 FA-ccin2p3-564d5aa9 FA-ccin2p3-3774192a FA-ccin2p3-686df6b8 FA-ccin2p3-801b9e7f FA-ccin2p3-0670916b FA-ccin2p3-6ffd7c12 FA-ccin2p3-a259d11e FA-ccin2p3-ac851ac2 FA-ccin2p3-4f604139 FA-ccin2p3-5bd6b13f FA-ccin2p3-6d2cef1f FA-ccin2p3-6c98367a FA-ccin2p3-fcd4b6cf FA-ccin2p3-a042de47 FA-ccin2p3-e2c9c0db FA-ccin2p3-8af9b160 FA-ccin2p3-a566cf01 FA-ccin2p3-c8a7db5f FA-ccin2p3-8df79b05 FA-ccin2p3-76d26115 FA-ccin2p3-fdd33e9c FA-ccin2p3-b4003d3b FA-ccin2p3-686a5f29 FA-ccin2p3-d5d33702 FA-ccin2p3-84407ffa)
  - [35] ftTb read (design 2026-12-15T00:53 read 2): the 15 fixed-batch runs of ho2_ftTb_uugg_n3162/n10000 on CC; at D_train 10000 ftTb K and F against ho2_ftT_uugg and ho2_scr_uugg by the seed-range rule, at 3162 numbers only (waits on FA-ccin2p3-0c18d0c4 FA-ccin2p3-7dcaca5b FA-ccin2p3-8cbaefc7 FA-ccin2p3-0ef43d8f FA-ccin2p3-2a3270b6 FA-ccin2p3-adcfa7cc FA-ccin2p3-4c3fff82 FA-ccin2p3-8164ca2c FA-ccin2p3-ff0d628d FA-ccin2p3-bea81733 FA-ccin2p3-1cd33a81 FA-ccin2p3-45a3a140 FA-ccin2p3-2219335b FA-ccin2p3-1d3b02f0 FA-ccin2p3-54d74152)
  - [36] Move the two-loop results and transfer figures to the fixed batch (D904; questions closed below), every search included once the step-34 reruns are read; the report states, as a finding, the cells where the fixed batch is worse than the search's own batch beyond the seed spread (waits on the step-34 read of the 57 COMPLETED reruns)
- questions to Joaquin: none
- questions closed (2026-12-18):
  - (asked 2026-12-15 twice, the same question) whether the two-loop results and transfer figures move to the fixed batch although it reads worse than each search's own batch beyond the seed spread in 20 of 61 two-loop cells (about 6 by chance) and 63 of 186 one-loop cells (about 14). Settled by his words: "Maybe we run with a fixed batch size, and the lr found, and we settle it like that, to be consistent." (2026-12-08T16:10, D904) and, asked again, "9. Didn't I already say what to do with the batch size??" (2026-12-14T10:54; recorded by this study's 2026-12-15 design as restating D904; the question it answered was not found in the old session's transcript). So results and figures move to the fixed batch; the report states the cells where it reads worse, as a finding. Also asked in the 2026-12-18 09:32 list (item 3) with no new fact; not asked again.
  - (asked 2026-12-15) a go for the 57 fixed-batch reruns of the 10 never-rerun searches on Jean Zay above 10 GPU-h. Moot: they ran on CC under D955 ("just run everything on the other sites") and COMPLETED (status above, 2026-12-18).
  - (record of the first copy, as asked) Scope: which batch the two-loop results and transfer figures show. After the fixed-batch reruns we (not Joaquin) called the fixed batch 'not adopted' (worse beyond seed spread in 20 of 61 two-loop cells, chance 6; 63 of 186 one-loop, chance 14). Move results and figures to the fixed batch anyway, as D904 says, or keep the searched batch? No GPU needed.
- checks: none recorded
- notes: hand-off, design and findings with their numbers: backups/studies_kit.txt (gitignored, KIT values)

## loop_r: An R-like target for one-loop amplitudes

- folder: analysis/loop_r/
- status: running
- question: Which universal one-loop structure survives in V/B (soft/collinear I-operator logs, massive Coulomb 1/beta, Sudakov logs), and does dividing it out of V/B, a la R, beat plain V/B on the bulk and in the limits?
- his words:
  - "2. You just said you were actively changing K, so what sense does it make to decide now to drop it or search." (2026-12-05T14:34, D838)
  - "4. the preprocessing is V/B-U now, not V/B" (2026-12-14T17:53, D946)
- decisions: D805, D824, D838, D860, D946
- next steps:
  - [10] Catalog extension (D828) on the target that worked: T = V/B - U (U = double logs; Coulomb + Sudakov with heavy finals; soft x0 0.7, forward) on the catalog's one-loop pools where U is non-zero, against plain V/B at the catalog's HPs, read on med|ln(V_pred/V_true)| per process and region; released by D946 (Joaquin 2026-12-14T17:53: "4. the preprocessing is V/B-U now, not V/B") (waits on FA-ccin2p3-db8db028 FA-ccin2p3-7abf3178)
  - [15] Rebuild the memmap V/B path in a worktree with the exact val/test truth made bitwise the in-memory one (compare data_mmap's exact = a/(1/K) + O against experiment's all_amp_exact for V/B, V/(BK), V/B - U on the parity recipe, locally where pools allow, then the CC parity job m10_parity.sh); repo-reviewer, merge, parity; step 10's catalogue pair (memmap only: 131.9M events) waits on it (waits on FA-ccin2p3-db8db028 FA-ccin2p3-7abf3178)
- questions to Joaquin: none
- checks: design reviewed 2026-12-17: PASS (the last passed design below)
- last hand-off (2026-12-16): Owner a93136a81679ff3ba closed at ~300k, 2026-12-16. Step 9 DONE, dropped: matched_step9.json @4f8eaf362, fine-tuned V/B-U vs V/B x -0.580 SE 0.098, scratch -0.484 SE 0.056, gain unchanged -0.095 SE 0.116; figures analysis/loop_r/figs/m9_*; no docs/results.tex write-up yet (not done). Step 15: loopr_mmap_vb2 merged 4465dbffa, loopr_catread merged 6eff3ab80 (repo-reviewer a6b05a7be34fb9e89 PASS); parity FA-ccin2p3-7dc3b8e8 @e792b330e: V/B-U and V/(BK) identical memmap vs memory, fails only in tests/test_memmap_data.py _stubbed_train_pools where datagen.ensure_dataset require_cache (datagen.py:605-609) raises for a moved train pool before the stub is read; event E34074 open. Step 10: data ready (FA-ccin2p3-43d95156), cat_read.py on trial_1333 passed (FA-ccin2p3-da8e07a1); next: record design rev 2 from worktrees/loopr_catread/analysis/loop_r/data_design_step10_rev2/ and review it; the pair does not wait on the parity (D928).
  - running: none; E34074 open
  - files: analysis/loop_r/matched.py, analysis/loop_r/cat_read.py, analysis/loop_r/chunks_check/m10_parity.sh, tests/test_memmap_data.py, datagen.py, data_mmap.py, analysis/loop_r/data/matched_step9.json, worktrees/loopr_catread/analysis/loop_r/data_design_step10_rev2/
- last passed design (2026-12-17): Step 10 rev 3 (re-recorded 2026-12-17) (plan loop_r step 10; D828's catalogue extension on the target in force, D946 'the preprocessing is V/B-U now, not V/B'; read as the full catalogue pretraining pair): in one full catalog_v4 pretraining (recipes/catalog_v4_train.yaml, 1153 pools, trees on R), does training its one-loop pools on V/B - U (U = loop_factor.py double logs sum <T_I.T_J>/B ln^2(s_hat/|s_IJ|)/2, from colour-correlated Borns where the Born has several colour structures, plus Coulomb and Sudakov with heavy finals; forward on, soft x0 0.7, as every V/B - U run) beat the same pretrain ...
- latest finding (2026-12-17): 2026-12-17 (owner ae626a675806563fe). Parity FA-ccin2p3-9d94cd0a @2cf7b8213: vb, vbsu, vbk pass every memmap-vs-memory section incl. stubbed pools; fail only at the fine-tune section's setup (data-only parent has no checkpoint, experiment.py:465); test fix 381de48c6; rerun after the pair ends (the stub section renames shared train pools). Design rev 3 re-recorded (24 h window) and passed again. Step 10 pair submitted on CC @582d5558bc: V/B FA-ccin2p3-db8db028 (trial_1333_rerun_m10vb), V/B - U FA-ccin2p3-7abf3178 (trial_1333_rerun_m10vbsu), --time 10:00:00, 12 GPU-h declared; site pick: first start ~44.6 h. E35425, E35493, E35631 acked.

## loop_transfer_uudd: one-loop u u~ -> d d~ (box) as the target, pretrained on cheaper one-loop e+e- -> d d~ and e+e- -> Z Z; also the corrected tree -> one-loop figure

- folder: analysis/loop_transfer_uudd/
- status: running
- question: Does pretraining on cheaper one-loop processes with a vertex correction on each side (e+e- -> d d~, e+e- -> Z Z) and on tree level lower the data needed for the expensive one-loop u u~ -> d d~, which has a box (D628), against scratch and against tree-only pretraining, read in median |Delta|, delta plots and kinematic distributions (D613), at several D_train, HPs around the existing fine-tune working point, several seeds (D633)? Includes the storyline's 2a (the corrected Fig. 23: for fixed legs, 2->2 tree pretraining fine-tuned to one loop on e+e- -> d d~ and u u~ -> d d~) and 2b (tree + one-loop combined pretraining, fine-tuned on the more expensive one-loop process: 'Check, please!'), whose expected outcome is that targeted pretraining solves the actual problems.
- his words:
  - "For the one loop extrapolation they mention that the target should be uu to dd since it has a box diagram, and we want to see if pretraining on for example ee to dd, and ee to zz, which have a vertex on each side, gives us something, this is interesting since uu to dd is more expensive to generate as opposed to the others, so if there is something to transfer from the cheaper ones, that would be a nice result." (2026-11-28T19:09, D628)
  - "And are we waiting for anything from the loop results? I really don't care about the eta at window edge, no point of that being there." (2026-12-02T13:13, D736)
  - "Yes, send all those runs please" (2026-12-03T14:51, D761)
  - "Don't change the label, why would you do that, I didn't ask for that" (2026-12-04T11:13, D781)
  - "Do b) please" (2026-12-04T14:58, D791)
  - "Regenerated yes, and when we find the optimal learning rate on the flat samples we retrain only once, and that's it" (2026-12-04T15:48, D799)
  - "1. 3 seeds please" (2026-12-04T23:52, D818)
  - "Then it's obvious they are very poorly trained, with very bad HPs, I don't think there is a question, they meed optimizing" (2026-12-05T00:14, D820)
  - "1. Yes" (2026-12-05T14:34, D837)
  - "The small training sets." (2026-12-05T15:03, D840)
  - "The small training sets." (2026-12-05T15:03, D841)
  - "1. No. We need to understand why nothing is transfering here in this example, this is how we continue with that" (2026-12-06T02:43, D844)
  - "Run but with low priority" (2026-12-08T13:58, D886)
  - "8. There is no reason to rerun the old runs just to shuffle the data, they are their own shuffle, please think about what you are asking" (2026-12-09T12:22, D921)
- decisions: D628, D736, D761, D781, D791, D799, D818, D820, D837, D840, D841, D844, D886, D921
- next steps:
  - [34] Step 35 (D844 'We need to understand why nothing is transfering here in this example'): ft_edge's decomposition of the fine-tune path on one-loop u u~ -> d d~ g, parent ltu_pre_vb_L22, D_train 10^2 and 10^3, six arms (S, F, SP, N@S, F@S, S@F) x seeds 42-44, each with the per-checkpoint trajectory read (analysis/loop_transfer_uudd/submit_edge.py @718f5dcd3); read which part of the path or the parent's weights decides that nothing transfers (waits on 2026-12-18 Jean Zay reachable again (down since 2026-12-17 10:10, its connection closes after the login banner): then the collect and trajectory read of the D_train 10^3 F@S seed-44 rerun (edge_runs.json, trial_0242), read, figs)
- questions to Joaquin: none
- checks: design reviewed 2026-12-16: PASS (the last passed design below)
- last hand-off (2026-12-17): Written 2026-12-17 (owner a78f70cd772e3b0f8). Step 35 (D844, ft_edge's six-arm decomposition on one-loop u u~ -> d d~ g, parent ltu_pre_vb_L22, D_train 10^2/10^3, seeds 42-44): all 36 cells have a finished run (data/edge_runs.json, last record per (k, arm, seed)); 35 collected and read, the 36th (d6 FatS s44 = FA-jeanzay-704d585f, runs/ltumk_edge_ft_uubar_ddbarg_qcdborn_nlo_d6/trial_0242, COMPLETED 12-17 02:12, E35628 acked) not collected: Jean Zay unreachable since 12-17 10:10 (connection closes after the banner; CC via the same relay works). Reader analysis/loop_transfer_uudd/edge_read.py (commit 74f0e1be7): collect <site> (sigma_stage/preds_test.npz via transfer_read.REMOTE, into data/transfer_read_edge.npz, local, gitignored), traj <site> (trajectory.json -> data/edge_traj.json), read (-> data/edge_read.json: cells, pairs with the design's band rule, branch), figs (figs_uuddg/edge_path_val, edge_path_test via tools/plot.py; specs data/uuddg_specs/edge_path_*.json). Results so far (`edge_read.py read` at commit 4a8118492, data/edge_read.json; finding 2026-12-16): test med|ln(|V_pred|/|V_true|)| 3-seed medians 10^2 S 0.485 F 0.647 SP 0.608 N@S 0.609 F@S 0.538 S@F 0.490; 10^3 S 0.0742 F 0.0797 SP 0.0767 N@S 0.0845 S@F 0.0689. 10^2 pairs all within (W=F@S/N@S 0.883 band 1.345; P=N@S/S 1.257 band 1.485; H=F/F@S 1.203 band 1.307; F/S 1.336 band 1.485), in every region (collinear F/S 1.97 > 1.76 the one beyond) -> design branch (4) (data/edge_read.json pairs/branch, commit 4a8118492). Trajectory (data/edge_traj.json, commit 4a8118492): step-0 ridge refit val median parent trunk 0.743 vs random trunk 0.719 (10^3: 0.641 vs 0.650), constant 0.605 -> 'never in the parent'; F zero-shot 1.38, meets S at step ~103-143 (10^2) / ~130-275 (10^3) at the constant level with CKA vs parent b0-b5 0.87-1.00, b7 0.47-0.73, weights moved 2-9%; caveat: fresh weights (N@S step 0) already give CKA 0.92-0.98 in b0-b5 (0.47 b7). 10^3: P 1.139 (1.33) within; W and H wait on the s44 rerun (data/edge_read.json, commit 4a8118492; missing d6_FatS_s44). NEXT when Jean Zay answers (site list; site run jeanzay FA -- hostname): (a) site logs FA-jeanzay-704d585f -n 100000 (TRAJECTORY_DONE, preds_test saved, no Traceback); (b) .venv-cpu/bin/python analysis/loop_transfer_uudd/edge_read.py collect jeanzay, then traj jeanzay, read, figs (collect/traj re-read all JZ runs, about 6 login calls each); (c) apply the outcome at 10^3 (W, H, branch), plan finding; (d) look at both figures at low resolution (clean on 35 runs; the 10^3 F@S row and curve fill in), write captions, python3 tools/check_caption.py <png> '<caption>', hand them back with the result for Joaquin; legend entries: from scratch / fine-tuned / from scratch, parent's mu,sigma / fresh weights, parent's inputs and mu,sigma, scratch's lr / fine-tuned, scratch's lr, no layer decay / from scratch, fine-tune's lr; test figure: one seed / median of 3 seeds; (e) per branch (4): design the next step on the parent's data or inputs (what the 2->2 pools lack for the 2->3 one-loop target); (f) step-35 paragraph in docs/results.tex with % src / % claim lines.
  - running: none: FA-jeanzay-704d585f finished, not yet collected
  - files: analysis/loop_transfer_uudd/edge_read.py, analysis/loop_transfer_uudd/submit_edge.py, analysis/loop_transfer_uudd/data/edge_runs.json, analysis/loop_transfer_uudd/data/edge_read.json, analysis/loop_transfer_uudd/data/edge_traj.json, analysis/loop_transfer_uudd/data/transfer_read_edge.npz (local), analysis/loop_transfer_uudd/figs_uuddg/edge_path_val.png, analysis/loop_transfer_uudd/figs_uuddg/edge_path_test.png
- last passed design (2026-12-16): Repair of one cell of the step-35 design passed 2026-12-14T21:31 (unchanged below): D_train 10^3, F@S, seed 44. Its first run FA-jeanzay-0e0e46d6 sat 12.6 h 'launch failed requeued held' (Jean Zay WORK at its file quota), was cancelled and moved to CC; the CC interactive run FA-ccin2p3-5128c168 stopped at step 2720 of 8000 with no traceback (srun step FAILED at 8 min, sacct 49210). The other 35 runs of the batch are COMPLETED with TRAJECTORY_DONE and test preds collected (edge_read.py collect). Same config sweep_config_ltumk_edge_ft_uubar_ddbarg_qcdborn_nlo_d6.yaml @718f5dcd3, same HPs and see ...
- latest finding (2026-12-16): 2026-12-16 (owner a78f70cd772e3b0f8). Step 35 read, 35 of 36 runs (edge_read.py read/figs @b285fb936, data/edge_read.json, data/edge_traj.json; D_train 10^3 F@S seed 44 pending, its CC run FA-ccin2p3-5128c168 stopped at step 2720). All 35 COMPLETED with TRAJECTORY_DONE, no quota failure (logs). Test med|ln(|V_pred|/|V_true|)| 3-seed medians at 10^2: S 0.485, F 0.647, SP 0.608, N@S 0.609, F@S 0.538, S@F 0.490; at 10^3: S 0.0742, F 0.0797, SP 0.0767, N@S 0.0845, S@F 0.0689 (F@S 2 seeds). Reproducibility against the propsrch cells: S 0.517 / 0.0765, F 0.546 [0.539,0.678] / 0.0849 (uuddg_read.json), within their seed ranges. Pairs at 10^2 (ratio, band): W = F@S/N@S 0.883 (1.345) within, P = N@S/S 1.257 (1.485) within, SP/S 1.254 within, N@S/SP 1.003 within, H = F/F@S 1.203 (1.307) within, S@F/ ...

## qn_embedding: the quantum-number embedding: every number justified or removed, and shown worth it inside the SM against pIDs

- folder: analysis/qn_embedding/
- status: waiting on Joaquin (pick-rule question blocks the five one-entry-out reruns; checked 2026-12-18)
- question: For each entry of the particle encoding [Q, s, log10(m/sqrt(s-hat)), T3, B, L, colour rep., C2(R), generation] (sec:optrecap par. Particle encoding, Def. def:enc, Tab. tab:enc), which particles does it tell apart that no other entry does, given the preprocessing (does dividing by the coupling constants make the charge redundant? does the dimensionless mass column carry the top's three catalog masses?), and does removing it change the error (ablation, D630)? With the redundant entries removed, does the quantum-number embedding beat one-hot pIDs inside the Standard Model, where every particle is seen (training classes, held-out classes, interpolation on Daniel's split, extrapolation to more legs and loops, fine-tuning), at searched HPs with several seeds (D633)? Unseen particles only as BSM (SUSY-like), never by holding out an SM particle (D634).
- his words:
  - "They want the quantum numbers embedding very well explained, every number there should earn it's place, with a very clear reason as to why they are there, which particles they differentiate from each other, and if they don't do anything, then they go, keep in mind if any of the preprocessing we are doing, like for example dividing by the coupling constants, does that make charge irrelevant?" (2026-11-28T19:09, D630)
  - "5. Leave? but in any case, the comparison is mostly settled, I don't understand what exactly requires to keep working on this" (2026-12-14T17:34, D942)
  - "2. keep them" (2026-12-14T17:53, D945)
- decisions: D630, D942, D945
- next steps:
  - [2] Storyline 4a (interpolation upscale to many processes): with the best preprocessing and architecture (L-GATr-slim or LLoCa; not an LLM, the task is not autoregressive), compare (i) pIDs through an MLP, (ii) external-particle quantum-number vectors, (iii) Feynman diagrams through the same MLP, (iv) any other conditioning ('magic'), and an LLM result for reference (llm_compare's runs), on catalog_v4 and Daniel's interpolation split (shared with catalog_case), searched HPs around the working points, 3 seeds; 4b's extrapolations of the same setups (t t~ H, multi-H) with kinematic distributions go to extrap_explain. (closed 2026-12-18 at (i) against (ii): (iii) off by D709, (iv) not run by D942 "the comparison is mostly settled"; see questions closed)
  - [4] One-entry-out read, the charge Q removed (run FA-ccin2p3-e7769078, qnabl_v4_no_BL_no_Q_large_s42): its zero-shot catcase_read (scripts/job_catalog_v3_short.sh, REREAD=FA-ccin2p3-e7769078, design 2026-12-14 settings), then ablation_read.py read --set entries once every arm's read exists; verdict per group against the canonical-table arm (waits on Joaquin's answer to the 2026-12-16 pick-rule question: on 2026-12-18 CC's submit cap is free (0 running + 0 queued, 100 left), but site pick FA --jobs 5 --mem 40G --hours 21 still does not allot CC ('0 GPUs fit 40G/4cpu' now; SLURM wait estimate 110.4 h); Jean Zay reachable again on 2026-12-18 but refuses --hours 21, over its 20 h job limit, and run_fixed_hp has no mid-run resume; lxplus: 0 slots fit 40G (site pick 2026-12-18))
  - [5] One-entry-out read, the weak isospin T3 removed (run FA-ccin2p3-ea9615b9, qnabl_v4_no_BL_no_T3_large_s42): its zero-shot catcase_read (scripts/job_catalog_v3_short.sh, REREAD=FA-ccin2p3-ea9615b9, design 2026-12-14 settings), then ablation_read.py read --set entries once every arm's read exists; verdict per group against the canonical-table arm (waits on Joaquin's answer to the 2026-12-16 pick-rule question: on 2026-12-18 CC's submit cap is free (0 running + 0 queued, 100 left), but site pick FA --jobs 5 --mem 40G --hours 21 still does not allot CC ('0 GPUs fit 40G/4cpu' now; SLURM wait estimate 110.4 h); Jean Zay reachable again on 2026-12-18 but refuses --hours 21, over its 20 h job limit, and run_fixed_hp has no mid-run resume; lxplus: 0 slots fit 40G (site pick 2026-12-18))
  - [6] One-entry-out read, the colour representation removed (run FA-ccin2p3-77c46f67, qnabl_v4_no_BL_no_colour_large_s42): its zero-shot catcase_read (scripts/job_catalog_v3_short.sh, REREAD=FA-ccin2p3-77c46f67, design 2026-12-14 settings), then ablation_read.py read --set entries once every arm's read exists; verdict per group against the canonical-table arm (waits on Joaquin's answer to the 2026-12-16 pick-rule question: on 2026-12-18 CC's submit cap is free (0 running + 0 queued, 100 left), but site pick FA --jobs 5 --mem 40G --hours 21 still does not allot CC ('0 GPUs fit 40G/4cpu' now; SLURM wait estimate 110.4 h); Jean Zay reachable again on 2026-12-18 but refuses --hours 21, over its 20 h job limit, and run_fixed_hp has no mid-run resume; lxplus: 0 slots fit 40G (site pick 2026-12-18))
  - [7] One-entry-out read, the generation removed (run FA-ccin2p3-8d06f6d2, qnabl_v4_no_BL_no_gen_large_s42): its zero-shot catcase_read (scripts/job_catalog_v3_short.sh, REREAD=FA-ccin2p3-8d06f6d2, design 2026-12-14 settings), then ablation_read.py read --set entries once every arm's read exists; verdict per group against the canonical-table arm (waits on Joaquin's answer to the 2026-12-16 pick-rule question: on 2026-12-18 CC's submit cap is free (0 running + 0 queued, 100 left), but site pick FA --jobs 5 --mem 40G --hours 21 still does not allot CC ('0 GPUs fit 40G/4cpu' now; SLURM wait estimate 110.4 h); Jean Zay reachable again on 2026-12-18 but refuses --hours 21, over its 20 h job limit, and run_fixed_hp has no mid-run resume; lxplus: 0 slots fit 40G (site pick 2026-12-18))
  - [8] One-entry-out read, the mass columns (log10 mass, massless flag) removed (run FA-ccin2p3-34410182, qnabl_v4_no_BL_no_mass_large_s42): its zero-shot catcase_read (scripts/job_catalog_v3_short.sh, REREAD=FA-ccin2p3-34410182, design 2026-12-14 settings), then ablation_read.py read --set entries once every arm's read exists; verdict per group against the canonical-table arm (waits on Joaquin's answer to the 2026-12-16 pick-rule question: on 2026-12-18 CC's submit cap is free (0 running + 0 queued, 100 left), but site pick FA --jobs 5 --mem 40G --hours 21 still does not allot CC ('0 GPUs fit 40G/4cpu' now; SLURM wait estimate 110.4 h); Jean Zay reachable again on 2026-12-18 but refuses --hours 21, over its 20 h job limit, and run_fixed_hp has no mid-run resume; lxplus: 0 slots fit 40G (site pick 2026-12-18))
- questions to Joaquin:
  - (2026-12-16, rewritten 2026-12-18) Where may the five one-entry-out pretrainings run? Each retrains the catalog model with one entry of the particle encoding removed (the charge, the weak isospin, the colour representation, the generation, the mass columns), to see whether that entry earns its place (your 2026-11-28 words: "every number there should earn it's place"). Each needs 40 GB of memory (the five first attempts peaked at 40.0 GiB before CC's lockout killed them 17.5 h in) and about 20 h on a V100: 105 GPU-h in all. On 2026-12-18 `site pick` places them nowhere: CC has no GPU free right now that fits 40 GB, and the tool skips a site in that state although SLURM gives a queue estimate (110 h); Jean Zay refuses jobs over its 20 h limit, and the training cannot resume mid-run; lxplus has no slot that fits 40 GB. Two ways out: (a) change `site pick` so that a site whose GPUs can hold 40 GB and that gives a queue estimate is allotted the work (on today's estimate they would start on CC in about 110 h); (b) submit the five to CC as they are, against the pick. Which, if either? Why yours: the auto-mode permission check refused both actions to us on 2026-12-16, and only your explicit words allow them; plan/joaquin_log.txt, backups/joaquin_msgs.txt and `site decisions --project FA` (searched for pick, 40G, qn_embedding, one-entry-out) hold nothing that settles it.
- questions closed (2026-12-18):
  - (asked 2026-12-15) whether the interpolation comparison gets a fourth, 'any kind of magic' conditioning arm (100-200 GPU-h). Settled by his words "5. Leave? but in any case, the comparison is mostly settled, I don't understand what exactly requires to keep working on this" (2026-12-14T17:34, D942), which the question itself quoted: the comparison closes at pIDs against quantum numbers. The question as asked: (2026-12-15) Scope: whether the meeting's interpolation comparison gets a new 'any kind of magic' conditioning arm after your 2026-12-14 words on this entry. The 2026-11-27 notes ask to 'compare (i) PIDs through MLP, (ii) external-particle vectors, (iii) Feynman diagrams through same MLP, (iv) any kind of magic. Maybe compare to some kind of LLM result?'. Done: pIDs against quantum numbers (level within the seed spread on every group); the diagrams stay off by your 2026-12-01 decision (D709: 'We shouldn't use the diagram encoder anyway for this'); the LLM reference is the finished LLoCa-against-LLM comparison on Daniel's 1501-process catalogue. Left: a fourth conditioning of our own invention, at searched HPs with 3 seeds (about 21 GPU-h per pretraining at the large catalog_v4 cell, so of order 100-200 GPU-h with its short HP search). You wrote on 2026-12-14 'the comparison is mostly settled, I don't understand what exactly requires to keep working on this', and the meeting-plan item is on hold since 2026-12-04. Do you want such a fourth conditioning designed and run, or is the comparison closed at pIDs against quantum numbers?
- checks: design reviewed 2026-12-16: PASS (the last passed design below)
- last hand-off (2026-12-14): Figures done: fourth cold-read fixes @73748cebb, captions scratchpad cap_1..cap_6.txt. Part 3 done @57d785933. Part 2: one-entry-out design PASSED (`python3 tools/plan.py show qn_embedding`, configs @ced852eb9), not submitted (no run on the entry since FA-ccin2p3-991a3ef8). Next: site pick FA --jobs 5 --mem 40G --hours 21, then for arm in no_Q no_T3 no_colour no_gen no_mass: `site submit ccin2p3 FA scripts/job_seed_batch.sh --item qn_embedding --est-gpu-hours 21 --hdr=--time=40:00:00 --hdr=--mem=40G --note 'qn_embedding one-entry-out arm qnabl_v4_no_BL_<arm>_large, seed 42 (design passed 2026-12-14)' -- analysis/qn_embedding/chunks_qnabl_v4_no_BL_<arm>_large.txt`; free disk on CC sps not checked; plan run and plan wait; then catcase_read of each (REREAD=<run>); then `python analysis/qn_embedding/ablation_read.py read --set entries` (@62c6e48a3). Setup lines 5-8 flagged changed: re-read particle_ids.py:544-561, experiment.py:1009, scripts/job_catalog_v3_short.sh:585.
  - running: none
  - files: sweep/sweep_config_qnabl_v4_no_BL_no_*_large.yaml, analysis/qn_embedding/chunks_qnabl_v4_no_BL_no_*_large.txt, analysis/qn_embedding/ablation_read.py, plot_style.py, tools/plot.py, tests/test_plot_style_hist.py, experiment.py, particle_ids.py, tests/test_prop_ablation.py
- last passed design (2026-12-16): Resubmission, unchanged, of the passed 2026-12-14 one-entry-out design: the five pretrainings FA-ccin2p3-e7769078/-ea9615b9/-77c46f67/-8d06f6d2/-34410182 died 17.5 h in at CC's project-dir lockout (PermissionError writing runs/<run>/train_steps.tmp.npz; sacct Elapsed 17:26-17:32), same chunk files and configs @ced852eb9, same site. Does each entry of the canonical particle encoding (D630's table: Q, spin, mass, T3, colour representation R_c, generation n_g; B, L and the four all-zero columns already removed, ablation finding 2026-12-14) earn its place (Joaquin 2026-11-28: 'every number there s ...
- latest finding (2026-12-16): 2026-12-16: resubmission of the five one-entry-out pretrainings (D954/D955) has no site: site pick FA --jobs 5 --mem 40G --hours 21 --allow-jeanzay gives none. ccin2p3: per-user submit cap 100 full (5 running + 95 queued, 0 left; registry: extrap_explain ~90 pending). Jean Zay: refused, --hours 21 over the 20 h cap; and its A100s run this code about 3x slower than CC V100s at base width (catcase_dan_qn_fullT on A100 FA-jeanzay-d76b0556: estimate 15.1 h for 134156 steps, against 5.2-5.6 h for catcase_v4_*_fullT on CC V100), so the large width (19.9 h on CC V100, FA-ccin2p3-e7769078 log estimate 1192.74 min) would need about 3x 20 h on A100, and run_fixed_hp has no mid-run resume. lxplus: 0 GPUs fit 40G, and the jobs need it (sacct MaxRSS 41.93e6 K = 40.0 GiB on all five dead CC jobs, 670234 ...

## catalog_coverage: the catalog's coverage: analysis-level acceptance with the hard regions oversampled

- folder: analysis/catalog_v4/
- status: held
- question: The catalog's fiducial cuts (|cos theta|<0.9, i.e. |eta|<1.47) were an unsourced regulator and leave out about 40% of 13 TeV pp events; replace them by analysis-level acceptance and oversample the forward and collinear regions
- his words:
  - "Okay, yes to 1 to 3, yes to electroweak production and the smaller fixes, no to the decayed final states" (2026-10-25T19:28, D130)
  - "Yes, delete daniel's catalog" (2026-10-25T20:06, D134)
  - "About the storage, yes to 1, 2 under 5 h, keep the tars. Drop the b to higgs events." (2026-10-25T22:55, D136)
  - "Yes, okay, that's fine, go ahead." (2026-10-25T23:37, D137)
  - "c) Investigate it Okay, we've been discussing the infrastructure for a while again, can you tell me what's being done in the background?" (2026-10-26T00:26, D139)
  - "c) Investigate it Okay, we've been discussing the infrastructure for a while again, can you tell me what's being done in the background?" (2026-10-26T00:26, D140)
  - "As long as there is a way to encode this difference in the data, then yes, qcd only is fine, if not drop them. for the other three, investigate." (2026-10-26T02:03, D142)
  - "do 1.4915 for all, let's not waste time regenerating everything now. For the others, if it's not too much time for regeneration, regenerate." (2026-10-26T03:30, D145)
  - "isn't there I single correct way to calculate the amplitude? Why are there so many decisions to make about it? and if this one is blowing up, then it's clearly wrong" (2026-10-26T12:59, D154)
  - "Match steps." (2026-10-26T14:20, D161)
  - "No, let's not redo all of that, only the winner" (2026-10-26T14:21, D162)
  - "Okay, switching makes sense then" (2026-10-26T19:53, D166)
  - "Yes. delete catalog 3 and do the regeneration" (2026-10-26T22:00, D167)
  - "let's put things on hold for a bit" (2026-10-26T22:04, D169)
  - "you can resume work on all items we paused before almost running out of weekly tokens" (2026-10-29T05:07, D174)
  - "Yes, of course delete those working dirs, and make the change so that they get deleted once they are not needed anymore" (2026-10-29T19:06, D181)
  - "how is regenerating the data in the correct manner not part of that?" (2026-10-30T09:35, D188)
  - "I really don't see what's the question here" (2026-10-30T11:04, D189)
  - "Okay, now back to the other point, you on your own words said that the check has to be against data generated in the default way, so why were the heldouts ever considered to not be that? I have nothing to say about the mixture until I see the right numbers" (2026-10-31T04:52, D227)
  - "0.25 is the final mixture for now, we will eventually consider improving the catalog more with the results of this, but for now we run the long runs that we talked about on 0.25" (2026-10-31T20:42, D229)
  - "Emission scales is fine then, are we using diagrams or anything inetresting as conditionings?" (2026-11-01T00:05, D234)
  - "Only width 8, 68224 separated as a chain is fine, keep that change" (2026-11-01T00:12, D235)
  - "I'm not sure why you dropped the error bars and added each individual seed, the plot is less legible like that." (2026-11-03T03:22, D254)
  - "Okay, from the list I'd put 1 and 2 right after the plots showing the mixed dataset 3 at the end. The results for the one loop thing I believe are also relevant, create figures then if they don't exist yet. Also at the end, before 3." (2026-11-03T04:15, D258)
  - "1. Let's do b) 2. Yes, build it and run the check" (2026-11-05T03:52, D288)
  - "The e+e- data should be coherent to what we do with the rest of the data, flat in log M^2 plus sampling hard regions the way we do for the others." (2026-11-06T22:54, D318)
  - "Please keep the longer training and everything else that was held well noted, we will keep them on the back burner for now since I was asked to shift gears slightly, make sure nothing of what we've been doing is lost before we move on, any open threads, non discussed results, the current state should be well kept, and if in a few days I ask you to remind me what we were doing, you should answer as if I was asking you right now." (2026-11-09T19:53, D331)
- decisions: D127, D130, D134, D136, D137, D139, D140, D142, D145, D154, D161, D162, D166, D167, D169, D174, D181, D188, D189, D227, D229, D234, D235, D254, D258, D288, D318, D331
- next steps:
  - [37] (b) done: memmap format 3 merged d18e44f1 (finding 2026-11-06). Left: a memmap run now needs a CPU prebuild first (scripts/job_mmap_prebuild.sh with the run's overrides and seed); time the first whole-set build and record it; section 3 of tests/test_memmap_data.py (GPU, off/on/off) with the first GPU job that uses memmap. (waits on steps 61 and 64 of this entry (the first memmap GPU batch); the prebuild is chained before that batch)
  - [39] Tool follow-ups from 2026-11-02, what is left: (e) repo-reviewer per-commit review of hot-path and data code instead of only large batches (proposed to Joaquin, his call, not asked again without something new); (f) Joaquin's idea for later: a way to know when a source (guidance, a report) is up to date before stating it as fact. Done: (a) 8b7cd708; (b) ~/.local/bin/site 2026-11-05 (options after <project> before '--' parsed as site run's own, --timeout honoured; refused without '--' or when unknown; tested on 5 cases, backup site.bak-20261105-runopts); (c) a03d9f99 set the long sweep configs to mem 32G from the measured peak RSS, and lxplus gives every 1-GPU job 16 CPUs / 48000 MB whatever it asks (site CONDOR_GPU_SHARE), so nothing left; (d) recorded as a finding with the measured per-width rates. (waits on Joaquin's calls on (e) per-commit review of hot-path code and (f) his later idea on knowing a source is current; nothing else left in the step)
  - [64] (e) Epochs and scaling (D292, D293): count the epochs of every point of par:v4_width, par:v4_mult_width_length, step 32/40; redo every point under one epoch at >= 1 epoch and extend the width x length map as one GPU-hour axis with L(C) = A C^-alpha + L_inf; GPU-h estimate before submit, above 30 GPU-h to the main session. (waits on FA-ccin2p3-34cfff0c FA-ccin2p3-c53b8e51 FA-ccin2p3-ff309c2d FA-ccin2p3-1b1a8f6e FA-ccin2p3-b07d6237 FA-ccin2p3-4ba33195 FA-ccin2p3-8a523b67 FA-ccin2p3-8b543518 FA-ccin2p3-4d6e9b06 FA-ccin2p3-a77e20b8)
  - [68] (f) e+e- classes in the regeneration (Joaquin 2026-11-06 ~19:50 'If I asked for pp sampled data, why would you produce e+e- datasets that are different in any way?'; D294 on every beam): step 65's regeneration design covers all 170 e+e- tree classes of the range table too, each flat in log|M|^2 over its own default-sampled range +-0.5 dex, with the sampling step 67 settles; step 66 measured at budget 750 without the forward fix: SHORT, cost 105-111x the old, upper-side 375 core-h over the 170 (old 3.38). Open inside it: the 55 held-out e+e- classes' range comes from the 2000-event EE4 pool they are scored on (label-in-inputs: generate default events for them, or accept) (waits on the adaptive-grid sampler check (step 72) and the 365 GeV rerun of step 71: they choose the e+e- sampler and the anchor energies)
  - [70] (i) scaling grid: 9 of 10 new cells read (finding 2026-11-09, scaling_grid.py @c2dec101). Left: when FA-ccin2p3-a77e20b8 (w32 16x) ends: fetch its log (site logs -n 3000000 > <logs>/a77e20b8.log), mixture_ab.py extract (12 axes) and val, scaling_grid.py pull, SG_LOGS=<logs> scaling_grid.py read, fig; then the design's verdict from the joint 12-cell fit (i) and the shared-exponent fit (iv), w32's per-width fit (ii), and the write-up in docs/results.tex (par:v4_width successor) with % src/claim lines. (waits on FA-ccin2p3-a77e20b8)
  - [82] (t4) r6 passed the step-82 design on every non-straddling bin (finding 2026-11-07 step 83: bgtxwp 0.973/0.974, outside 0, summed cost 1.621x). Regenerate the 1301 hadronic classes with R6 (tools/regen_recipes.R6, pools _smixw), read by regen_read.py with the same bars, then step 68. Waits on Joaquin: the straddling-bin scope answer (under r6 it reduces to bgtxwp [-0.96,-0.714], 0 filled, 8.7% reachable) and the summed-vs-per-class 2x cost bar (19 of 38 class-seeds over 2x under r6). Before submit: design (batch sized from the r6 jobs' per-class seconds), site pick, plan target. (ready)
  - [83] (l4) Step 81's FAULT (MSE(4-block)/MSE(1-block) on HD5 1.259 [1.011,1.400]). Log read done 2026-11-09 (finding): no main-block step-0 validation is logged; the first validation (step 85) already differs (0.0944 vs 0.0688); the trunks start bit-equal (test_b_init_k: RNG after construction and every trunk parameter equal; branch forward draws no random numbers), so the divergence arises in the first 85 steps, not from a random-number shift at init. Left, held by D322 and Joaquin's question (2): a same-config repeat of the 1-block arm (v4_het_signhead_branch seed 42, ~2.5 GPU-h) under a reviewed design to measure the same-config magnitude spread. (ready)
  - [84] D326: continue training from the scaling grid's largest run (width 32, 16x, FA-ccin2p3-a77e20b8, once it ends) with the warm-start recipe. The grid runs are cosine; the warm-start study found a cosine parent restarts badly (MSE ratio over scratch 1.33 pp / 1.51 e+e-) and a WSD parent well (0.80 / 0.94). Design (owner, design-reviewer): how to continue from a cosine-final model (re-warm then WSD over the new steps, against the alternatives the study supports), what the continuation trains on (more steps on catalog_v4, or the 1301-class regeneration once its edge-bin call is answered), measure best val_loss_no_reg and the pooled held-out read against the width-32 grid curve at matched total compute; GPU-h estimate to Joaquin if above 30. (ready)
- questions to Joaquin: none
- checks: design reviewed 2026-11-07: PASS (the last passed design below)
- last hand-off (2026-11-09): 2026-11-09. Step 70 scaling grid: 9 of 10 cells read (scaling_grid.py @be930dd2 -> data/scaling_grid.json; figs/scaling_grid_compute, _loss, _hours, _reads); repo-reviewer PASS (watermark 9b577ea9). w32 16x FA-ccin2p3-a77e20b8 still running; step 70 waits on it (plan wait 70), then: site logs -n 3000000 > <dir>/a77e20b8.log, mixture_ab.py extract (12 axes) + val, scaling_grid.py pull, SG_LOGS=<dir> scaling_grid.py read, fig, the design's verdict from the joint 12-cell and shared-exponent fits (interim over 11: L_inf -> 0, chi2_red 7.1/8.1, NO branch so far), write-up in results.tex. Step 83: log read done (trunks start bit-equal per test_b_init_k; divergence within the first 85 steps); same-config repeat waits on Joaquin's question (2). Step 84 (D326, continue the largest run): design recorded 2026-11-09 (re-warm + WSD, 68224 more steps from a77e20b8's final model, against the w32 grid curve extrapolated to 32x; ~65 GPU-h, one V100 job), design-reviewer launched; needs a LONG_CONT job-script switch (repo-reviewed) and Joaquin's go on ~65 GPU-h; submit only after a77e20b8 ends. Steps 82/68 wait on Joaquin's straddling-bin answer (D325 settled the cost bar: per class, a guide).
  - running: FA-ccin2p3-a77e20b8 (grid w32 16x, step 70 waits on it)
  - files: analysis/catalog_v4/scaling_grid.py, analysis/catalog_v4/data/scaling_grid.json, analysis/catalog_v4/mixture_ab.py (extract/val/_held_default), scripts/job_catalog_v3_short.sh (LONG_HP path; LONG_CONT to add), tests/test_sign_branch.py
- last passed design (2026-11-07): Step 82 revision r6 of the flat sampler (after r5's NO on v4_uux_bgtxwp): r6 = r5 (tools/regen_recipes.R5) without the stall stop (flat_stall_off; the rounds end at quota or the label budget 18 only), branch sampler-r6 @14b9789b, pools _smixw. Does r6, on the same 19 classes x seeds 42/43, (1) fill every in-range non-straddling 0.25-dex quota bin, margin included, at >= 0.95 of quota (exempt: lower edge above the class's reach or upper edge below its floor, reach and floor over the r1-r6 jobs; straddling bins scored and listed with their reachable share), (2) leave ZERO scored held-out in-supp ...
- latest finding (2026-11-09): PARKED 2026-11-09 by D327/D328 (Joaquin shifted gears; nothing to run until he resumes; answer 'what were we doing' from this). State: (1) scaling grid width x length (step 70): 11 of 12 cells read (scaling_grid.py @be930dd2, figs scaling_grid_{compute,hours,reads,loss}); width 32 lowest per GPU-hour at every budget; at equal compute width and steps trade about evenly on MSE(ln|M|^2) (w16 16x 0.0048 vs w32 4x 0.0050), but on best val loss w32 2x -4.337 is worse than w16 8x -4.606; pooled held-out read (700 classes) MSE/MSE(w8,2x) flat along length (w32 8x 0.512, w16 0.580->0.620 8x->16x) while pp test falls to 0.151; interim joint fit sends L_inf to 0 (no law so far). Last cell w32 16x FA-ccin2p3-a77e20b8 still training at the hold (val -4.86 at 13:25 11-09); when it ends the supervisor co ...

## catalog_global: catalog pretraining with global preprocessing

- folder: none yet
- status: held
- question: 1 GPU job on CC: hp58's config retrained 32k steps (~5 h on a V100) with one pooled normalization and the mean linear in particle count, then the 139 held-out processes scored on their own (~0.5 h); ~6 GPU-h
- his words:
  - "About the zero shot "on it's own" we concluded that having a global preprocessing was the way if we wanted to do this" (2026-10-21T23:35, D77)
  - "stop the sweep extension and the global preprocessing for the big catalog for now, I want to design something more clever first for the preprocessing" (2026-10-21T23:44, D78)
- decisions: D77
- next steps:
  - [1] 1 GPU job on CC: hp58's config retrained 32k steps (~5 h on a V100) with one pooled normalization and the mean linear in particle count, then the 139 held-out processes scored on their own (~0.5 h); ~6 GPU-h (ready)
- questions to Joaquin: none
- checks: none recorded

## catalog_norm: catalog_norm

- folder: none yet
- status: held
- question: catalog pretraining at hp58's config and HPs under normalization A and B (2 runs, ~5.5 GPU-h each, CC V100) + the 139 held-out zero-shot; a smoke test first
- his words:
  - "send the A against B, and while that runs, keep working on this" (2026-10-22T03:20, D83)
  - "for now on and until I say, we won't touch daniel's catalog and the extra held out probes we made for it for this preprocessing study, we focus on the richer new catalog" (2026-10-24T22:52, D113)
  - "for now on and until I say, we won't touch daniel's catalog and the extra held out probes we made for it for this preprocessing study, we focus on the richer new catalog" (2026-10-24T22:52, D114)
- decisions: D83
- next steps:
  - [1] Adapted to catalog_v4 (D166), waits for the user's release of D114. What it was: shared standardization (B) against the s_hat+coupling factor (A) at hp58's config with AdamW on Daniel's catalog, read on its 139 held-out; that ran (par. The shared and the s_hat+coupling pretrainings: B blew up at step 8734) and its successor on catalog_v3 is the short-arm series (baseline = B, dimensionless_shat = A with dimensionless inputs, hybrid, blends; the hybrid best inside the range). The design as written no longer holds: hp58 and AdamW are replaced by the Muon search best (D155, trial_1860 HPs: lr 4.997e-3, muon wd 0.0217), and Daniel's 139 held-out by catalog_v4's own axes (H1..H7E, plus XV3 and PP cross reads). On catalog_v4 the emission-scale arm already exists (v4_dimensionless_muon, seeds 42 and 43). What would run: two new arms in scripts/job_catalog_v3_short.sh on recipes/catalog_v4_train.yaml (1153 pools), 4264 steps, same HPs (A/B step 3): v4_baseline_muon (one shared standardization of log|M|^2, B) and v4_shat_muon (s_hat alone with the coupling orders and dimensionless inputs, A; the 388 mixed-order pools divided by their highest power as in the emission-scale arm), seeds 42 and 43: 4 runs, about 1.2 GPU-h each with the reads, about 5 GPU-h on CC. Option for the user: the hybrid on catalog_v4 too (2 runs, +2.5 GPU-h). Design reviewer before submission. (ready)
- questions to Joaquin: none
- checks: none recorded

## dancat_ext: catalog sweep: wider lr window, 4 more trials

- folder: none yet
- status: held
- question: 4 more trials of dancat_het_pre (32k steps, ~5 h each on one V100, ~20 GPU-h on CC), lr window widened from [1e-3, 9e-3] to [1e-3, 2.7e-2], two waves of 2
- his words:
  - "Yes, the lr window should be widened and a few more runs added to that sweep" (2026-10-21T23:24, D76)
  - "stop the sweep extension and the global preprocessing for the big catalog for now, I want to design something more clever first for the preprocessing" (2026-10-21T23:44, D78)
- decisions: D76
- next steps:
  - [1] 4 more trials of dancat_het_pre (32k steps, ~5 h each on one V100, ~20 GPU-h on CC), lr window widened from [1e-3, 9e-3] to [1e-3, 2.7e-2], two waves of 2 (ready)
- questions to Joaquin: none
- checks: none recorded

## decomp: decomp

- folder: none yet
- status: held
- question: decomposed targets: per-diagram / per-pairing parts of |M|^2 as training targets; design (incl. loops), CPU validation, then small single-process test runs (<10 GPU-h)
- his words:
  - "separate the amplitude into the amplitude of each diagram that contributes" (2026-10-14T16:48, D48)
  - "Items whose design we agreed to iterate on stop at the design and come to me before any job" (2026-10-15T12:58, D66)
- decisions: D48
- next steps:
  - [1] decomposed targets: per-diagram / per-pairing parts of |M|^2 as training targets; design (incl. loops), CPU validation, then small single-process test runs (<10 GPU-h) (ready)
- questions to Joaquin: none
- checks: none recorded

## dimless_kt: dimless_kt

- folder: none yet
- status: held
- question: short catalog design runs with the first candidate through the CPU proxy, DlessInOrdQ (DlessInOrd with the Lorentz-invariant emission scales of physics_scales.qperp_logs in place of s_hat) and its no-top twin (~1 GPU-h each), read on every set DlessInOrd was read on (139 held-out, 2to4, 2to4c30, 2to4E100, 2to4E100p, top, loop, loopsigned) and the twin on top; up to 10 GPU-h in all
- his words:
  - "yes, you are allowed to do the gpu tests once something looks promising" (2026-10-23T18:16, D99)
  - "for now on and until I say, we won't touch daniel's catalog and the extra held out probes we made for it for this preprocessing study, we focus on the richer new catalog" (2026-10-24T22:52, D113)
  - "for now on and until I say, we won't touch daniel's catalog and the extra held out probes we made for it for this preprocessing study, we focus on the richer new catalog" (2026-10-24T22:52, D114)
- decisions: D99
- next steps:
  - [1] superseded (the user, 2026-10-26, approving the proposal to close it): the emission-scale arm and its no-top twin were run on catalog_v3 as one of its six arms; nothing left to run on Daniel's catalog (ready)
- questions to Joaquin: none
- checks: none recorded

## eqd: Equal-total-data rungs and their fine-tunes (step 3)

- folder: none yet
- status: held
- question: pretrainings done; fine-tune grids (8k and 32k) of rungs 2-9
- his words:
  - "Finish the transfer study's "Plan to finish" in docs/results.tex (sec:ladder-open), in order, without stopping to ask; every compute item is approved" (2026-10-06T00:17, D1)
  - "Okay, this is put on hold also, until further notice, continue with the rest of the plan" (2026-10-07T12:50, D13)
- decisions: D1
- next steps:
  - [1] pretrainings done; fine-tune grids (8k and 32k) of rungs 2-9 (ready)
- questions to Joaquin: none
- checks: none recorded

## f24: design (ii): the 2->4 probes factorised onto their 2->3 parents (CPU)

- folder: analysis/catalog_v4/
- status: held
- question: one CPU job on CC, tools/factorised_2to4.py on the 40 2->4 probes, 2000 val events each, parent |M|^2 at CS initial-initial mapped events; ~1 h, 2 CPUs, no GPU
- his words:
  - "send the A against B, and while that runs, keep working on this" (2026-10-22T03:20, D83)
  - "for now on and until I say, we won't touch daniel's catalog and the extra held out probes we made for it for this preprocessing study, we focus on the richer new catalog" (2026-10-24T22:52, D113)
  - "for now on and until I say, we won't touch daniel's catalog and the extra held out probes we made for it for this preprocessing study, we focus on the richer new catalog" (2026-10-24T22:52, D114)
- decisions: D83
- next steps:
  - [1] Adapted to catalog_v4 (D166), waits for the user's release of D114. Already done twice: on Daniel's 40 probes and on catalog_v3's 880 classes built as a 2->3 class plus g, a, Z or H (par. The factorised 2->4 head's data check on catalog_v3). The design holds; on catalog_v4 it reads 796 classes (280 g, 255 a, 150 Z, 111 H; 348 held out; 2 skipped, parent outside the catalog) and the 38 2->5 probes (36 g, 2 a). Changes needed: a --v4 mode in tools/factorised_2to4.py (classes from recipes/catalog_v4_roles.json and catalog_v4_processes.yaml, whose why fields carry the v4 parents); the b is massless in catalog_v4 but keeps PDG 5, so the b-beam rule (abs(id)==5 -> beam_recoil_map) must go by mass and every beam takes the Catani-Seymour map; parents are the v4 standalones with full coupling orders, so 388 mixed-order pools enter (the correction gets the probe's and parent's order vectors as features); the forward component and the 6 TeV window put more emissions where the map is exact. What would run: one CPU job on CC, 4 CPUs, about 10 h (catalog_v3's took the same for 880 classes), plus analysis/catalog_v4/factorised_2to4.py; no GPU. (ready)
- questions to Joaquin: none
- checks: none recorded

## f24net: design (ii) with the network's 2->3 prediction (GPU)

- folder: none yet
- status: held
- question: one GPU job on CC, tools/factorised_2to4_net.py: DlessInOrdQc's prediction of each 2->4 probe's parent on its 2000 mapped events, 40 probes; under 1 GPU-h
- his words:
  - "yes, you are allowed to do the gpu tests once something looks promising" (2026-10-23T18:16, D99)
  - "for now on and until I say, we won't touch daniel's catalog and the extra held out probes we made for it for this preprocessing study, we focus on the richer new catalog" (2026-10-24T22:52, D113)
  - "for now on and until I say, we won't touch daniel's catalog and the extra held out probes we made for it for this preprocessing study, we focus on the richer new catalog" (2026-10-24T22:52, D114)
- decisions: D99
- next steps:
  - [1] Adapted to catalog_v4 (D166), waits for the user's release of D114 and needs f24's catalog_v4 mapped events first. Already done on Daniel's catalog (context run, 40 probes) and on catalog_v3 (--v3-nfinal 5, 40 2->5 probes, each short run: the gain is gone for the dimensionless runs, 1.01 against 1.02, because the network's own 2->4 error at the mapped events, 0.51, is as large as what the factorisation removes). The design holds; at the same 4264 steps catalog_v3's answer predicts no gain, so it informs only whether catalog_v4's network knows its 2->4 parents better (its forward and wide-energy pools). What would run: a --v4-nfinal 5 mode in tools/factorised_2to4_net.py (parents from recipes/catalog_v4_train.yaml), one GPU job per catalog_v4 short run (v4_dimensionless_muon seeds 42 and 43) on the 38 2->5 probes, under 1 GPU-h each, about 2 GPU-h on CC. (ready)
- questions to Joaquin: none
- checks: none recorded

## horizon32k: Horizon item: rest of the 32k grid, D=10^4.5/10^5, 32k HP landscape (step 1-2)

- folder: none yet
- status: held
- question: the ladder's 32k fine-tunes (rungs 1-9, scratch, ee->uu 64k) at their chosen points, D up to 10^5
- his words:
  - "Finish the transfer study's "Plan to finish" in docs/results.tex (sec:ladder-open), in order, without stopping to ask; every compute item is approved" (2026-10-06T00:17, D1)
  - "Okay, put on hold the 32k runs for now, let's continue with other things, I don't believe they are really needed at this point, resume them only when I say" (2026-10-06T20:34, D12)
- decisions: D1
- next steps:
  - [1] the ladder's 32k fine-tunes (rungs 1-9, scratch, ee->uu 64k) at their chosen points, D up to 10^5 (ready)
- questions to Joaquin: none
- checks: none recorded

## kit_reply_deck: KIT reply deck: one coherent figure style

- folder: none yet
- status: held
- question: Every figure of talks/kit_reply_nov2026 drawn in one style
- his words:
  - "The figures have inconsistent styles, please make them coherent, this shouldn't even have to be said" (2026-11-26T16:39, D582)
- decisions: D582
- next steps:
  - [2] close the entry: plan done needs the repo-reviewer pass over tools/kit_figures.py, kit_vs_mlp.py, kit_bakar_figs.py (fe50d1b28..b9f39e9f2) and a docs/results.tex line; the deck's further slides come from kit_benchmark's owner (waits on repo-reviewer pass over fe50d1b28..b9f39e9f2)
- questions to Joaquin: none
- checks: none recorded

## lab_llm_trial: Lab LLMs in place of some subagents

- folder: analysis/lab_llm_trial/
- status: held
- question: Can the lab's LLMs (deepseek-v4-flash, qwen3.8-27b via lpnllm) do some of our subagent work (mechanical steps, log reading, simple fixes) correctly, alone or as executors of a plan written by a stronger model, and how many tokens of ours does that save?
- his words:
  - "First I'd like to test them, I'm not sure how good they are. I'd want to use them in place of (some) subagents we are using, for simple work, etc. So I want you to design some tests, benchmarks, etc, to see if they would work for the type of work we are doing, and how we can adapt so that we can make them work. Perhaps something like a smarter model from us designs, the lab's llm executes. I expect this to save a ton of tokens" (2026-11-23T16:08, D530)
  - "2. then only read it when need it, why reread it?" (2026-11-25T00:01, D555)
- decisions: D530, D555
- next steps:
  - [3] plan done lab_llm_trial --writeup a3bcab715 (write-up par:labllm1, par:labllm2 committed a3bcab715 and ac845711e, figures committed, worktree folded) once the notes-editor backlog passes (its blocks are in other entries' sections: sec:noisescale and fig:llmcmp_heldout) and the repo-reviewer advances over the merge d75c664b9 (waits on the D551 replays' write-up (detach wake_replay4, detach review_replay4); plan done closes the entry, so it follows steps 5 and 6)
  - [6] Read the design-review replay (159 rounds, two arms, Qwen and DeepSeek; detach review_replay): lab_wake_trial.py reviews-report, agreement split by full design read and slice, every FIX missed read by hand; proposal or no route (waits on detach review_replay6)
  - [7] Commit the 429/500 retry of tools/lab_wake_trial.py on branch labwake (worktrees/wt-labwake, where the replays run), merge into trunk and remove the worktree with scripts/remove_worktree.sh once repo-reviewer a81bfbcbf3da8af32 passes the backlog (waits on the next repo-reviewer pass on trunk (a301e680efb448582 passed labwake 089b53ffb on its branch, but the merge guard needs it inside trunk's passed backlog, watermark 5d7d59aa19))
  - [8] Write par:labllm4 in docs/results.tex for both D551 replays (wake dispatch: NO, numbers in the 2026-11-27T17:30 finding, src tools/lab_wake_trial.py report @54affd9eb; design review: from reviews-report once review_replay4 ends) with one figure (correct count of each model against the trivial baselines with Wilson bars, per task), % src/% claim lines; then the notes-editor (waits on detach review_replay6 (the review half's numbers, step 6))
- questions to Joaquin: none
- checks: design reviewed 2026-11-25: PASS (the last passed design below)
- last hand-off (2026-11-30): D551 trial (design passed 940251cb8). Wake-dispatch half DONE: tools/lab_wake_trial.py report @549e1b8c8 on all 100 wakes: correct on all five fields DeepSeek 2/100 (Wilson 0.006-0.07), Qwen 0/100, against do-nothing 71/100 (upper 0.79): NO, no lab dispatcher; without the prompt-primed plan field 37 and 21 against 72, still NO; misses/extras by field in the 2026-11-27T17:30 finding; figure analysis/lab_llm_trial/figs/wake_dispatch.png (report --fig @549e1b8c8, caption checked OK, sent via main session). Design-review half: 630/636 answers (Qwen 157/158, DeepSeek 157/158 of 159 per arm: design only / reviewer's material); last 6 by detach review_replay6 (target 1 h). Next owner: when it ends, step 6: python3 tools/lab_wake_trial.py reviews-report (on trunk; reads ~/.local/share/fa_labllm/wake_trial), agreement per model and arm against always-FIX 89/159 (Wilson upper 0.635), split full design read vs sed/grep slice, every FIX missed (lab PASS on an Opus FIX) read by hand; then add a review panel/figure in the same style (report --fig is the pattern: wake_fig in tools/lab_wake_trial.py) and a one-line JSON summary in reviews_report for % claim lines; step 8: par:labllm4 in docs/results.tex after fig:labllm3 for both halves with % src/% claim, then notes-editor; step 3: plan done. Step 7: labwake 089b53ffb (429/500 retry, Retry-After capped 600 s) passed by repo-reviewer a301e680efb448582 on its branch, but the git verify guard refuses the merge until a trunk backlog covers it (watermark b86547067f): ask the next repo-reviewer to include 'git log -p trunk..labwake', then merge and remove worktrees/wt-labwake with scripts/remove_worktree.sh after review_replay6 ends (the replays run from it).
  - running: detach review_replay6 (lab_wake_trial.py reviews-run --models qwen,deepseek from worktrees/wt-labwake, the last 6 review answers, target 1 h)
  - files: tools/lab_wake_trial.py (trunk @549e1b8c8; labwake 089b53ffb adds the retry), worktrees/wt-labwake, ~/.local/share/fa_labllm/wake_trial/{wakes,reviews,wake_answers,review_answers}.jsonl, analysis/lab_llm_trial/figs/wake_dispatch.{png,pdf,legend.txt}, docs/results.tex par:labllm1-3
- last passed design (2026-11-25): D551: what else can the lab LLMs take? Can deepseek-v4-flash or qwen3.8-27b (a) handle the main session's routing wakes (an event, an agent's end or hand-back that the main session answered only with routing and records) and (b) give the design reviewer's PASS/FIX verdict on a review round, well enough to take them off our tokens?
- latest finding (2026-11-30): 2026-11-30: review_replay6 (last review answers, lab_wake_trial.py reviews-run) exited rc=0 at 02:50; its log is empty (it prints nothing), so the output is review_answers.jsonl in ~/.local/share/fa_labllm/wake_trial. Rows with a verdict, of 159 rounds per arm: Qwen design only 154, Qwen reviewer's material 156, DeepSeek design only 159, DeepSeek reviewer's material 156; failed attempts kept as error rows (Qwen 171/200, DeepSeek 282/302 per arm). Counted by distinct round id (agent field) the verdict rows are 151, 154, 159, 156. So the replay is not complete for three of four arms; the agreement read (step 6, reviews-report) is not made here and waits on the owner's choice whether to run another resume pass.
- notes: par:labllm1

## loops: loops

- folder: analysis/loops/
- status: held
- question: synthetic one-loop amplitudes, a small investigation: design, CPU validation, a few small runs (<10 GPU-h)
- his words:
  - "What is still unexplored is loops, so this should be investigated a bit" (2026-10-14T16:48, D44)
  - "Items whose design we agreed to iterate on stop at the design and come to me before any job" (2026-10-15T12:58, D66)
- decisions: D44
- next steps:
  - [1] synthetic one-loop amplitudes, a small investigation: design, CPU validation, a few small runs (<10 GPU-h) (ready)
- questions to Joaquin: none
- checks: none recorded

## meeting_plan: Plan of the 2026-11-27 meeting notes

- folder: analysis/ft_edge/
- status: held
- question: How is every item of Joaquin's 2026-11-27 meeting notes (backups/meeting_2026-11-27/joaquin_meeting_notes.txt) mapped onto plan entries, in which order and which in parallel, so that none gets lost?
- his words:
  - "This is a lot, please make sure all of this doesn't get lost, and really think about how to do each thing, in which order, parallelize what can be parallelized." (2026-11-28T19:09, D622)
  - "Then do whatever matches what they asked for. Box as target, verteces on each side as pretrainings, even if it's not cheaper in time or whatever." (2026-11-28T21:58, D644)
- decisions: D622, D644
- next steps:
  - [2] Weekly-style deck (weekly-deck skill) of the existing plots answering each point of the 2026-11-27 meeting notes; kept current: each new result added, a superseding plot replaces the old (waits on 2026-12-09 (next weekly meeting; deck kept current with new sent figures until then))
- questions to Joaquin: none
- checks: none recorded
- last hand-off (2026-11-30): Deck talks/progress_dec2026/main.tex (last commit 2b39521fd, 34 slides, builds 0 errors/0 Overfull) is the NOTES-figure version that Joaquin rejected 2026-11-30 ('I honestly have no idea how you think you can give me something like this'). Coordinator's order, NOT started: rebuild for a talk: one plot per slide (1-2 panels, drawn for the slide via plot_style at default panel size so text is >=1/30 slide height), <=4 plain-word legend entries, slide title = plain claim, Suprio slide as per-family medians, 2x2 kinematic slides as one panel each, every page checked at full slide size; hand back PDF path + per slide title and one-line content. Planned design (mine, re-justify): one committed script talks/progress_dec2026/talk_figs.py reading the producers' saved data, writing figs/<name>_talk.pdf: (1) text slide Critical Batchsize kept; (2) 'Pretraining helps e+e- -> d dbar at tree level and one loop': relmeasure_cells.json cells 'transfer <p> scratch|fine-tune <k>' med_abs_ln, D=10^(k/2), p=ee_ddbar, ee_dd_nlo (NOT ee_bb_nlo: trained on the old target with delta); (3) per-probe geometric-mean gain dot plot from relmeasure_cells.json probes '<p> fine-tune' geomean_gain/verdict (gain: ee_ddbar 2.27, ee_dd_nlo 2.60; others 0.93-1.94 inconclusive); (4) star arms 2 panels ee_ddbarg soft (2.2x over step1) and udbar_enu wpole (4.1x over step1), cells 'star <p> scratch|step1|<arm> <k>', step1 = pretrained on e+e- -> u ubar, mu mu, nu nu (rung 1); (5) ft_edge readout.json dsave cells 'dsave|<tg>|<D>|ft|scr|s42' ['all']['med_r'] for ee_uu and bbx_zz; (6) step2_read.json arms gmean all: bbx_zz S 8.35e-5, F 1.32e-2, FatS 2.98e-5 (S/FatS 2.8x), ee_ttbar_nlo S 5.36e-5, F 4.12e-5, FatS 1.45e-4 (no edge at scratch settings there): title must say b bbar->ZZ only; (7) copy_test.json pairs med_shape_own vs med_shape_nb, model DlessIn (with diagrams): ttH .40/.48, ttZ .62/.28 (copies, verdict YES), tta .71/.84, ttg .34/.51; v4_trial1262 uu->WW .028/3.3; (8)(9) one kinematic panel each from copy_test.py figures() logic (copy_reads.npz, kin()): ttH sqrt(s)-sum m with ratio, WW sqrt(s); (10) dan_on_v4.json axes summary median_dan/median_v4 per AXES with NAMES from dan_on_v4.py (ours better on 11 of 12, H5 one loop 2.02 vs 1.64 worse, HD5 ~equal); (11) qn audit bars from out/encoding_audit.json; (12) pidqn one scatter panel via pidqn_lnmed.per_class; (13) Suprio per-family medians from llm_compare/heldout_per_process.py data (data/split/<tag>_heldout.json median_abs_delta, suprio.llm('medabs'), families via classes_default.json test_group, GROUPS short names), arms c_best, c_level_retrain, LLM. Drop: ladder_data_check, zng4g, relm_new.
  - running: none
  - files: talks/progress_dec2026/main.tex; analysis/transfer/relmeasure_cells.json; analysis/ft_edge/data/readout.json; analysis/ft_edge/data/step2_read.json (regenerated locally by my runs, uncommitted); analysis/extrap_explain/data/copy_test.json, copy_reads.npz; analysis/catalog_case/data/dan_on_v4.json; analysis/qn_embedding/out/encoding_audit.json, pidqn_lnmed.json; analysis/llm_compare/heldout_per_process.py; known defect: analysis/ft_edge/step2_read.py 2x2 arms figure fails ps layout (legend not inside), pre-existing at HEAD
- latest finding (2026-12-03): 2026-12-03 (E13197): deck talks/progress_dec2026/main.pdf brought up to date at b7995cb29, 37 slides, 0 errors 0 Overfull, every page looked at. Only files whose sha1 is in .claude/.sent_figs: mimic_scatter, mimic_dists, mimic_kin x8 (the sent versions were overwritten on disk at 959a1105a; redrawn byte-identical from mimic_kin.py @92fdbc8fe under /usr/bin/python3 in a scratch copy) replace the unsent copy_kin_tth/ttz_talk panels; dan_v4_talk (error bars), dan_v4_heldboth_talk, dan_v4_interp_talk; ltr_trainpre and ltr_train_{uubar_ddbar_qcdborn_nlo,uubar_ZZ_nlo,gg_ttbar_nlo}. Catalogue titles made neutral (error bars overlap on 2->2, one loop, alpha_s dsigma). Not added (sent, not asked by the coordinator): ltr_answer, ltr_edge_*, ltr_searchbest, legs_*, batch_frontier, the draft _med figu ...

## nonsm: nonsm

- folder: none yet
- status: held
- question: non-SM Lagrangians as training data (less important): which models, generation, a first small pretraining test
- his words:
  - "Use non SM lagrangians (less important)" (2026-10-14T16:48, D49)
  - "Items whose design we agreed to iterate on stop at the design and come to me before any job" (2026-10-15T12:58, D66)
- decisions: D49
- next steps:
  - [1] non-SM Lagrangians as training data (less important): which models, generation, a first small pretraining test (ready)
- questions to Joaquin: none
- checks: none recorded

## optimizations_recap: the optimizations section: pID against quantum numbers rerun, Muon to 1e-4, and the write-up of every choice

- folder: analysis/divergences/
- status: held
- question: Do pIDs and quantum numbers still behave the same on the latest setup, does the Muon advantage hold down to MSE 1e-4 and transfer better, and how is every adopted and rejected choice (catalog, held-out classes, smart sampling, sigma sampling, emission scales + coupling orders preprocessing, adimensionalisation options, input conditionings, off-shellness, the meaning of zero-shot error as the fine-tune's starting point) written up with clear formulas (D364)?
- his words:
  - "Then we show all the work behind all the optimizations we did along the way, how pIDs and quantum numbers behave the same, but that quantum numbers in principle allow for arbitrary extrapolation (though I'd like to see the claim that pIDs and quantum numbers behave the same be tested again on our latest setup), the catalog we are using, the classes we held out, how it's constructed, the smart sampling, the sigma sampling as a promising direction to have a good sampling that is process agnostic, the emission scales + coupling orders preprocessing we converged to, why this was chosen (good at extrapolating on multiplicity when zero shooting), the motivation to adimensionalise, the different options, everything well explained in formulas that are clear, the change to muon and how it trains a network that transfers better (ideally extend the plots that compare the optimizers to this arbitrary 1e-4 value), the different input conditionings that we tried that didn't work, properly explained again in clear formulas, the one(s?) that did like offshellness." (2026-11-10T02:08, D364)
  - "1. no" (2026-11-13T06:55, D451)
  - "1. no" (2026-11-13T06:55, D453)
  - "Okay, it's better at held out, that's what matters, so b)" (2026-11-13T07:45, D455)
- decisions: D364, D451, D453, D455
- next steps:
  - [2] muon_1e4: the AdamW-parent arm of the pretrain_data_saving grid (same held-out targets, D grid, per-D horizons to MSE 1e-4, fine-tune protocol): an AdamW pretraining of the data-saving parent's setup at AdamW's own searched HPs, fine-tuned on every cell; its curves beside the Muon parent's and scratch; design once pretrain_data_saving has its design, GPU-h then (waits on the pretrain_data_saving entry's grid design, which its step 2 needs first)
- questions to Joaquin: none
- checks: design reviewed 2026-11-12: PASS (the last passed design below)
- last hand-off (2026-11-13): Sec. 3 of ~/drafts/fm_amplitudes_2026-11/paper.tex rewritten as 'Pretraining data, representation and training' (numbered subsections 3.1-3.7, reference-pretrainings paragraph). Cold-read reviewer a6bbd8868ba6b4f85 returned PASS at draft df0b55a after 4 rounds. b15c997 then dropped the FloatBarrier before 3.6 and shortened the fine-tune legend; the reviewer has not re-read b15c997. Joaquin: 'this is much much better'. Figure (b) paper_pp_bound (same optimizer: pp-only wins on its trained classes, catalog wins on classes neither trains; worded without numbers) replaced the old paper_pp figure and figure (a) in the draft (D455, draft 7455731 onward). Open for Joaquin: (1) a figure for the conditionings tested on their own setups (scalar log M, c_p, propagator division, D_j/P, affine) or the formula list as is; (2) the number of training classes (not stated; could not reconcile from recipes/catalog_v4_base_train.yaml, 1153 entries incl. 92 one-loop and copies). Unverified: the 1.8M-parameter network size (width-8 N_PARAMS of analysis/catalog_v4/size_figs.py) is confirmed for the long Muon/AdamW pair and the pidqn cells; for the pp bound/control runs (mixture_ab.BOUND) it rests on the LLoCa default of 8 heads, their config.yaml not read. Steering legend keeps 'parity' (caption defines it); its per-event npz (analysis/divergences/heldout_eval_*_s*.npz) is on no site (CC, Jean Zay, lxplus searched), so it cannot be redrawn without new runs. Draft pages: scratchpad draft_sec3_v2_pages.pdf; build with the Windows TeX Live (/mnt/c/texlive/2025/bin/windows/pdflatex.exe -jobname=own_opt3; the local pdflatex lacks dsfont and deletes paper.pdf on failure). Commit only Sec. 3: stage HEAD with Sec. 3 swapped from the working tree (git hash-object + update-index), since other owners leave uncommitted edits in Sec. 2.
  - running: none
  - files: Producing tools: analysis/catalog_v4/paper_sec3_figs.py (FA 64e57309 and the ft legend commit after it), with subcommands pidqn -> paper_pidqn, unseen -> paper_unseen, muon -> paper_muon, examples -> paper_muon_examples_{a,b,c}, ft -> paper_muon_ft, pp_bound -> paper_pp_bound (Fig. 5, in the draft), pp_direct -> paper_pp_direct (not in the draft), pp -> paper_pp (old, removed from the draft), target -> paper_target, inputs -> paper_inputs; analysis/divergences/plot_genmix_sweep.py -> eeuu_genmix_fraction_sweep; analysis/divergences/plot_l2_uugg.py -> l2_uugg_perdecade and analysis/divergences/plot_l2_uugg_gamma.py -> l2_uugg_gamma (both need the missing npz); analysis/transfer/het_delta_summary.py -> het_delta_summary. Figures are copied into ~/drafts/fm_amplitudes_2026-11/figs/pretrain/. Draft commits c378859, 7455731, aaa1081, df0b55a (PASS), b15c997. Reviewer transcript: subagents/agent-a6bbd8868ba6b4f85.jsonl. Joaquin's comments: scratchpad joaquin_draft_comments_0613.txt.
- last passed design (2026-11-12): Two steps of optimizations_recap (D364), one batch. (A) muon_long, step 3 (D364: 'the change to muon and how it trains a network that transfers better (ideally extend the plots that compare the optimizers to this arbitrary 1e-4 value)'; Joaquin 2026-11-11: no need to wait for the data-saving grid; it was held only for the extrapolation/extra-inputs discussion, settled 2026-11-11 by kit_benchmark's verdict, D392): on the longest catalog_v4 pretraining we have, the width-8 cell at 16x (68224 steps, the whole training set), trained with AdamW in place of Muon, does Muon's lower error hold at the ...
- latest finding (2026-11-12): Cache key mismatch cause (2026-11-12): the composed pools' rows hash identically on htc and GPU nodes (2736/2736 equal, prebuild key_doc vs GPU composed_pools.json), but their per-event alpha_s (mix_compose.alphas_of_rows, np.log) differs in bytes between nodes: v4_bb_abbh val composed on the login node gives alphas_sha256 af823c33 = the GPU run's, while the htc prebuild's alphas file hashes differently (head/tail fa359955 vs 6aa74a88). The key hashed alpha_s bytes; fixed at 4f0d9608 (data_mmap._alphas_identity: a composed pool's alpha_s keyed by its rows), test tests/test_pool_doc_composed.py::test_composed_alphas_key_ignores_node_rounding (fails before, passes after). Also repaired two misfiring tests in tests/test_mmap_key.py (fingerprint re-recorded for 884d7eb7, memmap content unchang ...

## preproc_settle: settle the preprocessing once: emission scales, Suprio's extension, the Maitre-style asymptotic factor (dipoles + Sudakov + beta), combinations, and a dumber target

- folder: analysis/preproc_settle/
- status: held
- question: Which target preprocessing do we adopt for good (D624), judged by one test of everything we care about (D625): accuracy in the training region (bulk, data savings at the high-precision end: the cross-section users), extrapolation in phase space into the singular limits (KIT benchmark strata), to more legs (Z+ng n<=3 -> 4, catalog multiplicity held out) and to higher loops (tree -> one-loop fine-tune), each read in median |Delta|, delta plots, kinematic distributions and per-region errors (D613/D614), zero-shot as a fine-tune start and after fine-tuning (D631's 'all results hold for fine-tuning'), at HPs searched around the existing working points with several seeds (D633)? Candidates: plain log|M|^2; emission scales + coupling orders (the adopted target, sec:optrecap); Suprio's extension of the eikonal factors (tried only on Z+ng); the asymptotic factor of the draft's Sec. 7 (Catani-Seymour dipoles a la Maitre-Truong 2107.06625, plus the new Sudakov and 1/beta terms); dipoles combined with the better of the other two; and the 'dumbest target' proposals of D626 (every factor known from physics removed: couplings, symmetry and colour factors, propagator poles / Breit-Wigner, flux, thresholds, Born for loops), each either general (never hurts) or compartmentalised (switchable per structure).
- his words:
  - "But this has to be settled for once, so we stop poking at this." (2026-11-28T19:09, D624)
  - "Okay, that's fine do that and please move on" (2026-11-29T16:19, D650)
  - "Okay, but then we see how they affect the distributions, we already saw that width very heavily correlates with performance, so we see which one simplifies the targets the better in the cases where his old method failed, and we keep that, no running needed" (2026-11-30T15:25, D662)
  - "Also, based on this, can you first Make sure we have the latest lgatr slim implementation, it might be a development branch Run these comparisons between lloca and lgatr in this setup, but adapted to ours? So muon, run an hpo or use existing if we have close hps to a similar configuration, and so on?" (2026-11-30T23:21, D672)
  - "Yes go ahead, just please send everything for once" (2026-12-01T00:16, D674)
  - "No, drop maitre + R" (2026-12-01T01:05, D675)
  - "2. r alone for now" (2026-12-02T01:38, D730)
  - "Yes" (2026-12-04T15:44, D798)
- decisions: D624, D650, D662, D672, D674, D675, D730, D798
- next steps:
  - [18] D672 (b) (Joaquin 2026-11-30, Suprio's text backups/suprio_target/zng_protocol_2026-12-01.txt; part (a) done: L-GATr slim at upstream lgatr's current layout, model.net.layout 2.0, merged f9329fc80): LLoCa against L-GATr slim per n=1..4, HETEROSC and MSE separate runs, Suprio's data/target/batch 1024/2e5 steps, MuonAdamW + WSD, one 8-trial single-fidelity DyHPO search per model on Z+4g (design recorded 2026-12-01, design FIX). Revise once per the FIX: (1) step rates of both models from the D395 smoke (Muon, layout 2.0, n=4, batch 1024, float64), cost re-sized (estimate was ~260 GPU-h from Adam/1.4.4 slim rates); (2) disk per run x runs alive + new data split per site vs df at pick time; (3) each model's base config named (slim: zng_slim_base with layout 2.0 set; LLoCa: b988a809's suprio_protocol config.yaml) and every differing key with its reason; (4) lr centre from analysis/hpo_optima/hpo_optima.json's high-D row at t=2e5 (not only t), finish time from waves [3,3,2] and site pick; (5) prior: say why the Z+4g 1e4-event Muon searches (tp_zng_d1e4_muon_b128/_b2048 and _ep50, D507), cbs_pilot_zng_muon and step 11's pre_zng3hpo_A7 are or are not close HPs; and state that the 1.51 bar is a val-MSE seed spread (conservative for the median). Needs first: tools/zng_uq.py convert with Suprio's new split (files 0-1, 1e6/1e5/5e5, data seed 0; repo review), a CPU job per site. Then re-review with the same design reviewer (a4acfef9c0ec9d085). (waits on detach zngarch_lloca_ext: the extended LLoCa search (16 trials) then zngarch_launch.py lloca; and the slim chain zngarch_prod6)
  - [19] D747 rerun (design PASS 2026-12-03): wave 1 of the lr-only Z+4g searches zng4_lloca_lr_defaults and zng4_slim_lr_defaults (3 + 3 trials, sweep/drive.py --n-trials 3 --wave-sizes 3, configs @1b635e77c) is going out with CPU config checks FA-ccin2p3-0d48357c (LLoCa) and -81afea3d (slim). When wave 1 trials log their step time: read the float32 rate per GPU model, price the remaining 10 trials at the slowest rate; at or below 100 GPU-h total, resume the driver with --n-trials 8 --wave-sizes 3,3,2 and time limits from the measured rate; above, the price goes to Joaquin first. Then score each best on the 5e5 test events and draw median |log(|M|^2_pred/|M|^2_true)| with delta plots for both networks, beside the old bests (step 20). (waits on the end of detach zng4_lr_widen2 (its DONE event): both Z+4g searches at 16 trials (relaunched 2026-12-05 20:57 from zng4_lr_widen))
  - [21] 4b: slim Z+ng target gain on a second network at searched HPs: once the D747 slim search zng4_slim_lr_defaults (current defaults, Z+4g, R as in eq. 3) has its best trial, design (and design review) the slim n<=3 parents with no preprocessing (A0) and R as in eq. 3 (A2) at that trial's HPs (same HPs both arms, the A2-tuned bias stated), and their n=4 fine-tunes D_ft 1e3/1e4 (zngft3 path), read like steps 6/10 (median |ln ratio|, curve test, 1.51 bar); estimate ~25-30 GPU-h, inside the entry; above 30 GPU-h goes to Joaquin first (waits on the end of detach zng4_lr_widen2 (its DONE event): both Z+4g searches at 16 trials (relaunched 2026-12-05 20:57 from zng4_lr_widen))
  - [22] D749 Z+1g..3g current-setup runs on CC (FA-ccin2p3-30b3cf91 -c6f6acfa -b158ca67 LLoCa n=1,2,3; -147ca45a -2e17cb24 -c5079450 slim n=1,2,3; Jean Zay twins cancelled, held at Priority; configs sweep/sweep_config_zng{1,2,3}_{lloca,slim}_lr_fixed.yaml @8d19f46c0, lr LLoCa 7.157e-3, slim 6.908e-3, design PASS 12:11; zng_collab_runs.json updated 24ff692a4): when all end, zng_collab_metrics.py collect and plot (tools/plot.py), curve test each (tools/kit_curves.py), redraw the three collaborator figures with current points at every n beside the _v1 versions listing the changes; again with the Z+4g search's final best when waves 2/3 end (waits on the end of detach zng4_lr_widen2 (its DONE event): both Z+4g searches at 16 trials (relaunched 2026-12-05 20:57 from zng4_lr_widen))
  - [23] Send Joaquin the three zng_collab figures with the LLoCa n=2 best-before-divergence point and its values, and the four Maitre redraws (target_zg, target_zgg, target_ee_uug, target_ee_tt_loop) (waits on the main session sending them: figures and captions handed back by the owner 2026-12-04 (806866068))
  - [25] D771 Z+1g..3g lr-only searches (zng{1,2,3}_{lloca,slim}_lr_search, configs @c1dc42933, design PASS 2026-12-04, driver detach zng123_lr_search2, 48 trials, ~285-325 GPU-h): when the driver ends, read each search's best lr and val mu-MSE, flag a best in the window's outer 10% (log lr) and extend that search toward the edge; score each best on the 5e5 uq2 test events (median |log(|M|^2_pred/|M|^2_true)|, delta plots, MSE_std), curve test (tools/kit_curves.py sweep), redraw zng_collab_{lnratio,delta,mse} with the searched points beside the D749 versions, listing changes (waits on the driver detach zng123_lr_search3 (Jean Zay sync, then drive.py over the six searches; its DONE/FAIL event when all 48 trials end))
  - [27] Send Joaquin the Z+ng lr-optimization plots (val mu-MSE vs lr per search, both networks, n=1..4), the training curves of every finished trial and the D749 runs, and a preliminary final zng_collab figure from the best trial so far per n (Joaquin 2026-12-04: 'Can you send me the plots for the lr optimization, training curves and a preliminary version of the final figure for z+ng?') (waits on the main session: cold reads and sending of step 28's figures (zng_lr_search, zng_lr_curves_{lloca,slim}, prelim zng_collab_*))
  - [28] Joaquin 2026-12-04 ~15:20 'Can you send me the plots for the lr optimization, training curves and a preliminary version of the final figure for z+ng?': (1) lr figure done (figs/zng_lr_search @4b481143c); (2) training curves of every finished trial of the eight Z+ng searches coloured by lr, one panel per network and n, with the D749 runs (LLoCa Z+2g to its blow-up), from kit_curves_zng123_search.json (CC CPU read ccj_d0b883609db5: call kit_curves.py sweep again) and kit_curves_zng_collab.json; (3) preliminary zng_collab_{lnratio,delta,mse} with each network's best trial so far per n (test scoring of the n<=3 search bests) (waits on detach zng_collab_prelim_read)
  - [29] tools/detach.py: run each detached command in its own systemd user scope with OOMPolicy=continue (systemd-run --user --scope), so a global OOM kill of one process no longer stops the caller's whole tmux scope (2026-12-03 23:31 a 4.3 GB python3 was OOM-killed and systemd stopped the tmux-spawn scope: every detached driver died with no FAIL event); blocked by the repo-reviewer backlog (loop_transfer_uudd owner's points 2-4) (waits on the repo-reviewer pass of the code backlog holding the tools/detach.py systemd-scope change)
  - [30] D792 Z+4g widening (design PASS 2026-12-04 ~16:50): on Joaquin's go for ~104 GPU-h, once trials 6/7 of zng4_slim_lr_defaults are observed stop the Z+4g driver, extend sweeps_local/zng4_lloca_lr_defaults to [4.937e-4, 4.937e-2] and zng4_slim_lr_defaults to [2.385e-4, 2.385e-2] (sweep/extend_sweep.py --n-new 500), edit both configs' search_space and n_trials 16, commit, plan target zng4_lr_widen --wall 24 --jobs 6, restart drive.py with --n-trials 16 --wave-sizes 3,3,2,3,3,2 (waits on the end of detach zng4_lr_widen2 (its DONE event): both Z+4g searches at 16 trials (relaunched 2026-12-05 20:57 from zng4_lr_widen))
  - [33] Joaquin 2026-12-07: "What is being searched in those z+ng plots? That is an absurd plot of performance vs lr, I have never seen anything like that, it's not supposed to look like that". Answer what is searched (training.lr only, single fidelity 2e5 steps, seed 42, val mu-MSE at the best checkpoint) and find why trials at nearly equal lr and the same seed differ 1.3-2.4x (n>=2) and up to 180x, bimodal ~1e-9 / ~1e-7 (Z+1g): start from the facts in the 2026-12-07 hand-off (GPU model per trial, allow_tf32 true in both base configs against D829, scatter also on one GPU model) (waits on a fresh owner (this owner closed near its context limit, 2026-12-07; the main session relaunches))
  - [35] Arm B redesigned: all 10 in-band (5.3e-3..1.14e-2) Jean Zay/CC V100 HETEROSC lrs or the 8 with a stated rule; SPLIT = an adjacent gap >10x between sorted val_loss, NO-SPLIT = no adjacent gap >3.7x and max/min within 4.8x, diverged runs apart; cost 8-10 x 6.4 h = 52-64 GPU-h confirmed by Joaquin first (waits on the design reviewer (arm B revised design, config @30be04837))
  - [36] Joaquin 2026-12-08 'can't we understand what's going on without running new trainings?': read the eval-only re-read FA-ccin2p3-8544794c (tools/eval_delta.py on the best checkpoints of the six in-band Z+1g slim trials 2268/2403/2300/2256/2319/2192, out $SCRATCH/zz_split_anatomy: per-event mu and trained sigma on val/test/train): where the high group's val mu error sits (by y_min, against sigma), then draw the split figure with zng_split_anatomy.py and hand it back (waits on FA-ccin2p3-8544794c)
  - [37] Send Joaquin the three Z+ng learning-rate figures redrawn 2x2 as sent back on 2026-12-04 (set-aside item 27, told to him 2026-12-15 as still owed); held by D902 until its release (ready)
- questions to Joaquin: none
- questions closed (2026-12-18):
  - (asked 2026-12-04) "Suprio's timing figure setup: the heads of his slim, his GPU, float32 or float64, and whether his hours are whole-run wall time?" Not a decision of his: these are facts about Suprio's runs that only Suprio has; it fed the speed comparison (our L-GATr slim at 1.65-1.80 times LLoCa's step time against his 0.95-1.01, profile FA-ccin2p3-513453b4, hand-off 2026-12-04). The study is held, so no work waits on it. When the study is released and that gap is still open, the worker drafts the four questions as a note Joaquin can forward to Suprio, and asks him only whether to send it.
- checks: design reviewed 2026-12-07: PASS (the last passed design below)
- last hand-off (2026-12-04): 2026-12-04 ~02:30. D771 Z+1g..3g lr-only searches (configs sweep/sweep_config_zng{1,2,3}_{lloca,slim}_lr_search.yaml @c1dc42933, design PASS; windows [c/3,3c], c = 2e-3 / 4e-3 / 6e-3 at n=1/2/3, same for both networks, reasons in each config header) running under driver detach zng123_lr_search3 (log ~/.local/share/ccorch/detached/20261204-011353_zng123_lr_search3.log), all 18 wave-1 trials on Jean Zay (FA-jeanzay-b1347d99 -34056bee -37d8aace LLoCa n=1; -0240e70c -bec70180 -938f236b slim n=1; -3b086971 -98b002ec -cebf3f27 LLoCa n=2; -b608c86d -27170472 -9ee38019 slim n=2; -fd651488 -f84358d3 -0f7423f8 LLoCa n=3; -80ef55e1 -ed304ece -40c39a91 slim n=3); step 25 reads them when the driver ends. Step 24 answered (finding 2026-12-04 ~01:00, profile FA-ccin2p3-513453b4): slim/LLoCa 1.65 (Z+1g), 1.80 (Z+4g); no single setting of Suprio's side reaches his 0.95-1.01 (best 1.53); excess in slim's elementwise ops, 2-head attention on xformers' k65536 kernel, Muon. Step 26 follow-up (zng_slim_speed2: slim 4 heads; slim 40/80+Adam vs LLoCa 7 heads+Adam +/- diagrams; CC V100 and Jean Zay) design PASS @64ff49ed9, script now @3690ca557 (8-head arm dropped: does not build under muP; CPU-check knobs STEP_PROFILE_ITERS/TAIL); waits on CPU launch check FA-ccin2p3-e0b611fe (earlier: 75bdfe68 OOM at batch 1024, 74118623 found the 8-head failure, baa372e1 hit 1 h on a slow htc node, every variant it reached passed), then: site pick; site submit ccin2p3 FA scripts/job_step_profile.sh --interactive --item preproc_settle --env STEP_PROFILE_SET=zng_slim_speed2 --hdr=--mem=32G --hdr=--time=01:15:00 --est-gpu-hours 0.3, and the same on jeanzay with --allow-jeanzay; read against the design's predictions (heads: ratio >= 1.57; combined additive ~1.58 / ~1.35); a CC vs Jean Zay shift is a machine effect (GPU + software stack).
  - running: driver zng123_lr_search3 (local) with 18 Jean Zay wave-1 trials; CPU launch check FA-ccin2p3-e0b611fe; Z+4g retry trials of zng4_lr_defaults_retry on Jean Zay (keep/cancel is Joaquin's open question)
  - files: sweep/sweep_config_zng{1,2,3}_{lloca,slim}_lr_search.yaml; sweeps_local/zng{1,2,3}_{lloca,slim}_lr_search/; scripts/job_step_profile.sh (zng_slim_speed2); scratchpad prof513.log (first profile log); analysis/preproc_settle/zng_collab_metrics.py for the step-25 redraw
- last passed design (2026-12-07): Joaquin 2026-12-07 16:13 'Please check what's wrong with the z+ng lr scan': the Z+1g L-GATr slim lr search splits ~100x in its objective (val mu-MSE ~1e-9 vs ~1e-7) at nearly equal lrs while the trained HETEROSC loss (val NLL at 2e5) is the same in both groups. Trained with MSE on mu for the whole run (then the same sigma stage), does the split persist across the same lrs? Arm B of the scan-cause test, revised per the 2026-12-07 ~18:40 FIX (split read as gaps between sorted values, one column, a stated trial rule).
- latest finding (2026-12-08): 2026-12-08. Step 36 read (zng_split_anatomy.py events/fig @29aa51bd7, data/zng_split_events.json, figs/zng_split_anatomy): per-event Delta = ln(|M|^2_pred/|M|^2_true) and trained sigma of the six Z+1g slim saved models (mu at the best val mu-MSE checkpoint, sigma after the sigma stage; read from each run's sigma_stage/preds_*.npz on Jean Zay, the same evaluation as the CC re-read FA-ccin2p3-8544794c: val MSE 1.1021e-7 equal in both). The high runs' saved checkpoints are 179k (lr 9.028e-3) and 175k (7.246e-3), where train is bad too (train mu-MSE 6.4e-8 / 8.0e-8 against 3-4e-10 for the low runs at 2e5); only the best checkpoint is kept, so the 2e5 state (train 5.8e-10, val 5.9e-7) cannot be read per event. At the saved checkpoints: val <Delta^2> 2.5e-9 / 3.3e-9 (high) against 2.9e-11..9.0e- ...

## pretrain_data_saving: pretraining saves target data: dataset-size scaling, fine-tuned against scratch, on the current catalog setup

- folder: analysis/data_saving/
- status: held
- question: On the current setup (big catalog, every accumulated optimization, the fixed single-fidelity DyHPO), how much target data does pretraining save at a fixed precision MSE(ln|M|^2)=1e-4: the horizontal distance between the fine-tune and the scratch L(D) curves where they cross 1e-4, for held-out tree-level targets and for one-loop targets with the tree levels in the pretraining (D360, D355, D356)?
- his words:
  - "We want to see that indeed the gap holds in this new setting, for the tree levels, and the one loops with the tree levels in the pretraining." (2026-11-10T02:08, D360)
  - "The ones that are literally constant then should be trained only on V." (2026-11-11T02:56, D377)
  - "No, we wont rerun that now." (2026-11-12T03:19, D407)
  - "And no, if we still don't see a gain, and you can't guarantee that you can properly train these networks, I see no reason to run the large data trainings" (2026-11-12T17:40, D420)
  - "Separate exponents" (2026-11-13T02:28, D441)
  - "Leave them for now." (2026-11-18T23:35, D494)
- decisions: D360, D377, D407, D420, D441, D494
- next steps:
  - [2] True step-0 zero shot for the step-6 readout (its first value is the validation one interval in, ~2% of the run; 37dd99de renamed it first_val; no step-0 mu-MSE is stored). Read the parent's mu-MSE on each target before any fine-tune step via tools/zero_shot_parent.py; grep the other readers that take val[0] as a zero shot. (ready)
- questions to Joaquin: none
- checks: design reviewed 2026-11-13: PASS (the last passed design below)
- last hand-off (2026-11-13): 2026-11-13 ~13:30. Step 6 READ, branch (d): neither the WSD parent nor the WSD fine-tune keeps the b b~ ZZ tree head start (lost-at fraction R 0.16/0.10/0.08, C 0.33/0.14/0.82, W 0.16/0.14/0.18 at D=100/316/3162); W/C best val pooled 6.0 (HIGHER, WSD parent worse), C/R 0.54 (within); C below scratch at D=316/3162 (0.59x, 0.51x). Unexplained: W at D=3162 val >> test (9.8e-6 vs 9.2e-8), other arms agree; check val worst-event share before quoting test. Divergences: W 7/24 (all lr_scale >= 1.6), C 1/24, R 2/24. Readout step6_readout.py @this commit, data @5c1b33e2, figs step6_{curves,ratio}_{a,b,c}, step6_best. Next step 6 (new): design the fine-tune warmup test (ready, not started). Step 5 template test: driver pid 807670 still running (wsd_ft d5, wideft d5, wsd_scr d5 short of 16); read lr_centre_readout.py --test tmpl2 (now reads lxplus trials too) when it ends.
  - running: detach dsave_step6_and_ttx16: driver 2 (template test, pid 807670); driver 1 (step 6) ended.
  - files: analysis/data_saving/step6_readout.py; analysis/data_saving/trial_overfit.py (driven_rows: both sites); analysis/data_saving/lr_centre_readout.py; analysis/data_saving/stage2_readout.py; data/step6_readout.json, step6_rows.json; figs/step6_curves_*, step6_ratio_*, step6_best
- last passed design (2026-11-13): Step 6 next (branch d), revised once on the reviewer's FIX (prior, outcome). The fine-tune warmup test: on b b~ > Z Z tree level (held-out cosine parent FA-ccin2p3-0d698e4b, step-6 arm C's setup: WSD fine-tune, cooldown 1/8, D423), does opening the searched fine-tune warmup range from [0.05, 0.2] to [0.05, 0.6] keep the parent's head start over scratch past the warmup's own end, and lower the search best's val? Arm L (dsave_s6cosparentlongwu_ft_bbx_zz_d{4,5,7}) against arm C (dsave_s5cosparent_ft, already run) at D=100, 316, 3162. D422's 'bad ranges' route inside the HPO (warmup is a searched ...
- latest finding (2026-12-02): 2026-12-02 (extrap_explain's stale-alpha_s scan, analysis/extrap_explain/data/stale_alphas_runs_cc.txt @68f26e311): 20 run configs of runs/data_saving/dsave_parent_* (treesin, treesin_r3/r4/r5, heldout, heldout_r3/r4/r5, heldoutthr_r5, r5beta, heldoutthrloop_r5loop, reruns, smokes) read the 278 stale 10000-row train .alphas.npy sidecars with target_physics_orders on; the size of the alpha_s error on those rows is not yet measured. Sidecars rewritten 2026-12-02; loaders now refuse a length mismatch.

## qperp_soft: qperp_soft

- folder: analysis/catalog_v3/
- status: held
- question: GPU: DlessInOrdQs short run (~1 GPU-h) and its 2to4 scoring (~0.3 GPU-h) on CC; CPU: the pool stats with Lqt
- his words:
  - "yes, you are allowed to do the gpu tests once something looks promising" (2026-10-23T18:16, D99)
  - "for now on and until I say, we won't touch daniel's catalog and the extra held out probes we made for it for this preprocessing study, we focus on the richer new catalog" (2026-10-24T22:52, D113)
  - "for now on and until I say, we won't touch daniel's catalog and the extra held out probes we made for it for this preprocessing study, we focus on the richer new catalog" (2026-10-24T22:52, D114)
- decisions: D99
- next steps:
  - [1] Adapted to catalog_v4 (D166), waits for the user's release of D114. What it was: DlessInOrdQs (the emission scales with the soft minimum, tau 0.3) short run on Daniel's catalog plus its 2->4 scoring and CPU pool stats; that ran (par. Where the cost on the new processes comes from: no gain on the GPU, 43 new 0.88 against 0.75); on catalog_v3 only the shape proxy carried the soft minimum (between s_hat and the hard minimum). The design holds with three changes: Muon at the search best (D155) in place of AdamW; catalog_v4's axes in place of Daniel's probes (the 2->4 and 2->5 scoring is part of the job's own reads, H2 and H2p5, no separate job); and the reason is sharper on catalog_v4, whose forward component and massless b put more events near the hard minimum's kinks. What would run: arm v4_dimensionless_soft_muon in scripts/job_catalog_v3_short.sh (the v4_dimensionless_muon arm with data.target_physics_dim_ref=qperp_soft), seeds 42 and 43, against the existing v4_dimensionless_muon pair: 2 runs, about 2.5 GPU-h on CC; CPU: analysis/catalog_v3/prep_shape.py ported to catalog_v4 (its training recipe and axes are hardcoded to catalog_v3), one 32-CPU job of about 3 h. Design reviewer before submission. (ready)
- questions to Joaquin: none
- checks: none recorded

## seeds: Two extra seeds at every fine-tune cell's best point (step 5)

- folder: none yet
- status: held
- question: seed batches (scripts/job_seed_batch.sh) over the 8k cells
- his words:
  - "Finish the transfer study's "Plan to finish" in docs/results.tex (sec:ladder-open), in order, without stopping to ask; every compute item is approved" (2026-10-06T00:17, D1)
  - "I told you we wont do anything with them until I tell you again" (2026-10-07T14:01, D14)
- decisions: D1
- next steps:
  - [1] seed batches (scripts/job_seed_batch.sh) over the 8k cells (ready)
- questions to Joaquin: none
- checks: none recorded

## setup_guide: repo setup guide and real config defaults for collaborators

- folder: none yet
- status: held
- question: What does a run of each kind (from scratch, catalogue pretraining, fine-tune) use, and how are data generated and runs sent, written once in the repo with every default being the actual config default, so collaborators run under our conditions?
- his words:
  - "The point is to have something in the repo we can point to that clearly defines what to do in every case, and make anything that is the default be the actual default in the configs, so that the collaborators can run things in the same conditions as us with our repo, from how to generate the data, to sending the runs, etc." (2026-12-02T20:50, D741)
- decisions: D741
- next steps:
  - [1] Compare the coordinator's size job ccj_74d387343ce4 (Slurm 65704879) with scratchpad suprio/point1.txt (sizes and the trained recipe's prebuilt line); hand back only what differs, else ROUTINE: sizes confirmed (waits on detach v4sizes74d)
- questions to Joaquin: none
- checks: none recorded
- last hand-off (2026-12-03): Suprio reply (backups/suprio_requests/2026-12-03_catalog_v4.txt): points 2 and 3 and point 1 are with Joaquin (point 1 text /tmp/claude-1000/-home-joaquin-work-FA/71602535-0955-42ad-a58f-23dc320798dc/scratchpad/suprio/point1.txt; full draft /tmp/claude-1000/-home-joaquin-work-FA/71602535-0955-42ad-a58f-23dc320798dc/scratchpad/suprio/reply_draft.txt). The coordinator confirmed point 1 against job 65704879 from the held-out group on. ONE line left to confirm: the trained group (recipes/catalog_v4_train.yaml) at 46.3 GB, 27,172 files (train 38.414, val 3.849, test 3.850, diagrams 0.143 GB, read from my job 65704782), plus whether its status line says 'pools prebuilt'. The armed one-shot read 'detach v4sizes74d' (fires about 20:53 CET) writes job 65704879's output to /tmp/claude-1000/-home-joaquin-work-FA/71602535-0955-42ad-a58f-23dc320798dc/scratchpad/suprio/sizes_74d.txt. On its event: compare that group's lines with point1.txt and hand back only what differs, else 'ROUTINE: sizes confirmed'. If it FAILs (job still running), re-arm one delayed read; a plain 'site run --job' read consumes the result and resubmits. Pushed: 75b900e86 (check_site_data --paths lists alphas files and per-part bytes, test added) and b0ebd7ff3 (README catalogue case: dimensionless inputs and target_physics_s0 1.0), both to report to Joaquin under D740. Gap found, not investigated: held-out e+e- test pool ee4_epem_cgsxwm/test does not match trunk's recipe ('not prebuilt').
  - running: detach v4sizes74d (one read of Slurm 65704879 / ccj_74d387343ce4)
  - files: /tmp/claude-1000/-home-joaquin-work-FA/71602535-0955-42ad-a58f-23dc320798dc/scratchpad/suprio/point1.txt, /tmp/claude-1000/-home-joaquin-work-FA/71602535-0955-42ad-a58f-23dc320798dc/scratchpad/suprio/reply_draft.txt, /tmp/claude-1000/-home-joaquin-work-FA/71602535-0955-42ad-a58f-23dc320798dc/scratchpad/suprio/diff_catalog_v4_lloca.txt, /tmp/claude-1000/-home-joaquin-work-FA/71602535-0955-42ad-a58f-23dc320798dc/scratchpad/suprio/diff_llmcat_lloca.txt, /tmp/claude-1000/-home-joaquin-work-FA/71602535-0955-42ad-a58f-23dc320798dc/scratchpad/suprio/ref_*.yaml, /tmp/claude-1000/-home-joaquin-work-FA/71602535-0955-42ad-a58f-23dc320798dc/scratchpad/suprio/cfgdiff.py, /tmp/claude-1000/-home-joaquin-work-FA/71602535-0955-42ad-a58f-23dc320798dc/scratchpad/suprio/sizes_cmd.txt, /tmp/claude-1000/-home-joaquin-work-FA/71602535-0955-42ad-a58f-23dc320798dc/scratchpad/suprio/read_74d.sh, tools/check_site_data.py, README.md

## storage: storage

- folder: analysis/storage/
- status: held
- question: delete 12 test and smoke dirs (5.0 GB); archive 50 pre-September lxplus-era dirs (30.6 GB) to Jean Zay STORE as tars, verify, then remove from CC
- his words:
  - "Other wise, yes, archive and delete what you proposed before" (2026-10-23T02:46, D96)
  - "can't fix jeanzay right now, so this will wait" (2026-10-24T14:35, D122)
- decisions: D96
- next steps:
  - [1] delete 12 test and smoke dirs (5.0 GB); archive 50 pre-September lxplus-era dirs (30.6 GB) to Jean Zay STORE as tars, verify, then remove from CC (ready)
- questions to Joaquin: none
- checks: none recorded

## synthetic_prior_alternatives_not_built: Synthetic prior: alternatives not built

- folder: none yet
- status: held
- question: (the user's list of 2026-10-08 and 09; paused with the direction, D43). Built as versions 2 to 6 (Sec. ): quark-generation conservation, K growing with multiplicity, vertex legality, the effective ggH vertex, the collinear limit through \langle ij\rangle, [ij] factors, spinor-helicity numerators with selection rules. Not built: initial states beyond the catalog's; quartic vertices; soft emission as an eikonal factor times a lower-multiplicity amplitude; one-loop amplitudes from scalar integrals (Sec. , plan item (5)); multiplicities well past 2\to4, where MadGraph struggles and the generator does not (Sec. ), with a cheaper symmetrisation than the permutation average. How close to real amplitudes the prior should be is still to be settled with others.
- his words:
  - "This should be recorded as a result, and this direction put on pause" (2026-10-14T16:48, D43)
  - "This should be recorded as a result, and this direction put on pause" (2026-10-14T16:48, D125)
- decisions: D43, D125
- next steps:
  - [1] resumes when the user releases it (ready)
  - [2] When the item comes back (design first, held under D125): does the sign-extension gain (par:v4_signext: 18/21 pools, 6.69%->2.91%) come from more one-loop pools or from targets that cross zero? Arms: synthetic sign-changing data, (a) in the spirit of the synthetic prior, (b) a plain sign-changing function with no loop structure, against the real sign-extension pools and the control. Joaquin, 2026-10-31. (ready)
- questions to Joaquin: none
- checks: none recorded

## threephase: threephase

- folder: none yet
- status: held
- question: three-phase training test (lowest priority): synthetic, then real data, a few processes where real data helped most
- his words:
  - "it would be interesting to split the training into 3 phases" (2026-10-14T16:48, D46)
  - "Items whose design we agreed to iterate on stop at the design and come to me before any job" (2026-10-15T12:58, D66)
- decisions: D46
- next steps:
  - [1] three-phase training test (lowest priority): synthetic, then real data, a few processes where real data helped most (ready)
- questions to Joaquin: none
- checks: none recorded

## two_loop: Two-loop amplitude datasets: what it takes

- folder: none yet
- status: held
- his words:
  - "I didn't have time to read what you sent about it, so not yet, I'll bring it back when I do. No need to keep asking. You can periodically remind me it's there in case I forget, but you don't have to bring it up on every message" (2026-11-06T04:43, D299)
- decisions: D266, D299
- next steps:
  - [1] Joaquin reads the two-loop explainer and calls go/tier and the label scheme (ready)
- questions to Joaquin: none
- checks: none recorded
- notes: hand-off, design and findings with their numbers: backups/studies_kit.txt (gitignored, KIT values)

## v3_prep_explore: the preprocessing exploration on catalog_v3 (continuous; moved from Daniel's catalog by D114, 'Keep iterating' 10-24)

- folder: analysis/catalog_v4/
- status: held
- question: The level. Open on Daniel's catalog (held): what the 43 new pay for. Proposed and held by the user (2026-10-21) until the preprocessing design settles: the full-length catalog pretraining with the adopted target, the emission scales (par.\ The emission scales in training). Open (2026-10-22, 13:30). For the user: D78 holds the catalog preprocessing until their design (the \hat s+coupling target with IDEN, colour and the diagram sum, and the shared target's blow-up at the per-process pretraining's HPs, are inputs to it); the D66 designs (decomp, loops, nonsm, threephase: bring them back to the user as the concrete designs of 2026-10-15 when they ask; D48, D44, D49, D46). The zero-shot fix is dropped until the preprocessing is settled (D86). Running: the preprocessing exploration as a continuous CPU task, on catalog_v3 since D114 moved it there (D83; item v3_prep_explore; done on catalog_v3: the few-shot calibration, par.\ The context vector's K-shot fits on catalog_v3, and the shape proxy per target, par.\ The shape proxy on catalog_v3; queue: the signed-data check, sampling sensitivity, then new ideas). Held (D78): dancat_ext, catalog_global. Left on CC from my tests, not deleted: zz_memprof, zz_memmap_*, zz_ema_ckpt_*, zz_step_profile_*, zz_catalog_norm_smoke_*, zeroshot_*.
- his words:
  - "send the A against B, and while that runs, keep working on this" (2026-10-22T03:20, D83)
  - "Yes, run that hybrid test then." (2026-10-25T18:40, D129)
  - "Yes, run those two pretrainings blending emission scales" (2026-10-25T22:55, D135)
  - "Yes, run that test." (2026-10-26T19:32, D165)
  - "let's put things on hold for a bit" (2026-10-26T22:04, D170)
  - "you can resume work on all items we paused before almost running out of weekly tokens" (2026-10-29T05:07, D175)
  - "Yes, of course delete those working dirs, and make the change so that they get deleted once they are not needed anymore" (2026-10-29T19:06, D182)
  - "Okay, yes to both" (2026-10-30T17:21, D195)
  - "Good to see progress being done, I think for now the result that adding more examples helps the changing sign datasets stays as that, a result, unless you believe adding them to the catalog would help in investigating other effects in the future." (2026-10-30T23:09, D199)
  - "Yes, do b), we eventually want to do a" (2026-10-31T03:37, D216)
  - "So right now, we let things that are running finish, but nothing else gets done except two things: The catalog4 + pp beams mixtures, smart sampling arm, we see the results of the mixtures, we see using the het loss the places where the network is uncertain, and decide what to do then, but nothing more than that." (2026-10-31T04:23, D222)
  - "The preprocessing exploration comes back, but of course moves to catalog 4 now." (2026-11-04T18:44, D267)
  - "Yes, continue, I stopped you to say something" (2026-11-04T18:49, D271)
  - "Please keep the longer training and everything else that was held well noted, we will keep them on the back burner for now since I was asked to shift gears slightly, make sure nothing of what we've been doing is lost before we move on, any open threads, non discussed results, the current state should be well kept, and if in a few days I ask you to remind me what we were doing, you should answer as if I was asking you right now." (2026-11-09T19:53, D333)
- decisions: D83, D129, D135, D165, D170, D175, D182, D195, D199, D216, D222, D267, D271, D333
- next steps:
  - [10] (b) more 6-particle training pools in the held-out multiplicity cells (D216), on catalog_v4. Done: MadGraph existence (125 of 147), held-out-family children dropped (97), v4 strings 97/97 and class check FA-ccin2p3-11fbcd25 (analysis/catalog_v4/data/multext_classcheck.json @cb7de89a): 3 dropped as members of a held-out class (v4_ddx_mupmumvmvmx with H2 v4_ddx_epemvevex; v4_epem_ssxvmvmx with H1 v4_epem_bbxvmvmx; v4_us_sssxu with H1 v4_ub_bbbxu), 94 kept (6qq 42, 6bq 20, 6ee 13, 6qg 8, 6bb 6, 6gg 3, 6bg 2), recipes regenerated @f6c378ec (14 classes of two candidates each, both members kept as the catalog keeps a class). Waits on catalog_coverage's step 49 (the envelope redesign of catalog sampling, to Joaquin): then the recipes re-written at that sampling, generation probe, generation, sidecars, alphas; one arm in the catalog_v4 het setup at share 0.25 (1e4 per process, 4264 steps) against the het share-0.25 arm (FA-ccin2p3-f0156d88/df858d33) rerun at the arm's commit as matched control, the het control pair FA-ccin2p3-87ea24d0/321a3de2 beside, seeds 42-45, read on H2 absolute zero-shot MSE (D274) with multext_compare's r beside; design, review, GPU-h before submission. (waits on catalog_coverage step 57 (the multichannel candidate draw, D288) settling the catalog sampling the 94 pools are generated at)
- questions to Joaquin: none
- checks: design reviewed 2026-11-04: PASS (the last passed design below)
- last hand-off (2026-10-31): Held for the weekend by D220. Option (c) closed: par:v4_kshot_spread written and committed (a0e0dfa9, 6c43e0ef, clarification bf4582db; verify_claims 0 problems). Option (b): MadGraph existence check FA-ccin2p3-52345dd6 done (E3223 acked): 125 of 147 candidates exist (22 gg->colourless(+h) have no tree); checked.json fetched to analysis/catalog_v4/data/multext_checked.json; 28 dropped as children of held-out families (v4_bbx_ccx, v4_ddx_wpwm, v4_bbx_gg), 97 kept (6qq 44, 6bq 20, 6ee 14, 6qg 8, 6bb 6, 6gg 3, 6bg 2), fewer than the design's 147 and gg only +3: to report to Joaquin as a difference from the design. Entries, recipe and class-check recipe written and committed at 07f2e008 (repo-reviewer passed). NOT submitted: the v4 string and class check job scripts/job_catalog_v4_multext_check.sh (CPU 16 cores, 12 h; target multext_check recorded 12 h x 1). On release: site sync ccin2p3 FA --allow-dirty (dirty files are other agents'; shape_gap.json and tree_levels_mult_cand.json differ only by float noise), site pick FA --jobs 1 --gpus 0 --cpus 16 (offered lxplus; CC has MG5 3.7.0 used by the existence check, so check MG5 on lxplus or route to ccin2p3 htc), submit with --item v3_prep_explore, plan run, plan wait step 8. Then the reader rejecting any class with an H1/H2/H3 member, generation probe (job_catalog_v4_regen.sh V4REGEN_RECIPES=recipes/catalog_v4_multext.yaml), build, sidecars, alphas, arm v4_dimensionless_muon_multext + matched controls, seeds 42-45 (step 8 text still says 42/43), 28 GPU-h.
  - running: nothing
  - files: recipes/gen_catalog_v4_multext.py, recipes/catalog_v4_multext_processes.yaml, recipes/catalog_v4_multext.yaml, recipes/catalog_v4_multext_classcheck.yaml, scripts/job_catalog_v4_multext_check.sh, analysis/catalog_v4/data/multext_checked.json, mg5_pipeline_final.py, recipes/gen_catalog_v3.py
- last passed design (2026-11-04): Step (a) on catalog_v4 (D216 'we eventually want to do a'; D267), on both of its axes: does more capacity (width 8 -> 16 -> 32 at 4264 steps) and does longer training (16x = 68224 steps against 4x = 17056 steps, width 8) narrow the held-out multiplicity gap, i.e. lower the 218 H2 (6-particle, held-out) pools' zero-shot MSE relative to the training floor of their cells, or do held-out and training pools gain by the same factor? Yes on either axis: that axis is a lever on the gap and catalog_coverage's width/length choice for the full pretraining carries (a). No on both: (b) more 6-particle trai ...
- latest finding (2026-11-09): PARKED 2026-11-09 by D327/D328 (Joaquin shifted gears; nothing to run until he resumes; answer 'what were we doing' from this). State unchanged since 11-05: step 10 (more 6-particle training pools in held-out multiplicity cells, D216, 94 pools kept, recipes @f6c378ec) waits on catalog_coverage's sampling being settled (the 1301-class regeneration), then generation and the share-0.25 arm against its matched control. Sign-head search sweep ended (20 of 20). Nothing running.
- notes: fig:v3_prep_shape

## warm_start: Warm start from a pretrained model against pretraining from scratch, for a new change

- folder: analysis/catalog_v4/
- status: held
- question: When a change to the setup is good and allows it, does warm-starting from an existing pretrained model with a short retraining under the change match pretraining from scratch with the change, and at what fraction of the compute? (short runs, D282)
- his words:
  - "So I'd like to test an idea first. If we find a change that is really good, and the change allows it, could we take a pretrained model and warm start from that, and only do a short retraining with the new change? and how would that compare to doing the pretraining with the new change from scratch? Of course let's test this with short runs" (2026-11-04T21:07, D282)
  - "In general it seems like the changes are all able to be added after the fact with this method, more or less, we just need to fix the mechanism of how we warm start, so I wouldn't run more tests checking different changes until we refine what we are doing first." (2026-11-06T19:52, D307)
  - "In general it seems like the changes are all able to be added after the fact with this method, more or less, we just need to fix the mechanism of how we warm start, so I wouldn't run more tests checking different changes until we refine what we are doing first." (2026-11-06T19:52, D313)
  - "Please keep the longer training and everything else that was held well noted, we will keep them on the back burner for now since I was asked to shift gears slightly, make sure nothing of what we've been doing is lost before we move on, any open threads, non discussed results, the current state should be well kept, and if in a few days I ask you to remind me what we were doing, you should answer as if I was asking you right now." (2026-11-09T19:53, D332)
- decisions: D282, D307, D313, D332
- next steps:
  - [9] Joaquin's answer to lifting D307 (asked 2026-11-07T06:09); write-up of step 15 is committed (7bd323c3, par:v4_warm_start_wsd_match) (ready)
  - [10] Notes-editor finding (review 11-09): par:v4_warm_start_wsd_match takes the restart as the recipe against its own pre-read 5% band rule, which picks the branch on share 0.50 (restart/branch PP4 0.949 [0.929,0.969], EE4 0.907 [0.839,0.980]). Fix the text to the pre-set rule: the recipe sentence names the branch; the restart's better read is reported as a post-hoc observation. Waits on the D322 hold's release. (ready)
- questions to Joaquin: none
- checks: design reviewed 2026-11-07: PASS (the last passed design below)
- last hand-off (2026-11-07): Step 15 read (finding 2026-11-07): under a matched WSD schedule the warm start MATCHES the change from scratch at 1/8 of a pretraining: WSD final model, default restart, share 0.50, 533 steps: R(warm/B_wsd) PP4 0.802 [0.744,0.860], EE4 0.940 [0.827,1.058]; the branch on share 0.50 0.845/1.022 MATCH; restart over branch 0.949/0.907 (restart better, chosen; outside the 5% band in its favour, stated). WSD from scratch is no better than cosine on the reads (0.973/0.975). Steps 13 and 14 written up (par:v4_warm_start_optstate, par:v4_warm_start_fixes @3abe9aa7, notes-editor PASS). NEXT: write step 15 up after par:v4_warm_start_fixes with src/claim lines (warm_wsd and plot_ws_fixes.py --s15 at 1d49c55c, keys arms.wsdfinal_default50.PP4.R etc.; the last {...} line of each), notes-editor review, then the recipe to Joaquin with the D307 lift request.
  - running: none
  - files: analysis/catalog_v4/mixture_ab.py (S14, S15, warm_single, warm_wsd); analysis/catalog_v4/plot_ws_fixes.py (default and --s15); analysis/catalog_v4/data/warm_start_S14.json, warm_start_S15.json; figs/ws_fixes, figs/ws_wsd_match; scripts/job_catalog_v3_short.sh arms v4_het_control_wsd, v4_het_wsx_*, v4_het_default25_wsd; read script <scratchpad>/read7.sh
- last passed design (2026-11-07): Step 15 (D319, single seed D315): the step-14 warm starts from the WSD-trained parent read BETTER than the cosine parent's restart mainly because the WSD parent is itself better (its final model at the default restart 0.759/0.832 of the control; validation loss at 4264 -2.909 vs -2.858), so the from-scratch reference B (share 0.25, cosine) is no longer matched. Under the WSD schedule throughout, does the warm start at k=533 (1/8 of a pretraining) match the C1 change pretrained from scratch with the same WSD schedule? And does the simplest WSD recipe, the WSD parent's final model at the default ...
- latest finding (2026-11-09): PARKED 2026-11-09 by D327/D328 (Joaquin shifted gears; nothing to run until he resumes; answer 'what were we doing' from this). State: WSD parent + default restart on share 0.50 for 533 steps matches from scratch (MSE ratio pp 0.80, e+e- 0.94, bar 1.35; cosine was 1.33/1.51), one seed, written up par:v4_warm_start_wsd_match @7bd323c3; WSD from scratch is not better than cosine (probe ratio 0.97, best val -2.828 vs -2.911) though the het parent pair went the other way (-2.909 vs -2.858). Open: (a) Joaquin's lift of D307 (no change tests until the warm start is fixed) with this recipe, asked, not answered (his D326 used the study to continue the largest run instead); (b) the notes-editor's finding: the write-up takes the restart as recipe against its own pre-read rule (which picks the branch ...

## zng_uq_benchmark: Our model on the Z + n gluon UQ datasets (Zenodo 16793011)

- folder: analysis/zng_uq/
- status: held
- question: How does our latest setup (emission-scale target, HETEROSC, mu-P LLoCa), from scratch and fine-tuned from a pretraining, compare with the networks of lloca-experiments-uq (branch uq) on q qbar -> Z + 1..4 g: median |Delta| against multiplicity, the |Delta| distribution on Z+4g, and the pulls?
- his words:
  - "We for sure want some trainings from scratch on them with our latest setup, emission scales and so on, but also a fine tuned case" (2026-11-17T10:54, D477)
  - "I don't really think those are the two options, we already saw that similar runs usually have the same optimal HPs, I'm sure we have similar runs to these that were optimized at some point, just take the HPs from there." (2026-11-17T11:33, D478)
  - "No, we don't train their networks, it's fine. Just please send the runs now we need this quick" (2026-11-17T12:19, D480)
  - "by 1 I meant lloca alone" (2026-11-17T15:32, D481)
  - "I want runs with both, HP search of ours, and his batchsize, lr, etc" (2026-11-17T15:46, D485)
  - "I don't see a reason to do more seeds now." (2026-11-18T23:35, D492)
  - "To understand what we are doing, I'd like to continue with these tests, but let's be smarter about it. If you believe that the ~400 epochs regime is what's making a difference, then in order to make tests cheap, go with less data, say 1e4 points." (2026-11-20T01:46, D508)
  - "We are still figuring out what's the problem with fine tuning, so nothing for this yet." (2026-11-24T13:41, D538)
- decisions: D477, D478, D480, D481, D485, D492, D508, D538
- next steps:
  - [4] Stage 2 per D483 only ('And add the ladder + star up to 5x10^5'): ladder+star fine-tunes from the new W parent FA-ccin2p3-47e14eae up to D=5e5, read against the existing from-scratch results; size it and bring the cost before submission (the 9 D x 4 n scratch-search design is withdrawn) (waits on D538's hold being lifted, then on the W parent's repair, see questions closed)
- questions to Joaquin: none
- questions closed (2026-12-18):
  - (asked 2026-11-17) which DyHPO search to run for the Z+ng setup, (a) per multiplicity ~61 GPU-h, (b) Z+4g only ~33 GPU-h, (c) neither, as a budget question above 30 GPU-h. Superseded: the searches went ahead under his later words "maybe extending a bit the HPO would be smart" (2026-11-20T14:48, D514), all four ended (hand-off 2026-11-24); GPU cost is no longer asked, "1. Until I decide, yes don't ask for costs. Do tell me the costs" (2026-12-09T12:36, D926); and the study is held by "We are still figuring out what's the problem with fine tuning, so nothing for this yet." (2026-11-24T13:41, D538).
  - (asked 2026-11-19) the W retrain of the ladder+star parent: rerun once at half the peak lr (a one-HP change, D241), drop the W, or a DyHPO sweep. Its premise was wrong: the W was asked for, "The W offshellness should be added as it was supposed to before we run anything else." (2026-11-20T01:46, D506), so dropping it is not an option. The study is held by D538 (above), so nothing waits on it now. When D538 is lifted, the worker brings the instability (training het. loss from about -5 to above 0 between steps 25000 and 55000, median grad norm about 1e6, 24 skipped non-finite steps, 27x the old finale's 28-process geometric-mean val MSE) with D241's choice: a DyHPO sweep of the parent setup with the W, or his yes to the single half-lr rerun (~8 GPU-h); step [4] uses this parent and waits on that.
  - The two questions as asked:
    - (2026-11-17) GPU budget: 33 to 61 GPU-h above 30 with no decision covering it. Joaquin, our 8 Z+ng runs are not well trained: 7 of 8 fail the curve test (the mu-MSE sits on a ~1e-3 plateau at lr 6.55e-3 for 10k steps, then training drops 10-300x below validation in the WSD cooldown), and on Z+4g they are 4-6x worse in MSE of ln|M|^2 (2.4e-3 scratch, 1.5e-3 fine-tuned, at 5e5 events) than our earlier searched u u~ > Z+4g scratch run at 1e5 events (3.9e-4; older setup, MSE loss, lr 1.5e-3). The HP source (kit_hpo_uug_T, ee->uug at 1e5 events and 1,831 steps) does not carry to Z+ng. A DyHPO search for this setup (template coupled space, 12,500 steps, 5e5 events, 8 trials) is the fix; which one: (a) one search per multiplicity, then the fine-tunes at each choice, ~61 GPU-h, ~8 h wall; (b) one search on Z+4g only and its HPs for all 8 runs again, ~33 GPU-h, ~10 h wall; (c) neither, report the current runs flagged.
    - (2026-11-19) Scope: a one-HP change (the peak learning rate) of the W retrain, which D241 keeps for your yes. The retrained ladder+star parent (with the W boson added to its propagator list, a change you did not ask for) trains unstably at peak lr 3.8e-3: its training het. loss climbs from about -5 to above 0 between steps 25000 and 55000, its median grad norm reaches about 1e6 against the first parent's 1e2-1e3, with 24 skipped non-finite steps (zng_parent_stab); it ends 27x above the old finale on the 28-process geometric-mean val MSE, against the first parent's 6.6x. Proposal: rerun it once with the peak lr halved to 1.9e-3, everything else equal (~8 GPU-h on lxplus), read against the first parent and the old finale on the same pools. Yes, or would you rather drop the W (back to the first parent, u d~ -> e+ nu g unlearned), or run a DyHPO sweep of the parent setup with the W?
- checks: design reviewed 2026-11-24: PASS (the last passed design below)
- last hand-off (2026-11-24): 2026-11-24 ~05:30 UTC. Step 3 (D514 extension) read except one score: all four searches ended. Choices: Muon b128 hp0078 replaces trial_0950 (three seeds 0.00888/0.01048/0.00887, mean 0.00941 vs 0.0197, 2.09x; window [2.7e-4,3.3e-2] bracketed, log position 0.735, trials above worse 3.6-9.8x); Adam b2048 hp0775 1.07x (choice stands); Muon b2048, Adam b128 unchanged. v2 ratios (three-seed means): Muon batch 6.69 [5.53,7.54] (v1 3.20), Adam batch 1.28, opt b128 0.17 (v1 0.35), G 1.12 (unresolved). Reference sent to finetune_mechanism as a finding (with a correction). NEXT when FA-ccin2p3-5431deeb ends: benchmark.py d507collect --v2 then d507fig --v2 (@1de9d796; refuses until hp0078 is scored) -> zng_d507 v2 beside v1 (@0d2064b7) with changes listed (Muon b128 cell trial_0950 -> hp0078), look at it once, check_caption, write-up in docs/results.tex with % src/% claim. Step 4 held on Joaquin's GPU-budget question (asked 2026-11-20).
  - running: FA-ccin2p3-5431deeb: test scoring of hp0078 (job_kit.sh KIT_SCORE_ONLY=1 KIT_SCORE_DIR=runs/tp_zng_d1e4_muon_b128_zgggg/trial_0078, args kit_uq_zgggg__me2 500000 12500 A, code @18ffa0ce, 1 h limit).
  - files: analysis/zng_uq/benchmark.py (d507collect/d507fig --v2 @1de9d796), analysis/zng_uq/data/{d507_v2.json,d507_search_v2.json}, analysis/zng_uq/seed_chunks/d514_muon_b128_hp0078_s{43,44}.txt @2feab608, sweep/sweep_config_tp_zng_d1e4_*_zgggg.yaml (muon_b128 @df7c957a), sweep/dyhpo/hpo_method.py + sweep/dyhpo_sampler.py (fold start-up fix @ab6215d5), tools/plan.py (sweepends site key @170183dd)
- last passed design (2026-11-24): D514 (Joaquin 2026-11-20: 'maybe extending a bit the HPO would be smart'), the passed 2026-11-20 design continued, revised after the 2026-11-24 FIX: do the D507 ratios (G, batch per optimiser, optimiser per batch) hold when each search has 8 guided trials beyond its first 8, is the Muon b128 optimum bracketed by a window whose top is raised again, and is that cell's new best (hp0078) a seed-robust replacement of trial_0950? Owed: (a) 3 guided trials each in the Muon b128 and Adam b2048 searches, repairing the 3 trials of each that re-ran the CC random start-up points (sampler defect fixed @ab6 ...
- latest finding (2026-11-24): 2026-11-24 step 3 done (D514). hp0078 scored on CC (FA-ccin2p3-5431deeb, job_kit.sh KIT_SCORE_ONLY=1 KIT_SCORE_DIR=runs/tp_zng_d1e4_muon_b128_zgggg/trial_0078 @18ffa0ce): test median |Delta| 0.047 (trial_0950 was 0.072). zng_d507 v2 (benchmark.py d507collect/d507fig --v2 @ef6ecbed, data/d507_v2.json, d507_read_v2.json; d507fig now prints its JSON on one line so verify_claims can read it). Three-seed best val MSE(ln|M|^2) ratios [range over seed pairings]: Muon batch 2048/128 6.69 [5.53,7.54] (v1 3.20), Adam 1.28 [0.79,2.17], Muon/Adam b128 0.17 [0.13,0.27] (v1 0.35), b2048 0.88 [0.68,1.24], G 1.12 [0.85,1.70] unresolved. Test median |Delta| seed 42: Muon128 0.047, Adam128 0.114, Adam2048 0.136, Muon2048 0.141; test Muon/Adam b128 0.41. Design outcome: protocols unresolved at 1e4; batch doe ...

## bigrun_open: the 448-process big run: open items

- folder: none yet
- status: not started (moved verbatim from docs/results.tex sec:bigrun-open at a598c21ad, 2026-12-18; no worker)
- his words:
  - none recorded with this hand-off (any quoted inside it are kept there)
- question: the open items of the hand-off below, as written there
- hand-off (LaTeX as it stood in docs/results.tex):

```latex
\subsection{Hand-off: open items}\label{sec:bigrun-open}
Two structural problems cap what any feature set can do about the $\sim\!50$ stuck processes of
Table~\ref{tab:bigrun_census}; both are actionable and neither has been tested \emph{on the
big run}:
\begin{itemize}
  \item \textbf{Resonance-aware generation} (data-side fix for Principle~\ref{prin:needle}).
  Uniform-$\sqrt s$/flat-phase-space sampling starves the pole regions. The sampling question
  itself was taken up, on single processes, by the divergence line of Sec.~\ref{sec:divergences}:
  the antenna and ``democratic'' base samplers, the coverage-versus-emphasis result, and the
  $\sigma$-steered on-the-fly generation of Sec.~\ref{sec:div-sampling} are that thread's
  follow-up, and the $ee\to u\bar u$ $Z$-resonance study there is the same needle as
  Principle~\ref{prin:needle} cured by generation rather than resampling. What remains open is
  carrying it into the $448$-set recipe, in increasing invasiveness: drop or window the redundant
  plain wide-range $2\!\to\!2$ sets (their physics is covered by the scan variants);
  importance-sample $\sqrt s$ around poles at generation time; for the internal-invariant-mass
  needles ($4\ell$, $WWb\bar b$, $\mu\mu\tau\tau$), resonance-aware phase-space sampling
  (\`a la MadGraph channel mapping), the only real cure.
  \item \textbf{Taming the $1/\mathrm{MSE}$ gradient weight} (optimizer-side fix for
  Principle~\ref{prin:gradcomp}). The crudest form, the plain arithmetic mean, is tested at
  twelve processes and recovers the stuck one (Table~\ref{tab:agg_ab}). The floored variant
  $\frac1P\sum_p\log(\mathrm{MSE}_p+\tau)$, which caps a converged process's weight at
  $1/\tau$ and keeps the geometric mean above $\tau$, is implemented
  (\code{training.loss\_aggregation\_tau}, training loss only); at twelve processes and
  $\tau=10^{-4}$ it does nothing (Sec.~\ref{sec:catalog}, Table~\ref{tab:agg_ab}), and the
  catalog sweep now searches $\tau\in[10^{-3},1]$ (Sec.~\ref{sec:catalog-open}). The
  decisive check at the $448$ scale, whether $ee\,\gamma\gamma$'s late-training collapse
  disappears at otherwise-identical HPs, is still open.
\end{itemize}
```

- next steps:
  - [1] each item of the hand-off above (not started; no request of Joaquin's names one yet)
- questions to Joaquin: none
- checks: none recorded

## div_open: behaviour near amplitude divergences: open items

- folder: none yet
- status: not started (moved verbatim from docs/results.tex sec:div-open at a598c21ad, 2026-12-18; no worker)
- his words:
  - none recorded with this hand-off (any quoted inside it are kept there)
- question: the open items of the hand-off below, as written there
- hand-off (LaTeX as it stood in docs/results.tex):

```latex
\subsection{Hand-off: open items}\label{sec:div-open}
Genuinely-unfinished / future work for this line (the completed findings are the subsection above):
\begin{itemize}
  \item \textbf{Disentangle data from compute in the saturation result.} The $\sigma$-tail floor is flat
    in the data budget, but every run held the step count fixed at $4000$, so more data meant less
    optimisation per event and the two axes are confounded (see the saturation paragraph). Two clean
    follow-ups: (i) a \emph{fixed-epoch} sweep (scale \code{total\_steps} with $N$ so every event gets the
    same number of passes): if the floor then falls with $N$, the constraint was compute, not data;
    (ii) a \emph{capacity} axis at fixed data (vary \code{num\_heads}): if the floor falls with width,
    that confirms ``grow the model'' as the right response to a floored tail, which is currently an
    inference rather than a measurement. Cheap: the runs are ${\sim}13$--$45$ min each.
  \item \textbf{The $\mu$P-LLoCa $\sigma$-head subset is now on \code{jeanzay}} (cherry-picked, not a
    full \code{heterosc} merge): the $2$-channel (mean, softplus $\sigma$) HETEROSC output head with
    \code{detach\_sigma\_backbone}/\code{sigma\_after\_pool}, used by the steering loop above. Cosmetic
    left-over from the wider \code{heterosc} branch, if ever merged: the HETEROSC validation
    ``combined'' display still prints $0$ via the geometric mean, which is harmless since training and
    checkpoint selection use the arithmetic mean.
  \item \textbf{Seed-replicate the massive final state, and find a process carrying all three
    limits at once.} The $b\bar b g$ result above (Fig.~\ref{fig:l2_bbbarg}) is single-seed; a
    $3$-seed repeat would firm the magnitudes, though the sign and the region-ordering are what the
    claim rests on. Still missing is a single process carrying soft, collinear, and resonant
    structure simultaneously, which is the sharpest available test of whether one $\sigma^\gamma$
    knob can budget across three competing extremes rather than two.
  \item \textbf{The \emph{cheap} epistemic approximations, and a seed-replicated confirmation}
    (full-network Bayes-by-backprop lost; see the ``ranking'' principle above).
    Two loose ends. (i) The Bayesian network was the most expensive way to get an epistemic $\sigma$; the cheap
    approximations were never tried: \textbf{MC-dropout} and a \textbf{Laplace/last-layer} posterior are
    $\approx$free (no $2\times$ parameters, no training under weight noise, so they should \emph{not} pay
    the Bayesian network's point-accuracy penalty), and a \textbf{deep ensemble} ($k\times$ training) is the quality ceiling.
    Since the diagnosis was ``the Bayesian network's accuracy loss, not its ranking, is what sinks it'', an epistemic
    $\sigma$ that costs \emph{no} accuracy is the obvious next probe: does it keep the
    $\rho\!\approx\!0.2$ ranking without the penalty? (ii) The Bayesian-network verdict rests on single-seed trials with
    $5$--$8\%$ gaps, comparable to seed scatter; $3$ seeds at the swept optimum would firm ``loses to the
    het head'' from suggestive to settled. Also untested: the claimed \emph{annealing} property, that epistemic
    $\sigma$ should \emph{shrink} as coverage improves, giving a natural stopping signal the point head lacks.
\end{itemize}
```

- next steps:
  - [1] each item of the hand-off above (not started; no request of Joaquin's names one yet)
- questions to Joaquin: none
- checks: none recorded

## prior_open: priors and representations (planned, not started)

- folder: none yet
- status: not started (moved verbatim from docs/results.tex sec:prior-open at a598c21ad, 2026-12-18; no worker)
- his words:
  - none recorded with this hand-off (any quoted inside it are kept there)
- question: the open items of the hand-off below, as written there
- hand-off (LaTeX as it stood in docs/results.tex):

```latex
\section{Hand-off: priors and representations (planned, not started)}\label{sec:prior-open}
Planned next directions, collected while the Jean Zay results were unreachable (CC-IN2P3
migration, September 2026). They come from two external lines of work read against what this
project has already tested: LLM-conditioned event generation (arXiv:2606.23791, Bahl, Plehn,
Schiller, Sivagnanalingam) and the synthetic-prior tabular foundation models TabICL/TabICLv2
(arXiv:2502.05564, arXiv:2602.11139, Qu, Holzm\"uller, Varoquaux, Le Morvan). Already taken
from the first and therefore \emph{not} listed again: the graph-transformer diagram encoder
(Sec.~\ref{sec:levers}, dropped in-distribution at $448$ datasets), the descriptive
particle encoding (Principle~\ref{prin:zeroshot}), continuous mass conditioning, and the
fine-tune data-efficiency protocol (Sec.~\ref{sec:transfer}).

The organising question is \textbf{which kind of prior helps amplitude regression}: none,
physics (our pretraining), language (a pretrained LLM), or a synthetic function class (a
PFN-style prior). Every arm below is evaluated the same way, on one held-out process, as a
curve of $\vlnr$ against fine-tune events, with the seed bands of Sec.~\ref{sec:transfer}.
\begin{enumerate}
  \item \textbf{Pretrained LLM backbone, three arms.} (a) Qwen2.5-0.5B partially fine-tuned
    as in arXiv:2606.23791 (frozen copy of the weights for the text tokens, trainable copy for
    the momentum tokens and the event token, KV cache of the frozen prefix; their CFM head
    replaced by our regression head on standardised $\log|\mathcal{M}|^2$); (b) the \emph{same}
    architecture from random initialisation, the control that isolates the language prior from
    the size of the transformer; (c) $\mu$P-LLoCa physics-pretrained, i.e.\ the existing
    transfer arm. Practicalities: no bf16 on V100 (fp32 or fp16 with loss scaling; the trainable
    0.5B copy with Adam state is ${\sim}8$\,GB in fp32), $\mu$P does not apply so $\eta$ goes
    through DyHPO, Lorentz equivariance is given up on purpose, and the final LayerNorm of the
    LLM is reset to unity as they do. This is the expensive item and deserves its own worktree.
  \item \textbf{Frozen LLM as a process-text encoder for LLoCa (cheap first step).} Embed the
    \code{in-interm-out} string (\code{e+ e- > [z, a] > u u~ g}) once per process with a frozen
    Qwen, cache the vector, and feed it through the \code{d\_diag} slot in place of the diagram
    encoder's $E(\text{process})$. Zero cost in the training loop; tests the paper's headline
    modality (their text $\approx$ edge-list on hold-outs) without touching the backbone.
  \item \textbf{Re-judge the diagram channel on the question it was built for.} The paper's
    diagram gain is not in-distribution (${\sim}0.01$ AUC, matching our ``static conditioning
    buys nothing'') but hold-out zero-shot and ${\sim}500\times$ fine-tune data efficiency.
    Our drop decision (Sec.~\ref{sec:bigrun}) used the converged in-distribution bulk only. One
    A/B: zero-shot and fine-tune-size curves with \code{use\_diagrams} on/off on a held-out
    process. The code exists.
  \item \textbf{Structured hold-out taxonomy.} Our zero-shot evidence is two processes. With the
    $448$-process catalog, hold out by the symmetry probed (their Table~1): flavour and isospin
    degeneracy, $e/\mu$ universality, Higgs self-coupling, quartic gauge topologies, $\tau$
    Yukawa. Gives a map of which structure transfers instead of one number. Recipe design is
    CPU-only and can be done now; evaluation needs a pretrained model. Sharpest sub-case: their
    embeddings transferred PDF-driven shape but not the matrix-element-driven threshold; for us
    the matrix element \emph{is} the target, so novel-vertex hold-outs are the decisive test.
  \item \textbf{TabICLv2 as a zero-training baseline.} An amplitude dataset is a table
    ($4n$ momentum components, property vectors, \code{amp\_orders} $\to$ $\log|\mathcal{M}|^2$;
    ${\le}100$ features, $10^4$--$10^6$ rows, inside its $10^6\times500$ envelope). Inference
    weights are public, prediction is one forward pass with the training table in context, no
    gradient step. Expected to lose badly on precision (a generic SCM prior knows nothing of
    poles or Lorentz structure, and outputs 999 quantiles tuned for RMSE-level noise) but it is
    the natural competitor in the few-hundred-event regime where the transfer curves live.
    Also a curious zero-shot test if several processes are concatenated into one table with
    the property vectors as features.
  \item \textbf{Synthetic-amplitude prior (the novel one).} The PFN idea transferred to
    physics: pretrain $\mu$P-LLoCa on unlimited \emph{fake matrix elements}, random rational
    functions of Mandelstam invariants with random pole positions and widths, random polynomial
    numerators in the spin-sum style, random masses and multiplicities, Lorentz-invariant by
    construction and with the right singularity structure but no real process behind them; then
    fine-tune on real processes. Tests whether what transfers from the $25$/$448$-process
    pretraining is physics or merely ``smooth function of invariants with poles'', and removes
    MadGraph from the pretraining loop entirely. The generator is a CPU script and can be
    written and validated before any GPU budget is allocated.
  \item \textbf{Smaller items.} Their long-pretraining schedule (grow the per-process pool
    mid-run, resample per epoch, cosine tail) captured a resonance the short schedule never did
    and bears on the data-versus-compute item of Sec.~\ref{sec:div-open}. Their frozen-plus-
    trainable-copy fine-tune is a PEFT variant absent from the \code{fine\_tune} block (LoRA,
    EWC, freezing, layer decay). Separate per-diagram prefix tokens instead of the pooled
    readout ranked last: they found pooled marginally better.
\end{enumerate}
Suggested order given the compute situation: 2, 3, 4 need only the small recipes we can
generate here plus a modest pretraining; 5 needs no training at all; 6 starts as a CPU
generator; 1 waits for a compute plan.
```

- next steps:
  - [1] each item of the hand-off above (not started; no request of Joaquin's names one yet)
- questions to Joaquin: none
- checks: none recorded

## catalog_open: generating the catalog: open items

- folder: none yet
- status: not started (moved verbatim from docs/results.tex sec:catalog-open at a598c21ad, 2026-12-18; no worker)
- his words:
  - none recorded with this hand-off (any quoted inside it are kept there)
- question: the open items of the hand-off below, as written there
- hand-off (LaTeX as it stood in docs/results.tex):

```latex
\section{Hand-off: generating the catalog}\label{sec:catalog-open}
\code{catalog\_v2} (Sec.~\ref{sec:catalog}) is generated (train, scan, hold-outs); the first
pretraining wave (Sec.~\ref{sec:catv2-census}) leaves these decisions before the next one:
\begin{itemize}
  \item \textbf{The 3\,TeV block of \code{ee4\_epem\_cgsxwm} (2026-10-30, open).} Its runs stop short at
    $3$\,TeV whatever the gridpack, and no smaller run size passed the run-size probe (Par.~\ref{par:v4_short_runs}); the
    complete-run reference is itself selected. How the block is made, keeping every energy, is Joaquin's call; the
    mixture check over the rebuilt pools waits on it.
% allow: 3 because it is the beam energy in TeV
  \item \textbf{The 13\,TeV pp pools at catalog\_v4's physics (2026-10-29, in progress).} The regeneration
% allow: 13 because it is the beam energy in TeV, a setting
% allow: 8 124 4600 because they are the job design's part count, part size and estimated core-hours, settings
% allow: 433 because it is the count of reused pools fixed by the passed design, a setting
    (8 part recipes \code{recipes/catalog\_v4\_pp\_part<k>.yaml}, 124 processes each, prefix \code{pp13v4\_},
    about $4600$ core-hours, CPU only) goes to lxplus while CC-IN2P3 is not used. lxplus's Python environment now
    runs (python and torch import there, checked by \code{site env}); \code{sites/setup.sh --verify} still refuses the
    site because the catalog\_v3 training pools are not on it, a check that does not concern a pp generation job.
    Nothing is submitted yet. Next: make the verify pass (or the pick accept a generation-only site), then
    \code{site pick FA --only lxplus --jobs 8 --cpus 48 --hours 12}, the probe, the 8 parts with
    \code{--item catalog\_coverage}; afterwards the validation with \code{pp\_physics\_check.py} taught the
    \code{pp13v4\_} names and without its $b$ reshelling. The 433 reused pp13 pools stay on CC-IN2P3, so the
    comparison will need them and the new pools on one site.
  \item \textbf{Re-measure with the generation feature at the full horizon.} The
    $1000$-step A/B (Sec.~\ref{sec:catv2-census}) resolves $ud\to ud$ and makes $ds\to ds$
    at one loop representable but not held; whether $8601$ steps hold both is open. At
    $1000$ steps the three fixes together are measured (Tables~\ref{tab:catv2_short} and
    \ref{tab:catv2_short_smix}, the latter on the shaped measure every run uses from now on); what
    only the full horizon can tell is whether the signed one-loop $2\to3$ class learns with
    more steps, and where $\tau$ lands the trade between the bulk and the best-learned tail. Three
    trials at the full horizon are $\sim9$ GPU-hours. It is a fresh sweep, not an extension: wave 0's DyHPO state holds
    observations under the old target and without the $\tau$ dimension.
  \item \textbf{Hold-outs.} $ds\to ds$ and $cs\to cs$ test nothing as ``relabels of $us\to
    us$''; the one-loop entries of hold-out trees must leave the train recipe (or the trees
    must enter it), whichever the order-axis test wants.
  \item \textbf{Which aggregation for the wave.} The needle was a missing input
    (Table~\ref{tab:catv2_offshell}; the wave needs the diagram sidecars present, masks
    $478/478$ in the log); what the aggregation decides is the starvation and the
    $2\to4$ class, and the wave should not run with the geometric mean unchanged. The arithmetic mean works at twelve at a factor $2$--$4$ on the
    best-learned processes; at $478$ the $2\to4$ plateaus at $10^{-2}$ will take most of the
    gradient once the needles are down, which is what the floor
    $\frac1P\sum_p\log(\mathrm{MSE}_p+\tau)$ (\code{training.loss\_aggregation\_tau}) is
    for, but at the bulk's scale it does nothing (Table~\ref{tab:agg_ab}) and its useful
    range, $\tau\in[10^{-3},1]$, is the threshold between ``done'' and ``still counts''.
    That is a hyperparameter, and the wave is a DyHPO sweep already, so $\tau$ is in its
    search space (\code{sweep/sweep\_config\_ccin2p3\_catalog\_v2.yaml}, log-uniform over
    that range; $\tau\to\infty$ is the arithmetic mean) rather than chosen by hand or swept
    at twelve processes, where there is no $2\to4$ bulk to protect. The reference-weighted
    aggregation is out: corrected, it is worse than the arithmetic mean at $1000$ steps at both
    learning rates (worst of the three at $5.8\times10^{-3}$ and with the off-shellness input,
    between the two means at $9.7\times10^{-3}$) and loses again at the quick working point
    (Table~\ref{tab:catv2_excess} and the quick-working-point paragraph). The aggregation choice and \code{training.lr} are swept
    together (their optimum is joint), and the wave needs the diagram sidecars present
    (masks $478/478$). Training-side knobs shape the gradient and must not move the
    metric: the validation aggregate is fixed separately
    (\code{training.val\_aggregation}, geometric mean) so \code{val\_loss\_no\_reg} stays
    comparable across arms, with the census (median and $90$th percentile by class) as the other read-out.
    The first two arms of Table~\ref{tab:agg_ab} predate this split, so their checkpoints
    were selected on their own training aggregate; the per-process numbers stand.
  \item \textbf{Open after the off-shellness arms.} (a) The range of the target drives the
    spread of final losses in every arm (Fig.~\ref{fig:loss_vs_range}); a fix at the level
    of the target's scale is the lead to try before more aggregation work. (b) The $W$ arm is
    read (the paragraph above); the sweep configs still carry \code{[23,6,25]}, and the
    run-to-run spread at $1000$ steps, needed to call its $13\%$ a cost, is unmeasured. (c) The reference weighting is
    settled at this working point (it loses to the arithmetic mean once its validation is
    recorded correctly; the quick-working-point paragraph), and the geometric and arithmetic
    means tie on the combined number there while differing in shape. The propagator subtraction on the
    target is in and adopted: the massive $s$-channel poles for every process and the
    massless $t$-channel exchange for the $2\to2$ processes (three seeds each, outside the
    band where it matters); the sign head is in, for a modest gain on the signed class.
    Open: whether to keep the $2\to2$-only $t$-channel rule, which was adopted on two of its three
    seeds (the third blew up; at its best checkpoint the arm is $0.091\pm0.12$ against $0.022$);
    the divergence at peak learning rate with the $t$-channel factor (two of nine
    runs; the arithmetic mean's exposure, to be settled with lr and aggregation swept
    jointly at this working point, and the geometric mean re-checked with the new targets);
    the signed class is still the worst by five, now a magnitude problem. The aggregation
    question of the joint-training gap is answered (Table~\ref{tab:steps_agg}): the aggregation
    sets the $2\to2$ and positive one-loop slopes and not the $2\to4$ one, so the
    exponent-deficit loss weight is not pursued. Open: on the full pools with every horizon
    tuned (Fig.~\ref{fig:steps_tuned}) the resonant $2\to2$ pools scale with $\alpha=0.39$
    (arithmetic) and $0.21$ (geometric) against $1.34$--$1.69$ alone, with validation equal to
    train, so the stall is optimisation or representation, not data; what the residual profile
    of these pools looks like at $4000$ steps is the first look. The solo references' HPO is
    thin (six trials, the same three start-up configurations in every sweep); their exponents
    carry that noise. The $\tau$ floor diverged once in three at $4000$ steps. Sharing across multiplicities costs $20$--$45\%$ at
    $1000$ steps on top; the structural options for the $2\to2$ classes (capacity or routing by
    class, a per-class fine-tune) are next now that the aggregation question is settled.
    Every 1000-step arm since the overhead fix is three seeds on the $5$k pools at the
    sweep's best HPs; \code{analysis/catalog\_v2/seed\_arms.py} is the read-out.
    Three $2\to4$ pools with neutrino pairs ($ee\to u\bar u\nu\bar\nu$, $ee\to d\bar d\nu\bar\nu$,
    $ee\to\nu\bar\nu\nu\bar\nu$) have numerically unstable outputs early in training
    (Sec.~\ref{sec:throughput}); worth a look as a struggler pattern. (d) The arithmetic mean diverged once on the
    small pools (non-finite gradient); one seed, undiagnosed. (e) Any comparison between arms finer than about $25\%$ needs
    repeats: the best arithmetic-mean trial rerun at its own HPs and seed ended at $0.068$
    against the trial's $0.054$ (GPU nondeterminism at $500$ steps), so three repeats per
    arm before the next A/B.
  \item The chunk cost model puts a one-loop $2\to3$ at $48$ LO-$2\to2$ units; the measured
    ratio is $100$--$200$, so those pools come out as single $5\times10^4$-event chunks and
    make the prebuild tail. The chunk policy is part of the recipe identity, so a recalibration
    regenerates every pool; do it together with the next recipe change, not alone.
  \item \textbf{The diagram encoder, once the pretraining is understood.} It is off
    (\code{model.use\_diagrams: false}): on the $448$-process big run removing it lowers the
    geometric mean by a third and the median by $4\%$ but raises the $90$th percentile from
    $0.085$ to $0.10$, one seed each (Table~\ref{tab:bigrun_arms}), and every catalog run so far
    trained without it. Once the joint-training gap of the catalog pretraining is explained,
    try it again on the catalog, three seeds, read on the same three statistics.
  \item \textbf{Seed-averaged references for the other classes.} The $2\to2$ references were
    rerun with three more seeds at their best HPs (Fig.~\ref{fig:solo16k_seeds}); the other seven
    references are still best-of-trials single runs, biased toward steep exponents and uncertain by
    $0.1$--$0.4$. The same three seeds per cell ($\sim20$ GPU-hours) turn the multiplicity comparison
    of Fig.~\ref{fig:alpha_mult_16k} into one with error bars.
  \item \textbf{The $ee\to\gamma\gamma$ floor.} Under the catalog setup $ee\to\gamma\gamma$ levels
    off at $1.5\times10^{-5}$ on either pool, where the from-scratch set reached $2.2\times10^{-7}$
    (Fig.~\ref{fig:solo_old_new}). One setup change at a time switched off on that process alone
    (the $t$-channel factors, the sign head, the added inputs, $4$ heads) says which one sets it.
\end{itemize}
```

- next steps:
  - [1] each item of the hand-off above (not started; no request of Joaquin's names one yet)
- questions to Joaquin: none
- checks: none recorded

## ladder_open: structure transfer and the ladder: open items

- folder: analysis/catalog_v4/
- status: not started (moved verbatim from docs/results.tex sec:ladder-open at a598c21ad, 2026-12-18; no worker)
- his words:
  - "Finish the transfer study's "Plan to finish" in docs/results.tex (sec:ladder-open), in order, without stopping to ask; every compute item is approved" (2026-10-06T00:17, D1)
- question: the open items of the hand-off below, as written there
- hand-off (LaTeX as it stood in docs/results.tex):

```latex
\subsection{Hand-off: open items}\label{sec:ladder-open}
\begin{itemize}
  \item \textbf{The new catalog, catalog\_v3 (D98; the user, 2026-10-23: ``design a new similarly sized catalog with true
    diversity, no repetitions or relabelings, being very intentional on what is left out as heldout'').} Design as approved:
    the unit is an equality class (par.\ catalog\_v3, the census: $1103$ SM tree classes plus $12$ BSM); one sampler (the
    mixture), one cut set, $\alpha_s$ stored per event at generation, every pool the same size; layers: every tree class,
    one-loop QCD virtuals, the certified loop-induced, $\alpha_s$ far points, a heavy-quark layer with the top's quantum
    numbers at $m_Q\in\{50,300,600\}$\,GeV, and the $Z'$ and 2HDM processes. Held-out axes in the approved order, each
    probe with its whole class: H1 new combinations, H2 multiplicity ($2\to4$ of families with no $2\to4$ in training,
    and $2\to5$), H3 particle content (the physical top, bracketed by the heavy-quark layer; one particle never seen, in a
    removal twin), H4 a vertex class (the quartic gauge family, in the same twin), H5 order, H6 parameter interpolation, H7
    $100$\,TeV and $p_T\geq30$\,GeV. The regimes are D93's (H2, H7, H3, H5); H1, H4 and H6 are proposed on top.
    \emph{Storage precision} (D101, \code{analysis/catalog\_v3/pool\_precision.py}, run FA-ccin2p3-cb09b906): over
    the $2667$ existing val pools ($2.6\times10^7$ events) no $|\mathcal M|^2$ lies outside float32's normal range
    ($\log_{10}|\mathcal M|^2\in[-25.7, 9.6]$, twelve decades above the floor), $53$ pools hold negative values, every PDG id
    survives the cast, and casting $|\mathcal M|^2$ moves $\log|\mathcal M|^2$ by at most $6\times10^{-8}$. Casting the
    momenta (200 pools at every multiplicity) moves the load-time factors of the target: $\log\hat s$ by at most
    $1.2\times10^{-3}$ ($99.9\%$ quantile $3\times10^{-4}$), the eikonal factor by at most $0.022$ (quantile
    $3\times10^{-3}$), the smallest $\log s_{ij}$ by at most $0.011$, and a massless leg's $m^2$ by up to $81$\,GeV$^2$, the
    worst all at $13$ and $100$\,TeV. Below the catalog losses ($\gtrsim10^{-2}$) but not below single-process ones
    ($10^{-11}$ at best); the network's float32 cache already rounds its inputs the same way. Pools stay float64 ($52$\,GB).
    \emph{The selection} (\code{recipes/select\_catalog\_v3.py}, seed $0$; \code{catalog\_v3\_roles.json}) on the extended
    census (D100: $+Z$, $+H$ on every $2\to3$ class, quark and lepton pairs on every $2\to2$): $1586$ distinct tree classes
    ($65$, $321$, $1200$ at $2\to2$, $2\to3$, $2\to4$). $1127$ train; H3 $237$ (every class with an external top); H2
    $168$ ($54$ of $361$ families, a class held out when any of its members' parents is); H1 $54$ (no H2 parent among
    them). One-loop layer $150$: every coloured $2\to2$ class and $2\to3$ ones drawn per beam (a $2\to3$ MadLoop pool
    costs $100$--$200$ LO units); $121$ train, $29$ held out (H5). Heavy-quark layer $105$ pools: every $2\to2$ top
    class, $5$ at $2\to3$ and $23$ at $2\to4$, each at $50$, $300$, $600$ GeV. The removal twin drops the $\tau$, $\nu_\tau$
    and the quartic gauge family, in every layer: $151$ training pools ($136$ with a $\tau$ or $\nu_\tau$, H3p; $15$ on a quartic-gauge class, H4), $1246$ left (\code{recipes/make\_catalog\_v3\_recipes.py}). The held-out loop-induced class, drawn with the selection's seed among the $17$: $gg\to ZH$. Generation estimate from catalog\_v2's $6$ CPU-h for $478$
    entries: $100$ to $150$ core-hours, $3$ to $4$ h of wall on one $48$-core node, no GPU; approved (D102) and generated.
  \item \textbf{catalog\_v4: the new coverage (open).} The user's design decision of 2026-10-25 (``Okay, yes to 1 to 3,
    % allow: 1 3 because they are in the user's words, no results
    % allow: 10 5 0.4 0.99 6 because they are the approved design's cuts and window top, no results
    yes to electroweak production and the smaller fixes, no to the decayed final states'') on the coverage check (par.\
    The catalog's coverage, a check): hadronic classes at $p_T>10$\,GeV, $|\eta|<5$, $\Delta R>0.4$, no pair-mass cut,
    $e^+e^-$ at $|\cos\theta|<0.99$; $b$ and $\tau$ cut like jets and leptons; $\sqrt{\hat s}$ log uniform from
    threshold to $6$\,TeV; a forward component in the mixture; electroweak production and the smaller fixes (one top
    mass, massless $b$); no decayed final states. Built and validated (par.~\ref{par:v4_validation}). Open: the regeneration of the pools, the short pretrainings again (GPU estimate to the user with the run); the
    forward component's two shares are still the check's choices.
  \item \textbf{catalog\_v4's regeneration (open).} The implementation passed its CPU validation (par.~\ref{par:v4_validation}); what is left is the regeneration of the pools at the approved sizes.
    % src: python3 analysis/catalog_v4/read_validation.py @1244c7e
    % claim: disk.events_mb=51
    % claim: disk.standalone_mb=2.3
    % claim: disk.tree_backends=1621
    % claim: disk.backends_gb=87
    % claim: disk.backends_sa_gb=3.7
    % claim: disk.pool_entries=1968
    % claim: disk.pool_gb=53
    % claim: disk.total_gb=140
    % claim: disk.total_sa_gb=57
    % claim: disk.free_gb=27.4
    % claim: disk.v3_events_dirs=1790
    % claim: disk.v3_events_gb=92
    % claim: disk.build_core_h=9
    % allow: 5 1 because they are a column count's terms (5k+1), no results
    \emph{The regeneration's disk and CPU.} A built tree backend is $51$\,MB of MadGraph events directory (made by every
    build, used only for LHE) plus $2.3$\,MB of standalone. The $1968$ pool entries (after the $b$-Higgs drop, with the energy hold-out) at the approved sizes, float64,
    $5k+1$ columns, are $53$\,GB; their $1621$ tree backends $87$\,GB ($3.7$\,GB without the events directories): $140$\,GB in
    all, $57$\,GB without the events directories, against $27.4$\,GB free on CC. catalog\_v3's $1790$ events
    directories hold about $92$\,GB there. The builds cost about $9$ core-hours.
    % src: python3 analysis/catalog_v4/read_validation.py @0490f0a
    % claim: regen.ms_per_event_by_nfinal.2=0.18
    % claim: regen.ms_per_event_by_nfinal.3=0.23
    % claim: regen.ms_per_event_by_nfinal.4=0.77
    % claim: regen.ms_per_event_by_nfinal.5=1.39
    % claim: pools.ms_per_event_min=0.15
    % claim: pools.ms_per_event_max=2.32
    % allow: 2 3 4 5 16 2000 because they are final-state multiplicities and the validation's worker and chunk sizes, settings
    The measured generation cost per kept event (candidates and their labels included, $2000$-event chunks, $16$
    entries at once on one node, so a chunk's start is in it) is $0.15$ to $2.32$\,ms, a mean of $0.18$, $0.23$,
    $0.77$ and $1.39$\,ms at $2$, $3$, $4$ and $5$ finals; the one-loop entries' cost is not measured.
    % src: python3 analysis/catalog_v4/read_validation.py @1244c7e
    % claim: drop.trees=34
    % claim: drop.trees_left_in_v4=0
    % claim: drop.loop_entries=8
    % claim: drop.recipe_entries=127
    % claim: drop.by_recipe.train=35
    % claim: drop.by_recipe.gen_stage1=33
    % claim: drop.energy.v3_entries=40
    % claim: drop.energy.entries=38
    % claim: drop.energy.lo_tev=6
    % claim: drop.energy.hi_tev=20
    % claim: regen.tree_entries=1826
    % claim: regen.loop_entries=142
    % claim: regen.tree_events_m=218
    % claim: regen.tree_cpu_h=39
    % claim: regen.pool_gb=53
    % claim: regen.total_gb=66
    \emph{The $b$-Higgs classes dropped} (the user, 2026-10-25: ``Drop the b to higgs events.''): the $34$ trees with no
    diagram are out of catalog\_v4's entries ($0$ left), with the $8$ one-loop entries on them as Born and every recipe
    entry, in any role, named after or based on them: $127$ entries ($33$ in the first generation stage, $35$ in the
    training recipe). \emph{The energy hold-out} moves above the training window (the user, 2026-10-26: ``Yes, okay,
    that's fine, go ahead.''): catalog\_v3's $40$ energy probes become \code{v4\_<name>\_\_E20} on $\sqrt{\hat s}\in[6,20]$\,TeV,
    log-uniform like the window, in the fourth generation stage and the held-out recipe
    \code{catalog\_v4\_heldout\_H7E.yaml}; $38$ of them, since two sit on dropped $b$-Higgs trees ($b\bar b\to ggh$,
    $b\bar b\to gggh$). The regeneration is now $1826$ tree entries ($218$M events, about $39$ core-hours) and $142$
    one-loop entries, about $53$\,GB of pools and $66$\,GB with the backends. Next: the regeneration on CC; then
    classes and roles on v4; then the $b$ mass in \code{particle\_ids.py}.
  \item \textbf{State (2026-10-29, 07:40).} The plan lives in \code{plan/plan.yaml} (\code{tools/plan.py show},
    \code{plan next}); this item only summarises it. Released by the user (2026-10-29): the catalog coverage and the
    preprocessing entries. catalog\_v3's pools on CC are deleted (the user ran it; all manifest files gone, $152$\,GB
    free). The main session does not operate on CC-IN2P3 while its login notice forbids generative AI tools (the
    user's own call is to ignore it); the supervisor is stopped because it polls CC. Waiting on the user: an exception
    from CC, or a copy of the project's data from CC to lxplus, which the pp regeneration (designed, passed review,
    $8$ CPU jobs, \code{recipes/gen\_catalog\_v4\_pp.py}) and the preprocessing entry's sign extension on catalog\_v4
    (built, design passed until 2026-10-30 05:39) both need. In progress: lxplus being deployed for the pp
    regeneration. The preprocessing
    exploration is continuous (\code{plan continuous}, the user's ``Keep iterating.''); it closes only on their word.
    % allow: 2026 10 29 07 40 152 8 30 05 39 because they are dates, clock times, a disk size and a job count, not results
  \item \textbf{The top classes under the default share (open).} Whether catalog\_v4's default share costs the
    held-out top classes (H3) is not settled on two seeds (par.~\ref{par:v4_mixture}).
  \item \textbf{The level.} Open on Daniel's catalog (held): what the $43$ new pay for. Proposed and held by the user
    (2026-10-21) until the preprocessing design settles: the full-length catalog pretraining with the adopted target, the
    eikonal factor (par.\ The eikonal factor in training).
  \item \textbf{Open (2026-10-22, 13:30).} For the user: D78 holds the catalog preprocessing until their design (the
    $\hat s$+coupling target with IDEN, colour and the diagram sum, and the shared target's blow-up at the per-process
    pretraining's HPs, are inputs to it); the D66 designs (decomp, loops, nonsm, threephase: bring them back to the user
    as the concrete designs of 2026-10-15 when they ask; D48, D44, D49, D46). The zero-shot fix is dropped until the
    preprocessing is settled (D86). The preprocessing exploration on catalog\_v3 is closed (par.~\ref{par:v3_prep_signed},
    its last paragraph); its carry-over to catalog\_v4 is the user's call. Held (D78): \code{dancat\_ext},
    \code{catalog\_global}. Left on CC from my tests, not deleted: \code{zz\_memprof}, \code{zz\_memmap\_*},
    \code{zz\_ema\_ckpt\_*}, \code{zz\_step\_profile\_*}, \code{zz\_catalog\_norm\_smoke\_*}, \code{zeroshot\_*}.
  \item \textbf{Standing since 2026-10-15.} The work lives in \code{site}'s registers (\code{site items -v},
    \code{site decisions}, \code{site digest --project FA}); this summarises them. \emph{The user's plan of 2026-10-14
    16:48 (D42 to D49).} Done: (1) the catalog of arXiv:2606.23791 (par.\ Generating it; par.\ Pretraining on it), (2) the
    heteroscedastic loss (Sec.~\ref{sec:divergences}, Fig.~\ref{fig:het_sweep}), (3) the $\Delta$ plots
    (par.\ The $\Delta$ plots, par.~\ref{sec:tf32-eval}, par.~\ref{sec:ema-ckpt}). Held under D66 (designs sent, waiting for the user's
    iteration): (4) \textbf{Decomposed targets} (D48): per-diagram or per-pairing parts of the amplitude, as in real
    calculations; design for loops. (5) \textbf{Synthetic one-loop amplitudes} (D44), small. (6) \textbf{Non-SM
    Lagrangians} (D49). (7) \textbf{Three-phase training} (D46, lowest): synthetic until the fine-tune benefit stops,
    then real data. The synthetic direction is paused (D43, Sec.~\ref{sec:syn-versions}). Also held: D67 (het\_delta:
    calibration first).
    \emph{Approved, not started.} Weight interpolation between the finale and the \code{tp3\_waddm\_naive*} models
    (D31 item 1), evaluated on their own run dirs (their off-shell scale is the finale's).
    \emph{Not to be proposed again:} a ratio target (user, 2026-10-15: ``We already tried learning the ratio and it
    didn't go well'').
    \emph{On hold until the user says.} (a) The horizon item (\code{horizon32k}, since 2026-10-06 22:45): the $32$k grid of
    scratch and every pretraining (rungs $0$ to $9$) on the twelve probes at $D=10^{3.5}$, $10^4$, $ud\to ud$ also at
    $10^{2.5}$, $10^3$ ($420$ trials at the chosen points, Sec.~\ref{sec:ladder}); the same at $D=10^{4.5}$, $10^5$ ($242$
    sweeps, the one-loop probes stopping at $10^{4.5}$); the $32$k HP landscape at $D=10^{3.5}$ (\code{tp3\_hpx32k\_*}).
    The finale's $32$k cells, the lever arms' $D=10^4$ cells and the synthetic $32$k grid were released on 2026-10-08 and
    are written up. When resumed: collect \code{tp3\_} from every site, set \code{cells.USE\_32K}, redraw
    \code{rung\_focus}, \code{rung\_grid}, \code{gain\_heatmap} (on the $8$k grid until then); open with the user: how to
    score the cells where $32$k is worse than $8$k. (b) The equal-total-data rungs (\code{eqd}, 2026-10-07): rungs
    $2$ to $9$ at $3\times10^5$ training events in total, split evenly over the rung's processes, $64$k steps at hp73, and
    their fine-tune grid against the ladder (each rung adds $10^5$ events per new process, so the later rungs see more
    data as well as more structure; the paper draft names it the main open objection). Every cell had been set up as a
    $5$-trial search ($3360$ trials), not one run at the ladder cell's best point as the user expected, and all eight
    rungs went out without a pilot; the $147$ cells in say one run would do (Sec.~\ref{sec:ladder}). Held on lxplus
    ($442$ DAGs) and Jean Zay (no \code{HELD} marker; \code{rebalance.py --exclude tp3\_eqd\_r} keeps them in place).
    (c) Seeds (\code{seeds}, low priority): two extra seeds at every fine-tune cell's best point ($1468$ runs in $38$
    chunks, \code{analysis/transfer/seed\_chunks/}; $13$ done, $468$ runs; \code{A\_004} to \code{A\_028}, $1000$ runs, failed
    on Jean Zay's inode quota and were not resubmitted); for the final curves also the fine-tune arm and the five probes
    the target factors touch (scratch done for seven probes): the seed mean at each cell's chosen HPs with a band, not the
    search minimum. (d) Synthetic v6 and the labeller optimisation before it (D40, D41; user, 10-14: ``for now you'll
    put it on hold''); v6t is not part of D40 and is not run; prepared, not submitted:
    \code{sweep/sweep\_config\_tp3\_finale\_synhm\_v6.yaml} (v5r2's protocol, hp73). Mechanics of (a) to (c): the queued
    jobs are held in the schedulers (at the hold lxplus $1104$, CC $98$, Jean Zay $579$) and every held sweep dir carries
    a \code{HELD} marker, which the rebalancer, the CC feeder and the watchdog skip; to resume, release the jobs
    (\code{condor\_release}, \code{scontrol release}) and delete the markers. $19$ jobs of ours on Jean Zay are
    \code{JobHeldUser} since 10-07 (held items): left alone.
    \emph{Decisions in force.} HP protocol (D25 to D28): pretrainings at hp73; scratch cells $8$-trial searches; fine-tune
    cells at the two fixed points (lr $1.3$, $2.2\times10^{-3}$, $\lambda\approx3\times10^{-10}$) through
    \code{sweep/fixed\_points.py}, never a search, except where the user asked for one (the add-$W$ step, D26; the
    accumulation and diagram arms, D27); high multiplicity is $Z+4g$, $Z+5g$ only (D28). D32: cancel my own jobs that are
    outside the decided scope or wasted, without asking, and report afterwards. Results go only in this file; the paper
    draft (\code{\textasciitilde/drafts/fm\_amplitudes/}, never in \code{/tmp}; \code{fm\_amplitudes\_check.pdf} last sent) is
    not updated unless the user asks (2026-10-07). Throughout: placement and rebalancing across sites without asking;
    fresh collection from all sites before any figure; the study's figures sent to the user unprompted after every
    collection; never narrow the scope (CLAUDE.md 0b).
    \emph{Sites and infrastructure.} Background: \code{site supervise --project FA} and \code{site events --wait
    --project FA}. Jean Zay: its checkout is at \code{8fb002e} (a git push from the laptop times out: uploads over
    $\sim1.4$\,KB from \code{lpnclaude03} are silently dropped, a path-MTU black hole; the user's fix:
    \code{tcp\_mtu\_probing=1} or a route MTU of $1400$), so check the commit of anything run there; bulk transfers to it
    are blocked (the $29$\,GB archive);
    \code{\textasciitilde/.ssh/config} gives \code{jean-zay} no shared master; WORK at $467\,006$ of $500\,000$ files after the
    archive (\code{lfs quota -p}); old runs are in \code{\$STORE/FA\_runs\_archive}, one tar per study or family
    (\code{scripts/archive\_runs.sh}, restore with \code{tar -xf}). Still to do there: \code{site sync jeanzay},
    \code{prune\_site.sh jeanzay} back in \code{projects.toml}, \code{--no-dest jeanzay} dropped from the rebalancer. CC is
    reached directly (\code{lpnclaude03} refuses ssh; the hop removed from \code{\textasciitilde/.ssh/config}, backup
    \code{config.bak-2026-10-13}). lxplus: $Z+5g$ at batch $16384$ runs out of memory on the $12$\,GB MIG slices, so its
    sweeps carry a GPU-memory floor (\code{sweep/set\_gpu\_mem.py}); the rebalancer does not set that floor on what it
    moves; \code{sweep/refill.py} counts such an OOM and a pool-building race as infrastructure, and is out of the
    supervisor's maintain list (it cannot see other sites' results). Fixed-point fine-tunes:
    \code{run\_generate(extend=True, fixed\_hp=E[n])}, \code{submit=True} on HTCondor, \code{submit=False} then
    \code{sweep\_manager submit} on SLURM; check for existing sweep dirs on every site before generating. Before a fine-tune
    grid from an hp73 parent goes out, resolve the run dir that wrote the hp73 result (a rerun trains in
    \code{trial\_0073\_r<k>}). Context guard (\code{.claude/hooks/context\_guard.py}): auto-compaction waits until the notes
    are flushed (\code{touch .claude/.notes\_flushed}). \code{site} matches a launch's runs by item and time, and simultaneous launches collide on
    the git push.
  \item \textbf{Synthetic prior: alternatives not built} (the user's list of 2026-10-08 and 09; paused with the direction,
    D43). Built as versions $2$ to $6$ (Sec.~\ref{sec:syn-versions}): quark-generation conservation, $K$ growing with
    multiplicity, vertex legality, the effective $ggH$ vertex, the collinear limit through $\langle ij\rangle$, $[ij]$
    factors, spinor-helicity numerators with selection rules. Not built: initial states beyond the catalog's; quartic
    vertices; soft emission as an eikonal factor times a lower-multiplicity amplitude; one-loop amplitudes from scalar
    integrals (Sec.~\ref{sec:syn-loops}, plan item (5)); multiplicities well past $2\to4$, where MadGraph struggles and the
    generator does not (Sec.~\ref{sec:syn-cost}), with a cheaper symmetrisation than the permutation average. How close to
    real amplitudes the prior should be is still to be settled with others.
\end{itemize}
```

- next steps:
  - [1] each item of the hand-off above (not started; no request of Joaquin's names one yet)
- questions to Joaquin: none
- checks: none recorded
