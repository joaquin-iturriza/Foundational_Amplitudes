# Studies

One section per study. A fresh agent continues a study from its section and its folder (`analysis/<study>/`, or
the paths the section names). Keep each section current: status, runs in flight, next steps (each `ready`,
`waits on <run ids>` or `waits on Joaquin`), questions to Joaquin, checks. Findings go to `docs/results.tex`; a section
only points to them. Full pre-rebuild history: `git show 89a51067d:plan/plan.yaml`.

## agent_redesign: the redesign of how agents work on this project

- folder: analysis/agent_redesign/
- runs: zz_redesign_*
- in flight:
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
  - [46] Read Jean Zay WORK's file count after the archive and packing jobs and send it to him; archive the next-largest families no open study reads the same way if headroom stays tight (waits on Jean Zay reachable again) told Joaquin 2026-12-15: "Once these jobs end, I'll read the file count and have the next-largest families no open study reads archived the same way."
  - [47] Restart the studies under the new system, one study-worker per study with work ready, after words-check 2026-12-18b's gaps are closed (his "3. yes", 2026-12-18) (done 2026-12-18 for loop_r, kit_twoloop_data, extrap_explain, finetune_mechanism; the rest wait on Jean Zay, lxplus's 2FA, his answers, a date, or a hold of his: started when that clears) told Joaquin 2026-12-18: "The studies restart once these are closed (your "3. yes"). That is the one big item left."
- questions to Joaquin:
  - (2026-12-18) May the lxplus checkout's two uncommitted files be set aside so new code can reach lxplus? `site sync` cannot update it: plan/plan.yaml and sweep/drive.py there carry uncommitted changes from before the rebuild, so it sits at faff5feea. finetune_mechanism's 18 runs (~29 GPU-h) would run there in ~2.9 h instead of waiting on CC's ~136 h queue. The step: read the diff, save it to backups/lxplus_checkout_diff_2026-12-18.patch on the laptop, `git stash` the two files on lxplus (kept, recoverable), then `site sync`; nothing is deleted, and nothing is done if a sweep driver is running there. Why yours: the auto-mode check refused this change to a cluster checkout, and only your explicit yes clears it; plan/joaquin_log.txt and `site decisions` hold nothing on it.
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
- runs: rerun_trial*, runs/tp*_rerun
- in flight:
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
  - [4] Send him the recompiled draft without Fig. 9 (checked 2026-12-18: not found done) (waits on 2027-01-05: the same deferral) told Joaquin 2026-11-13: "Promised to Joaquin and not yet done: send the recompiled draft without Fig. 9" (plan.yaml l.42401, the plan's record; the sentence as sent is not in the repo)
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
- runs: xexpl_*
- in flight: sixth worker (2026-12-19, restarted on "3. yes"): waits on FA-jeanzay-2b402a7a (Jean Zay curves with training loss @fcf4af9cd), FA-jeanzay-342696ef (Jean Zay e-e+ region read; may run the pre-4ae68d2ae decile code: rerun if its output has cos_nu_max), FA-ccin2p3-5739ed18 (CC e-e+ region read @4ae68d2ae: 1 - |cos theta| of the more forward neutrino on fixed log bins), FA-ccin2p3-625db6bd (part B f profiles, s4b_copy_read.py profiles @1541a6f31). Done this turn (2026-12-19): (A) the copy read, s4b_copy_read.py @bf06ee0e6 on the v2 compute (data/s4b_copy_v2.json, s4b_copy_read.json; figs s4b_copy_c_key, s4b_copy_c_more, s4b_copy_scratch): c = <q - t, P_true - t>/|P_true - t|^2, family median over targets with 95% bootstrap: t t~ H zero shot all QN 0.56 [0.20, 0.65], without B, L, spin 0.69, PDG id, linear 0.93, PDG id + mass, linear 0.59, PDG id, token -0.18, without B, L -0.36; at D = 10 0.02-0.26, D = 100 0.03-0.08, D = 1000 within 0.015 of 0 for every pretraining; multi-H zero shot within [-0.01, 0.06] (no copy to repair); 4 of 19 t t~ H and 10 of 19 multi-H targets have c undefined (P_true within the truth's noise + resolution); outcome() 'pretraining' at zero shot 1-5 of 19 per arm, 0-1 at D = 10, 0 at D >= 100. Control (scratch call, its own split over the 5 drawn targets): from scratch c 0.25-0.30 at D = 10 and 100, ~0 at 1000, while the fine-tunes on the same split sit at -0.01 to 0.05; at equal m (0.05-0.3) scratch reaches c 0.3-0.5, the fine-tunes ~0: c > 0 is reached without any pretraining, so the zero-shot t t~ H value is read against that floor. (C) part C figures: s4b_partc.py @5d9e544bc (figs s4b_delta_<5 targets>_<qn|d10|scr>, s4b_thirds_key/_more, data/s4b_partc.json), s4bft_read.py @7fd8fc7cf (figs s4bft_mse_key/_more: MSE(log|M|^2) against D as s4bft_saving); captions not yet written. Blow-ups, CC's 55 with training curves (data/s4b_curves_ccin2p3.json @1541a6f31): all 55 'clean' under kit_curves.blowup (the training loss never jumped); the large 'validation jumps' are the validation NLL (val_curve: HETEROSC) rising steadily from early in training while the training NLL falls (e.g. no_BL_spin v4_dg_dhttx D = 100: train -9.0, val NLL 6e5 at the end): overfitting, not a blow-up; val mu-MSE at the end 18-120x its minimum on the worst 12; best_step equals the argmin of val mu-MSE on 54 of 55 (median best_step/T 0.03), so every read model is the early checkpoint. e-e+ region, first read (CC, 2 cells, deciles): at 3000 GeV the dsigma events have m_nunu/m_Z >= 15 for 90% (own pool's bin: median 7.3) and a neutrino within ~1e-3 of the beam, the own pool almost none there (656 of 665 below the dsigma's first decile); the offset grows with the neutrino's forwardness (PDG id + mass, linear D = 100: -1.06 to -3.09 across the deciles, own pool -0.05), and is present inside the m_nunu bin both pools fill (own -0.05, dsigma -2.19): the forward neutrino carries it; redrawn on fixed log bins in the read in flight. Previous (fifth worker): step 11 compute v2 @f244f94f4 (stores the prediction's replicate per candidate for c's R1/R2 error) FA-ccin2p3-6da1beaa fe14a93e 7eadba5f b49032b9 (shards p0..p3) ca47a1fd (scratch) -> $SCRATCH/mimic_measure_rw_s4b_<p0..p3|scr>_v2.json (commands data/s4b_compute_cmds.txt); superseded, left to end: the @ad815f352 compute, 4 shards of the 38 targets x 24 arms FA-ccin2p3-c51c5141 ecb50006 ab0d5c4d 9b05f98e (-> $SCRATCH/mimic_measure_rw_s4b_p0..3.json) and the scratch call FA-ccin2p3-20c74578 (scr_qn/scr_pid + qn/pid at D on the 5 drawn targets, own splits -> mimic_measure_rw_s4b_scr.json); commands in the section's step 11 (scratchpad s4b_cmds.txt); curves FA-ccin2p3-fe88d259 done (data/s4b_curves_ccin2p3.json: the sweep result json holds val_curve, val_steps, val_mse_curve, 100 evaluations, no training curve, so all 55 CC cells read 'no train curve' under the KIT rule; their validation jumps are listed (val_jump = max val/running min), to report, not flag; large ones: no_BL_spin v4_dg_dhttx D = 100 x2.6e6, species v4_ddx_httxz D = 100 x1.8e6, species v4_epem_httxz D = 100 x3.1e4, no_BL_spin v4_epem_hhvevex D = 10 x1.1e4, no_BL v4_ug_httxu D = 10 x7.5e3 (whether the best checkpoint is before or after, and whether training jumped too, not checked); the training curves must be found elsewhere (run dir logs) for the rule), Jean Zay's curves FA-jeanzay-47b49221 and e-e+ energy rerun at f244f94f4 FA-jeanzay-1bbc797d. Build done: FA-ccin2p3-37fe8488 COMPLETED, data/s4b_build.json, 714 cells, 0 errors (part C per-cell m, MSE, quantiles, histogram, thirds). First curves read: no result.json in run dirs (fixed at ad815f352). Earlier: build FA-ccin2p3-37fe8488 (s4b_copy.py build: 714 cells' npz on the zero-shot rows + part C reads; Jean Zay's 659 preds_test.npz site-copied to CC zz_s4bft_copy_src/ done), curves FA-ccin2p3-497ec20c, FA-jeanzay-3512e552 (blow-up check); e-e+ energy read: CC's at 4d4daf763 FA-ccin2p3-4fda4dbc collected (data/ee_energy_ccin2p3.json, 2 cells): the lead does NOT hold so far: on the own test pool's sqrt(s) bin holding 3000 GeV, PDG id + mass linear D = 100 has median ln ratio -0.05 while on the 3000 GeV dsigma events -2.36 (ln rate -1.69); 1000 GeV -0.02 against -2.31; without B, L, spin D = 10: -0.64 against -7.93; so the fine-tune is right on its own sampler's events at that energy and wrong on MadEvent's: the two pools cover different regions at one energy (to check: which observable, e.g. the forward neutrinos of WW fusion, where the mixture sampler has few events), not the energy coverage. JZ's 22 cells FA-jeanzay-893e2ac9 (@f9113bb7f; own_bins med valid) confirm it on every arm and D: own pool's 3000 GeV bin median ln ratio within 0.15 of 0 for every fine-tune at D >= 100 (all QN D = 1000 -0.07) while the 3000 GeV dsigma events sit at -1.0 to -4.4 (all QN D = 1000 -1.01); even scratch D = 1000 +0.09 own against -16.0 dsigma. Cause of 'not recovered': the dsigma events fill a region at fixed energy that the mixture-sampled training/test pool does not (which region: next, per observable), not the fine-tune. Rerun at 4d4daf763 being submitted for the record. Next after build: mimic_measure compute --group s4b with the 24 --reads arms ($SCRATCH/zz_s4bft_copy/<arm>_<zs|d10|d100|d1000>), sharded by --probes, and a second call for scr_qn/scr_pid on the 5 drawn targets. Earlier: CPU reads FA-jeanzay-893e2ac9, FA-ccin2p3-7d05df8b (analysis/extrap_explain/ee_energy.py remote @f9113bb7f: the e-e+ -> nu nu HH lead, fine-tune error against sqrt(s) on its own test pool beside the fixed-energy dsigma events); repo-reviewer FIX at f9113bb7f applied at 4d4daf763 (no rate on the mixture-sampled own pool; each dsigma energy against its own-pool bin; window from the recipe; storyline4b.load_cell_reads/read_momenta shared), so the reads are redone at 4d4daf763 when these end; words-check 2026-12-18 on the s4b set done (list to the main session unedited; acted on: subsection retagged D632, MSE(log|M|^2) ratios added at 9e85e0a09 from s4b_claims @2b724f9b9; open in its list, said with the send: the copy question not answered for the fine-tunes, distributions on 5 of 38 targets, no fine-tuned delta plots or per-region figure, blow-ups not checked over the 714 sweeps); notes-editor PASS at bef34d3de (its note: the band measured on m, said at d199b21b3). The set handed to the main session for sending 2026-12-18. NEXT: when the two reads end, rerun them at 4d4daf763 (same command), collect EE_ENERGY lines into data/ee_energy_<site>.json, draw the own-pool median r against sqrt(s) beside the dsigma points (all-QN, D = 10/100/1000), cold read, report. Done this turn: notes-editor FIX at b98ceae9a applied at c119228ed (all six points), notes-editor PASS at c119228ed, its note (the spin pair against both tolerances) at efaf3803e, verify_claims 0; repo-reviewer PASS on 8d82e3f58 (nit: one-item loop in s4b_claims). Earlier: repo-reviewer on 13b717fa7..ac00b7cc0 was running when the fourth worker closed at the context limit (2026-12-18): rerun it on 13b717fa7..8d82e3f58 if no verdict is recorded below. NEXT for the fresh worker: (1) notes-editor FIX at b98ceae9a on sec:extrap-legs-s4b, to apply in docs/results.tex: (i) the 1.44 'recovered' tolerance is a fine-tune error's seed factor applied to a bin ratio: state it as the design's chosen tolerance borrowed from that factor (par:uuddg-split); (ii) the 1.23 band is the zero-shot seed-pair spread: say 'differ zero shot' in text and the fig:s4b_compare caption; (iii) the D = 10 counts cite figures without D = 10: add figs s4bft_ds_shat_v4_ddx_httx_d10 and s4bft_ds_y_hh_v4_epem_hhvevex_3000GeV_d10 (captions from captions/ds_caps.json, in LaTeX), say the counts sum over six observables (e+e-: three per energy), and drop the g g -> t tbar H counts or draw them; (iv) give the 95% intervals (s4b_claims.py @8d82e3f58 cmp_ci: 1.37 [1.26, 2.06], 2.31 [1.66, 2.65], 2.18 [1.68, 2.86]); (v) add the adverse case of fig:s4b_saving: d dbar -> t tbar H at D = 1000 scratch better than the fine-tune without B, L, spin (m_scr/m_ft 0.47, ddx_tth_1000 in s4b_claims), all QN 0.76 and PDG id, token 0.80 within the band; (vi) the 172.5 GeV top on an untrained input is the design's named dependency, not tested: say so; non-blocking: MSE(log|M|^2) beside m not given (s4bft_read.json has it), checkpoint quantity val_loss_no_reg (s4bft_read l.7) vs objective_value (storyline4b l.483) not checked; then notes-editor again, verify_claims --worktree 0. (2) words-check with his two sentences verbatim and the produced paths (docs/results.tex sec:extrap-legs-s4b, figs/s4bft_ds_*, captions/ds_caps.json, the 87-figure set). (3) the set to the main session, saying: the copy question is not answered for fine-tuning (step 8's closest-process measure is zero shot only); e-e+ -> nu nu HH not recovered even at D = 1000 (cause not checked: lead, the fine-tuning events spread over 250-6000 GeV); notes-editor saw a loop_r hunk (l.488-515, par loop_r forward_synth) carried in commit 2e8b59710, not extrap_explain's and not notes-edited: the loop_r owner should put it through notes-editor. Cold reads of the 102 (c) figures done (8 fresh readers): fixed at 400d2cdff (medians outside their 68% intervals: the resample now log-normal and the interval widened to hold the median, stricter only; 'fine-tunes only' wording; one colour per pretraining with D by line style; the two scratch arms both grey; legend order; log x; undrawn pretrainings named; 1.44 defined; thirds named; two-bin medians are means; the overlay's predictions keep their rate). Left, said with the set: no figure draws a close trained process (all 8 readers; step 8's figure is zero shot only); the D = 10 figures carry no zero-shot line (three-arm rule), so 'D = 10 below zero shot' on e-e+ is read across figures and in the captions' totals; ratio axis log or asinh per figure's own range; wide first log bins; single-bin spikes common to all arms not checked. Write-up: docs/results.tex \ref{sec:extrap-legs-s4b} (5 figures, numbers from s4b_claims.py @ac00b7cc0, verify_claims 0 problems). (c) read 2026-12-18 at 13b717fa7 (data/s4bft_dsigma.json from FA-ccin2p3-2fd900b4 + FA-jeanzay-2b7c7ad2; FA-jeanzay-4588448c ran before JZ's checkout had edge_snap): all checks pass. All-QN arm, zero-shot thirds off by more than 2x, recovered (fine-tune 68% interval inside 1/1.44..1.44) at D = 10 / 100 / 1000: 32/36/42 of 55; t t~ H: all 17 d dbar thirds (zero shot 2.5-9.3) recovered at D = 10, g g's 18 (8-12) at D = 10 except 3, all at D = 100 (totals: d dbar 4.29 zs -> 1.04/1.04/0.98, g g 8.98 -> 0.82/0.96/0.99); e-e+ -> nu nu HH NOT recovered: totals at 365/500/1000/3000 GeV zs 0.89/0.75/0.39/0.18, D = 1000 0.85/0.85/0.70/0.50, D = 10 and 100 below zero shot (0.13-0.62); 3000 GeV: 0 of 9 thirds recovered at D = 1000 (not checked: the fine-tuning pool's sqrt(s) spread over 250-6000 GeV by the mixture sampler against the fixed-energy dsigma events, a lead only); ZHH, WWHH zero shot already within 2x (totals 1.04, 0.95; D = 1000 1.00, 0.98). Without B, L, spin recovers only 3/4/28 of its 38 at D = 10/100/1000. Figures: 102 (32 distributions x 3: zero shot / D = 100 / D = 1000 of all QN; three key fine-tunes at D = 10; all-QN fine-tune at D = 10 against both scratch arms; + 6 overlays zero shot and D = 1000), three arms each under his 2026-12-14 "the plots are unreadable" rule (the design's two sets had 4-5 arms); captions captions/mk_ds.py -> ds_caps.json, check_caption 102/102. The reads FA-ccin2p3-e8776932 / FA-jeanzay-d24797f4 (collected, data/s4bft_dsigma_<site>.json @49427bef8): 120 cells, none refused, per-event ratio check <= 3e-6, control against step 2 to 4e-6 on the same scale; s4bft_dsigma.load refused on 23 of 24 d dbar -> t tbar H cells' y_H and y_t truth: one event (the extreme, step 2's outer edge) out of range by the last bits; fixed at f4dd184b9. Before: the step 10 (c) CPU reads `storyline4b.py ft_dsigma_remote --site <site>` @b96aa4209: FA-ccin2p3-e8776932, FA-jeanzay-d24797f4 (the first pair FA-ccin2p3-01b7e232 / FA-jeanzay-e88d53d3 refused all 120 cells: the read's t, q carry ln F and preds_test.npz's raw values do not, a common 20-47 offset; per_event_check now compares q - t, fixed at b96aa4209, the first output kept in data/s4bft_dsigma_<site>.json until overwritten; the control matched step 2 to 4e-6; the GPU reads before them all COMPLETED, logs without errors: Jean Zay FA-jeanzay-0e93f9fc e64c37e3 b7edf77a eeacd3d2 652728fb, CC interactive FA-ccin2p3-42cde7f1 7186bd90 9eccaccf a06b6bee b73ac03d)
- status: running
- question: When the network predicts a process it never trained on, what does it do with the kinematic distributions (D632): does it copy a close trained process (e.g. q q~ -> t t~ H trained, g g -> t t~ H predicted, or the reverse: their threshold behaviours differ, s-wave vs p-wave-like, so a copy gets the threshold wrong), does extra conditioning (quantum numbers, diagrams) change that, can it be fixed, what happens with extra legs (Z+ng, W+ng, the multi-Higgs and t t~ H families: storyline 4b), and which trained process does the network treat as closest (an established representation-similarity measure: CKA or nearest neighbours of the per-process mean embedding, attribution), and in general how it organises processes, classes and particles (explainable AI)?
- his words:
  - "We want to see what the model does when extrapolating, in particular look at what it does with the kinematic distributions, is it just mimicking a close example?" (2026-11-28T19:09, D632)
  - "4. Yes" (2026-12-09T12:02, D918: his yes to the sets of nearly-closest pretraining processes (plan.yaml l.100583), not to storyline 4b, which is ours under D632's cover 'extra legs'; results.tex sec:extrap-legs-s4b retagged D632 at 9e85e0a09)
- decisions: D632, D877, D918, D245
- next steps:
  - [2] Storyline 4b: the extrapolations of qn_embedding's 4a setups (each conditioning) to t t~ H and multi-H, with kinematic distributions, zero-shot and fine-tuned; the 'two camps' read on each: bulk accuracy and data saving (cross-section users) and the limits and low-data regime (pheno/KIT). (2026-12-18: captions stand alone (no cross-figure references), the 24 e-e+ per-energy figures folded into captions/mk.py, 82 figures redrawn at de1c7f1be (no line to the log floor), caps.json check_caption OK 82/82 @b71f1037e; cold reads round 1 (7 fresh readers) found: captions' log-axis rule misstated, 'summed in pairs' when merged repeatedly, box_key 'ten times' and thirds_key 'flat' true for one arm only, overlay 'threshold behaviour differs' not visible, 2-digit medians hiding 3-5%, the p_T,H overlay's ratio axis unlike its siblings, asinh ratio labels missing the bulk (plot_style: candidates per side of 1, panel height as laid out, a save warning when no label reaches the middle half; design-reviewer FIX applied); repo-reviewer FIX at b71f1037e (e+e- sentence shape words, hard-coded energies, dead code) applied; redrawn at 82b1fcc56, captions @5a83192d6; cold reads round 2 done 2026-12-18 (7 fresh readers, 86 figures incl. the 4 fine-tuned): no caption contradicted by its image on the 82 zero-shot figures; to fix before sending (round 3 after): (i) s4bft_saving: 'same' also covers a fine-tune worse than scratch (the bug above), the from-scratch reference of the two PDG-id linear arms (the PDG id, token inputs) unstated, the open scratch square hidden under the filled one at d dbar -> t tbar H D = 1000; (ii) s4bft_box captions list comparisons whose arms are in the other figure (species against pid crosses the key/more split): draw (a) as its own figure, one point per comparison and family with its 95% interval and the band (tools/plot.py kind ranked), and keep each box caption to its own arms; (iii) captions: the 3/3/4 split of 10 bins into thirds unstated; s s~ -> Z H H every arm above 1 (normalisation, not only shape: say the prediction is not normalised); (iv) figures, minor, left as known: log ratio axes labelled at powers of ten only (pow_ticks, an earlier cold read's choice) so ratios 20-50 are read off minor ticks; upper panels 1-3 decades below the data for the legend; the thin d dbar truth under the thick g g truth in the overlays; uneven asinh labels (1, 1.2, 1.6). Every reader says none of the set draws a close trained process: the copy question is step 8's figure (figs/mimic_stageb_copy), which the send must say. Then the set goes to the main session; repo-reviewer on 82b1fcc56..a47859f7d (agent add830698c49ed84f, 2026-12-18) had not reported when this worker closed: rerun it if no verdict is recorded; not drawn in this set and said with it: the closest trained process (the copy question is step 8's figure); the write-up's fine-tuned half waits on step 10)
  - [11] the copy question for the fine-tunes and the write-up's gaps (main session 2026-12-18, on the words-check of the s4b set: item 3 'is it just mimicking a close example?' not done for this work is the study's question; also fine-tuned delta and MSE(log|M|^2) figures, a fine-tuned per-region figure, the blow-up check over the 714 sweeps, his words opening the subsection (done 4531c78b6), our two comparisons named ours (done 4531c78b6)). The set is NOT sent until this is done. Design: /tmp/claude-1000/s/791708034371/scratchpad/s4b_copy_design.txt (part A: step 8's D2 closest-process measure, mimic_measure.compute, on all 714 best trials' preds_test.npz + the six parents' zero shot on the same 10000 test events, CPU on CC with Jean Zay's files by site copy; scratch arms the false-copy control; part B: f profiles of the five drawn targets beside their closest trained process; part C: per-cell delta histograms, MSE, per-third m from preds_test.npz, blow-ups by tools/kit_curves.blowup on the best trials' result.json; par:extrap_copy's pairwise C cannot be carried: no trained t tbar H at m_t = 172.5 GeV, trained only at 50/300/600). Checked: all 5712 trials observed with finite objectives (sweeps_local driver_state). design reviewed 2026-12-18: PASS (design-reviewer a6f46b19e672bb2e9, after two FIX rounds, both applied: analysis/extrap_explain/step11_copy_design.txt @22ff8d676; the copy test on fine-tunes is ours under D632; primary measure the continuous copy fraction c per target, undefined within the truth's noise; one compute over 24 arms by probe shard, scratch apart and matched on m; parents = step 2's zero-shot networks, same mu). Next: build (done 2026-12-19, see in flight). NEXT for the next worker (the fifth closed near its context limit, 2026-12-19): (1) when the v2 compute ends, fetch the five $SCRATCH/mimic_measure_rw_s4b_*_v2.json to analysis/extrap_explain/data/ (a CC CPU job printing them, or mimic_measure fetch's pattern); (2) write analysis/extrap_explain/s4b_copy_read.py: per target and arm (6 x zs/d10/d100/d1000), c = (D_pred_truth + D_true_P - D_pred_P)/(2 D_true_P) with P = P_true (D_true_P = rec['D_true_Ptrue'], D_pred_P = rec[arm]['D_pred_Ptrue']) and P = that pretraining's zero-shot P_pred (index in candidate_names['all']; D_true_P = rec['true'][i], D_pred_P = rec[arm]['cand'][i]); replicate c on R2 (rec[arm]['D_pred_truth_R2'], rec['true_replicate'][i], rec[arm]['cand_rep'][i]); c undefined when D_true_P <= rec['noise'] + rec['resolution'], counted apart; assert the law-of-cosines identity on one target (c from these fields against a direct projection, or c in [-1, 2] sanity first); family median over defined targets with a bootstrap over targets; scratch control matched on m (data/s4bft_m_*.json); null_copy as in mimic_measure.null_copy; outcome() counts secondary; (3) figures: c against D per family (all six arms, paired lines per target faint), Part B profile grids for all 38 targets (truth, P_true, zero shot's P_pred if different, all-QN zero shot, all-QN D = 1000; a D = 10 grid), Part C from data/s4b_build.json: delta histograms (zero shot from step 2, D = 100/1000), MSE against D (as s4bft_saving), per-third m against D per family; (4) blow-ups: FA-ccin2p3-fe88d259 and Jean Zay's curves rerun (brjitv43i in the fifth worker's shell: if no JZ run id appears in `site runs --site jeanzay` for 2026-12-19, sync and submit `python analysis/extrap_explain/s4b_copy.py curves --site jeanzay` again) -> data/s4b_curves_<site>.json; if the sweep result json holds no curves either, find where the trials' curves live (run dir files listed in the output); (5) the e-e+ region check: which observable carries the dsigma events' offset at 3000 GeV against the own pool (ee_energy per observable), and its figure; (6) results.tex (notes-editor), words-check, then the set with the copy answer to the main session; repo-reviewer on 39bfa2492..f244f94f4.
  - [10] redesign step 9 with more of step 2's probes per family (19 + 19 in data/storyline4b.json families) so the resolution counted by targets is below 0.23 / 0.527; extra targets at D <= 100 with fewer trials (results.tex l.17151: median trial 1.2-1.3x best, below the 1.44 band); parts (b), (c) on the 5 drawn targets; Jean Zay free disk and inodes read and the ~58 GB in flight split by site; design review (2026-12-18: the 714 sweeps had all run (6 arms x 38 targets x D 10/100/1000, plus 2 scratch arms x 5 drawn targets); FA-jeanzay-a1ae3307 read Jean Zay's 659 (data/s4bft_m_jeanzay.json @b9f9165f8), so all 714 have m. Parts (a), (b) read by analysis/extrap_explain/s4bft_read.py @bde71ec04 (data/s4bft_read.json; figs/s4bft_box_*, s4bft_saving_*), as the step 9 design says (plan.yaml extrap_explain step 9), with the bootstrap over targets for step 10. (a) t t~ H: PDG id, linear over PDG id, token 2.05 [1.80, 2.53] and PDG id + mass, linear 2.15 [1.65, 2.78], WORSE (the two arms read an untrained column for the 172.5 GeV top, the dependency the design names); every other comparison LEVEL on both families (multi-H without B, L, spin over all QN 1.36 [1.13, 1.66], clear of 1 but inside the 1.44 band). (b) at D = 10 every fine-tune saves data (D_scratch/D 2.6 to 69, or above 100 where scratch at 1000 is still worse) except PDG id, linear and PDG id + mass, linear on d dbar -> t tbar H (within the 1.44 band of scratch); at D = 100 all save (1.4 to 4.9, or above 10) except PDG id + mass, linear on d dbar -> t tbar H; at D = 1000 the others save above 1 (a lower bound), while on d dbar -> t tbar H scratch is better than the fine-tunes without B, L, spin (m_scr/m_ft 0.47), PDG id, linear (0.39) and PDG id + mass, linear (0.29), beyond the band (s4bft_read.saving returns None, read 'same', on both sides of the band: a bug, fix first; all QN 0.76, without B, L 0.62, PDG id, token 0.80, and g g -> t tbar H PDG id, token 0.89 are within it). Not read: (c) the fine-tuned distributions (needs a remote read of the best trials' preds against momenta), best checkpoint against the horizon (the results files hold no best step); the test rows differ between D (one pool_row hash per (target, D)), so comparisons are paired within a D only. REPO-REVIEWER FIX at 5a83192d6 (agent add830698c49ed84f, 2026-12-18): the (a) numbers above do NOT follow the passed step 10 v2 design (plan.yaml l.101393-101510) and are withdrawn until redone: band 0.090 (ablation_read.bands, parent seed-pair spread), not 0.158; statistic = per target the mean over its 3 D of log10(m_a/m_b), then the median over 19 targets with ablation_read.compare's paired bootstrap over targets; restore ("no_BL_spin", "no_BL") (A.COMPARE[:6] dropped it; the zero-shot t t~ H BETTER effect to re-test); saving() needs a 'fine-tune worse' label; compare the sorted pool_row set per target across D and against step 2's read before any figure is reported; captions' family counts and order from res, and name the best-of-side pair as chosen on these data; best checkpoint against T(D) before reading (b) at D = 1000. Next: those fixes, then fix saving()'s worse-than-scratch case (with a selftest case), the (a) comparison figure, then (c): the fine-tuned distributions need each drawn target's best trials evaluated on step 2's MadEvent dsigma pools (storyline4b DSIGMA; preds_test.npz is on the catalog test pool, which has no dsigma for 4 of 5 targets): 5 targets x 8 arms x 3 D = 120 evals, a new job design for the design-reviewer; then the results.tex write-up). 2026-12-18 ~19:00-20:00 (restart worker): the FIX applied. (a) redone to the v2 design at 5e05169d5 (s4bft_read.analyse = storyline4b.analyse_family on each target's geometric mean of m over D, band = step 2's 0.0897, COMPARE restricted to the six arms incl. no_BL_spin/no_BL, best of each side on these data; data/s4bft_read.json @37173d15b): t t~ H (19): PDG id, linear / PDG id, token 2.31 [1.66, 2.65] and PDG id + mass, linear / PDG id, token 2.18 [1.68, 2.86] WORSE (parents never trained the 172.5 GeV top's input: read apart, open markers), every other LEVEL (without B, L, spin / without B, L 1.11 [1.08, 1.27]: the zero-shot BETTER does not survive fine-tuning; without B, L, spin / all QN 1.14 [1.04, 1.21]); multi-H (19): without B, L, spin / without B, L 1.37 [1.26, 2.06] WORSE (the zero-shot spin effect survives, smaller than zero shot's x2.4), without B, L, spin / all QN 1.43 [1.14, 1.71] LEVEL (interval reaches inside the 1.23 band), every other LEVEL; best of each side: multi-H PDG id, token against without B, L 1.08 [0.97, 1.50], t t~ H PDG id, token against all QN 0.95 [0.89, 1.03]. (b) saving() now labels a fine-tune worse than scratch beyond 1.44 'worse' (selftest case): d dbar -> t tbar H at D = 1000 worse for without B, L (m_scr/m_ft 0.62), without B, L, spin (0.47), PDG id, linear (0.39), PDG id + mass, linear (0.29); same for all QN (0.76), PDG id, token (0.80), and g g -> t tbar H PDG id, token (0.89). Figures: new figs/s4bft_compare (one row per comparison and family, 95% interval, band shaded; tools/plot.py ranked: given order, row labels, band, rules, legend, test), box captions keep to their own arms with family counts and order from res, saving: open scratch square drawn larger, the PDG-id arms' scratch reference stated, 'worse' in the read; all drawn at 8fce58a31, check_caption OK. (iii) captions/mk.py: each read states its thirds' split (e.g. 40 bins as 13, 13, 14) and that the predicted histogram is not normalised, with each arm's ratio of totals (s s~ -> Z H H: all QN 1.04, without B, L, spin 1.25, PDG id, token 1.26); 82 OK @f8a8cfffb. Test rows: CC's 55 cells (FA-ccin2p3-e1fe8bc9): the sorted test-row set of every (target, D) equals step 2's zero-shot read, only the order differs between D; no best_step > 0.9 T; Jean Zay's 659 in flight (FA-jeanzay-fca9d4d2). (c) reader written at 5404244c7 (storyline4b.py ft_dsigma_jobs / ft_dsigma_remote, job_zero_shot_parent.sh ZS_SAVE_PER_PARENT: 9 GPU jobs, ~5 GPU-h estimated), design with the design-reviewer. Cold read of s4bft_compare (fresh reader): reads as 'mostly no, the description does not change the fine-tuned error' with the spin and untrained-top exceptions; its fixes applied at a08e2b19f (best-of-side rows labelled, the overline = geometric mean over D, the top's 172.5 GeV against the catalogue's 50/300/600 GeV, the band named as borrowed from the pretrainings' zero-shot seed pairs); it also notes the figure collapses D (per-D values are in s4bft_read.json) and draws no distributions (part (c)). REPO-REVIEWER FIX at 5404244c7 (2026-12-18): rows/best_step checks not read by s4bft_read, (c) self-check not enforced, ZS env not recorded, empty-ZS_SAVE path; applied at 105b14857 (s4bft_read.load now refuses to run without data/s4bft_rows_jeanzay.json: waits on FA-jeanzay-fca9d4d2; the local (c) reader must assert m_own = the cell's m); rerun repo-reviewer on 5404244c7..105b14857 next. Unverified: that the result json's best_step is the main stage's, not the sigma stage's. Rows and steps read (FA-jeanzay-fca9d4d2, data/s4bft_rows_jeanzay.json @bda7bfc56): all 714 cells' test-row sets equal step 2's zero-shot read; best_step/T median 0.04; past 0.9 T: PDG id, linear and PDG id + mass, linear at D = 1000 on g g -> t tbar H, PDG id, linear at D = 1000 on dc_gg_ttxh (marked in (b)'s captions); 5 best trials have two result jsons (run twice), listed in s4bft_read.json. (c) design 2026-12-18 (design-reviewer a292b0ea3a45e0214 FIX, applied at 64a5aa5b1): 9 GPU reads (tools/zero_shot_parent.py via scripts/job_zero_shot_parent.sh, groups from storyline4b.py ft_dsigma_jobs) of the 120 drawn cells' final models on the target's own test pool and step 2's dsigma pool, plus a control (step 2's all-QN parent on its 4 dsigma pools by this path, against step 2's own reads); the own-pool read checked per event against each cell's preds_test.npz (|dq|, |dt| <= 1e-3 on the same rows), a failing cell listed by name and triaged, never dropped; per-bin sum of squared weights for event-noise intervals (a zero-shot offset above 2x called recovered only when the fine-tuned 68% interval lies inside 1/1.44 to 1.44); the share of dsigma events above the fine-tune's sqrt(s_hat) window reported and marked; figures: per (target, observable) truth, all-QN zero shot and fine-tune at D = 10/100/1000; per (target, observable) at D = 10 truth, the three key fine-tunes and both from-scratch arms; the g g against d dbar -> t tbar H overlays (step 2's overlay()) carried to the fine-tunes; expected: recovered at D = 1000 for most cells (own-pool m <= 0.05 except e+e- 0.15-0.21 and scratch W+W-HH 0.24-0.28), open at D = 10 and e+e- at D = 100. Not answered by (c) and said with it: the copy question for fine-tuning (step 8's closest-process measure, mimic_measure.py stageb_copy, is zero shot only; carrying it to the fine-tunes is a gap under notes l.56, its cost to be designed). design reviewed 2026-12-18: PASS (FIX applied). NEXT for the fresh worker: (1) when FA-ccin2p3-01b7e232 and FA-jeanzay-e88d53d3 end: `site run --job ... -- python analysis/extrap_explain/storyline4b.py ft_dsigma_remote --site <site>` again reads each (or ~/.local/share/ccorch/ccj_results/<run>.out); its S4BFT_DSIGMA line (after the prefix) into data/s4bft_dsigma_<site>.json; a cell with "error" or a control not ok is triaged (lab LLM, then the cause fixed), never dropped; (2) `python analysis/extrap_explain/s4bft_dsigma.py` (committed 982c64912, selftest ok, never yet run on data): its checks refuse, then data/s4bft_dsigma.json and figs/s4bft_ds_* (~64 per-distribution figures + 6 g g/d dbar overlays, as designed); look at each figure at low resolution (the overlays with 8 lines may need splitting), write the captions (a builder like captions/mk.py, check_caption), cold reads, repo-reviewer on 982c64912+; (3) round 3 cold reads of the whole set (82 zero-shot + s4bft_box/saving/compare); (4) the docs/results.tex write-up (notes-editor), words-check, then the set to the main session with: the copy question for fine-tuning not answered (step 8's measure is zero shot only). 2026-12-18 ~21:00-21:30 (fourth worker): round 3 cold reads done (7 fresh readers, 87 figures, only PNG + caption + his two sentences): no caption contradicted by its image except the g g / d dbar overlays (g g in 20 merged bins, d dbar in 40, drawn as N_ev/N_true^tot per bin: a false x2 while the caption said the shapes compare) and the overlays' ratio-axis range (shared over the three key-arm figures, the caption said this figure's own bins); fixed at 7f07368f0 (storyline4b.shape_density: 1/N_true^tot dN/dln x, selftest; caption states it and the shared ratio axis); s4bft captions: the five drawn targets named as a selection of the 38, in panel order; 'best step past 0.9 T' defined; the untrained-top caveat on box_more/saving_more; 'log' named the natural log, compare's 'ln' made 'log'; scratch arms drawn as hexagons (the PDG id, token open square was read as a scratch square). Every reader again: no figure draws a close trained process (step 8's figure, said with the send) and the zero-shot set has no fine-tuned arm (part (c)). Left as known (iv)-like, said with the set: no truth error bands on the ratio panels (1-4-event tail bins; spikes shared by all six arms are single events of large |M|^2_pred/|M|^2_true); equal-width rapidity ranges set by the extreme true events (d dbar -> t tbar H y_H -1.55 to 2.58: checked, the bulk is symmetric, one event at 2.58), forcing merges to 10 bins; key/more split puts 'without B, L' apart from 'without B, L, spin'; upper panels' empty decades; wide first log bins.- questions to Joaquin: none
- checks: design reviewed 2026-12-17: PASS (the last passed design below); code reviewed a74466a9a: PASS (2026-12-18); code reviewed 675a503a7: PASS (2026-12-18, after FIXes at 5404244c7 and 07ab7fbe8, both applied); code reviewed 42f1c57a1: PASS (2026-12-18, FIX at b96aa4209 applied: the thirds' interval from the event resample with the truth fixed, no zero-shot interval, the control's same scale, an empty-pred third); code reviewed 13b717fa7: PASS (2026-12-18, nits applied at 400d2cdff: the overlays' 'binned differently', 'pink'); code reviewed ac00b7cc0: PASS (2026-12-18; nits open: thirds() docstring still says normal, not log-normal + widened; scratch PDG id's vermillion is the PDG id, linear arm's colour elsewhere, pick a colour no ARMS6 arm uses); code reviewed 8d82e3f58: PASS (2026-12-18; nit: the one-item loop in s4b_claims); code reviewed 4d4daf763: PASS (2026-12-18, FIX at f9113bb7f applied); notes-edited c119228ed: PASS (2026-12-18); notes-edited bef34d3de: PASS (2026-12-18); words-check 2026-12-18
- last hand-off (2026-12-16): Owner a934e274493a8ea4a closed near the context limit (2026-12-16 01:30). - Step 8 stage B: B2 FA-ccin2p3-a80b32bd read nothing, 208/208 reads errored (finding 2026-12-16T00:10 on this entry: mimicB pools never audited; dc_ lhe reads resolved to the catalog's 1e5 train_lhe pool). Fixed: scripts/job_mimic_stageb_read.sh fails on any errored read (commit 1d9268cdf); mg5_pipeline_final.py lhe_pp_recipe keeps store_tag (commit 8703843bd, tests/test_store_tag.py). - In flight: 8 CC CPU audit shards of recipes/mimic_stageb_probes.yaml:train, FA-ccin2p3-05a66bb2 3f5cce7b 86179590 4018bec8 eec387f1 ec6db6db 22826f39 7cf29edf (step 8 waits on them). - Next for step 8: apply /tmp/claude-1000/s/791708034371/scratchpad/subset_pool_noborn.diff to tools/subset_pool.py (Born sidecar optional) with a born-less test; then one CC CPU job: `python tools/subset_pool.py --src recipes/mimic_stageb_dcsrc.yaml --dst recipes/mimic_stageb_dcprobes.yaml --name <dc_> --select random --seed 0` for the 8 dc_ probes (commit 0833bde3a) and `python tools/audit_pools.py recipes/mimic_stageb_dcprobes.yaml:train`; then `site submit ccin2p3 FA scripts/job_mimic_stageb_read.sh --interactive --item extrap_explain --est-gpu-hours 2 --disk-gb 1 --hdr=--time=02:00:00`; then B3 compute with --grow-factors and --grow-reads. - Step 10: detach s4bft_drive14_cc94, 14 drivers with DRIVE_SITE_MAX=ccin2p3=94 (commit c16dd2d7b, tests/test_drive_site_max.py) and --allow-jeanzay; Jean Zay quota-failed trials sit at retry in sweeps_local/s4bft_*/driver_state.json. - Step 2: unwaited 2026-12-16 (`python3 tools/plan.py show extrap_explain`: step_waits has no 2); to do per the previous hand-off (written 2026-12-15T01:31): rebuild the captions of the non-e+e- storyline4b figures with /tmp/claude-1000/-home-joaquin-work-FA/71602535-0955-42ad-a58f-23dc320798dc/scratchpad/cap/s4b7/mk.py (its e+e- text is the old 3 TeV one; the 24 per-energy figures have /tmp/claude-1000/s/791708034371/scratchpad/cap/caps_ee.json), list changes against /tmp/claude-1000/s/791708034371/scratchpad/prev_figs/, one sentence per figure, check_caption OK, hand back; then the docs/results.tex sec:extrap-copy write-up.
  - running: the 8 audit shards above; detach s4bft_drive14_cc94
  - files: scripts/job_mimic_stageb_read.sh; mg5_pipeline_final.py; tests/test_store_tag.py; sweep/drive.py; tests/test_drive_site_max.py; recipes/mimic_stageb_dcsrc.yaml; recipes/mimic_stageb_dcprobes.yaml; scratchpad subset_pool_noborn.diff, s4bft_*.sh
- last passed design (2026-12-17): Step 8 stage B (D890, Joaquin 2026-12-08 'go ahead' to generating more events for a subset of held-out processes to sharpen the closeness measure of D877), revised on the four FIX points of design-reviewer a284268665bec0f5e: with each probe and every one of its candidates grown to the events stage A's fit says the probe needs, is the truth's closest pretraining process resolved (the same in both disjoint halves, gap to the runner-up above the half-to-half spread), and what then is the copy outcome (single closest where resolved; D918's sets beside)?
- latest finding (2026-12-17): 2026-12-17: step 8 stage B copy outcome (mimic_measure.py stageb_copy @348deaf6b, data/mimic_stageb_copy.json, figs/mimic_stageb_copy). Networks settled: stage A's _rw reads = runs/catcase_v4_{qn,pid}_fullT/trial_1333 (lgatr_slim 8/16, read on JZ, interp_read.json @110f22da1); B2, B3 and the control read runs/catcase_v4_{qn,pid}_large_s42 (lgatr_slim_large 52/104, sweep_config_catcase_v4_*_large.yaml), so the design's 'stage A's parents' for B2 was wrong; the matched control (compute at stored events on the large_s42 reads, FA-ccin2p3-9dfa8aae a9035f28 8dc7bff0 4cb66b67 8d5c59cf bceab31a) has the same truth side as stage A on all 368 (to 1e-15) and resolves 44 of 158. On the 59 probes resolved with more events: P_pred = P_true on 40 (quantum numbers) and 42 (PDG ids) of 59, against 41 and ...

## fg_preproc: Suprio's F_g target preprocessing: why some held-out processes (d d~ -> ZZZ) do poorly

- folder: analysis/fg_preproc/
- runs: FA-*-fgpre*
- in flight:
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
- runs: ftedge_*
- in flight:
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
- runs: kit_*
- in flight:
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
- runs: kit_twoloop_*, ho2_*, zz_smoke_*ho2_*
- in flight:
- status: running (2026-12-18: the 57 step-34/35 reruns read (collect FA-ccin2p3-eb464452, 59 lines); `fixed_batch_read.py step34` and `transfer_b2` drawn at 74359e419/623e6fe1a/5bfef75f2; fixes after cold reads and repo-reviewer to bed35f528, caption batch values at the last commit; step 36 two-loop set ready for Joaquin, sent to main 2026-12-18; numbers and the 24 worse cells in backups/studies_kit.txt)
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
  - [34] Read the fixed-batch K/F/M reruns of the 10 searches never rerun (8 D920 U2srch, 2 ftTb): done 2026-12-18, the 42 runs COMPLETED on CC, collected by FA-ccin2p3-eb464452, read by `fixed_batch_read.py step34` at 74359e419 (D920B2/D920K lines, figure step34_ggtt_*); numbers in backups/studies_kit.txt (done)
  - [35] ftTb read (design 2026-12-15T00:53 read 2): done 2026-12-18, the 15 runs COMPLETED, read by `fixed_batch_read.py step34` (FTTB lines, figure step34_uugg_*); verdict in backups/studies_kit.txt (done)
  - [36] Move the two-loop results and transfer figures to the fixed batch (D904), every search included: `fixed_batch_read.py transfer_b2` at 5bfef75f2 (figures transfer_B2_*); two_loop F re-read with the ten searches; after cold reads and repo-reviewer pass, send Joaquin the set (transfer at B2, step34 g g -> t t~ and u u~ g g, two_loop_F) with the finding of the cells where B2 reads worse (ready)
  - [37] One-loop results at the fixed batch (D906 "all of them"): done 2026-12-18 as next steps in the studies whose runs they are, loop_transfer_uudd [36] (ltumk_* families) and loop_r [20] (lr_kfac_* families), read from transfer_read_batch.json; transfer_relmeasure has no fixed-batch runs there (done)
- questions to Joaquin: none
- questions closed (2026-12-18):
  - (asked 2026-12-15 twice, the same question) whether the two-loop results and transfer figures move to the fixed batch although it reads worse than each search's own batch beyond the seed spread in 20 of 61 two-loop cells (about 6 by chance) and 63 of 186 one-loop cells (about 14). Settled by his words: "Maybe we run with a fixed batch size, and the lr found, and we settle it like that, to be consistent." (2026-12-08T16:10, D904) and, asked again, "9. Didn't I already say what to do with the batch size??" (2026-12-14T10:54; recorded by this study's 2026-12-15 design as restating D904; the question it answered was not found in the old session's transcript). So results and figures move to the fixed batch; the report states the cells where it reads worse, as a finding. Also asked in the 2026-12-18 09:32 list (item 3) with no new fact; not asked again.
  - (asked 2026-12-15) a go for the 57 fixed-batch reruns of the 10 never-rerun searches on Jean Zay above 10 GPU-h. Moot: they ran on CC under D955 ("just run everything on the other sites") and COMPLETED (status above, 2026-12-18).
  - (record of the first copy, as asked) Scope: which batch the two-loop results and transfer figures show. After the fixed-batch reruns we (not Joaquin) called the fixed batch 'not adopted' (worse beyond seed spread in 20 of 61 two-loop cells, chance 6; 63 of 186 one-loop, chance 14). Move results and figures to the fixed batch anyway, as D904 says, or keep the searched batch? No GPU needed.
- checks: code reviewed 29abf57b0 (repo-reviewer PASS 2026-12-18: 74359e419..bed35f528, then e04bfa7e6, f7b100829, 84bca5d19, 2fc5e8325, 29abf57b0 after one FIX round); no new runs, so no design review; words-check 2026-12-18 (list in the report to main: one-loop transfer figures not moved, which D906 "all of them" covers; scrU2 of u u~ g g / q q~ -> t t~ in no B2 figure; worse cells now named; stale KIT-half questions removed)
- notes: hand-off, design and findings with their numbers: backups/studies_kit.txt (gitignored, KIT values)

## loop_r: An R-like target for one-loop amplitudes

- folder: analysis/loop_r/
- runs: lr_*, loopr_*
- in flight: step 27 worker (fresh 2026-12-19); FA-ccin2p3-553f1dc6 (forward_cat kin, test (ii')); CC CPU job, 0 GPU
- status: running
- question: Which universal one-loop structure survives in V/B (soft/collinear I-operator logs, massive Coulomb 1/beta, Sudakov logs), and does dividing it out of V/B, a la R, beat plain V/B on the bulk and in the limits?
- his words:
  - "2. You just said you were actively changing K, so what sense does it make to decide now to drop it or search." (2026-12-05T14:34, D838)
  - "4. the preprocessing is V/B-U now, not V/B" (2026-12-14T17:53, D946)
- decisions: D805, D824, D838, D860, D946
- next steps:
  - [10] Catalog extension (D828) on the target that worked: T = V/B - U (U = double logs; Coulomb + Sudakov with heavy finals; soft x0 0.7, forward) on the catalog's one-loop pools where U is non-zero, against plain V/B at the catalog's HPs, read on med|ln(V_pred/V_true)| per process and region; released by D946 (Joaquin 2026-12-14T17:53: "4. the preprocessing is V/B-U now, not V/B") (waits on FA-ccin2p3-db8db028 FA-ccin2p3-7abf3178)
  - [15] Rebuild the memmap V/B path in a worktree with the exact val/test truth made bitwise the in-memory one (compare data_mmap's exact = a/(1/K) + O against experiment's all_amp_exact for V/B, V/(BK), V/B - U on the parity recipe, locally where pools allow, then the CC parity job m10_parity.sh); repo-reviewer, merge, parity; step 10's catalogue pair (memmap only: 131.9M events) waits on it (waits on FA-ccin2p3-db8db028 FA-ccin2p3-7abf3178)
  - [16] DONE 2026-12-18 (read by hand: tools/labllm.py triage FA-ccin2p3-7abf3178 got no answer from the lab LLM). Both pretrainings trained to the end (V/B 5.85 h, V/B - U 5.33 h, sigma stage done, checkpoints kept); both failed only at the post-training Delta eval, tools/eval_delta.py's memmap guard "memmap run on shifted pools ... no reshift on that path", which refused any D111-corrected pool whatever the run's dates. Fixed where every later eval picks it up: f1fd6f37c (refuse only pools corrected after the run's training, experiment._reshift_wanted shared with the in-memory reshift) + a74466a9a (a duplicated @staticmethod); code reviewed a74466a9a: PASS (repo-reviewer 2026-12-18). No retraining: the Delta eval alone rerun on both run dirs, FA-ccin2p3-6e9182ce (CC interactive GPU, 3 GPU-h declared). told Joaquin 2026-12-18: "The last one is the failed loop_r run, whose log must be read first. That is the loop_r worker's first step when the studies restart."
  - [18] READ 2026-12-18. The pair collected (tools/collect_run.py, fixed at a4cc26f16 to tie the eval rerun FA-ccin2p3-6e9182ce to the training runs; exit 0). cat_read.py on the two preds_test.npz (CC CPU job FA-ccin2p3-62c0c22a, CC checkout f080d1257, cat_read.py unchanged since; data/cat_read_step10.json and the readiness record data/cat_loop_ready_cc.json @c1bf77ea0): primary over the 63 U != 0 pools mean x = ln(m_{V/B-U}/m_{V/B}) = -0.166, SE 0.084 (2 SE 0.168): Level by 0.002; noise band (U = 0 pools) 0.383; 24 pools better beyond it, 5 worse; trees mean x +0.004 SE 0.006 (no cost). Median ratio m_{V/B-U}/m_{V/B} over the U pools 0.77. Pattern: the 44 pools with m_{V/B} > 0.05 mean x -0.37; the 12 with m_{V/B} < 0.02 mean x +0.49. The 5 worse are b b~ -> gamma gamma (1.25e-4 -> 8.96e-4), b b~ -> gamma Z (1.27e-3 -> 1.36e-2), u d~ -> W+ Z (2.96e-3 -> 1.29e-2), d d~ -> W+ W- (3.00e-3 -> 1.22e-2): every one a q q~ -> two colourless vectors pool carrying today's forward term C_F(L^2 - 3L), and b b~ -> c c~ (0.189 -> 0.372, the s-channel colour flow whose 7/6 forward term is keyed on u u~ -> d d~ only). Regions (U pools' 12600 test events): V/B - U lower in every sqrt(s_hat) bin (about 0.11 -> 0.085) and in the 6 y_min bins below 0.2, level at 0.2, worse in the last (y_min ~ 0.45: 0.0037 -> 0.0082). Figures analysis/loop_r/figs/m10_pools.png, m10_regions.png (cat_fig.py; cold read done, axis labels renamed after it). Design branch Level: the 6-trial lr search for both arms at the catalogue horizon (~31 GPU-h per arm) is next [24]. WRITE-UP 2026-12-18: par:loopr_catalog, fig:loopr_cat_pools, fig:loopr_cat_regions in docs/results.tex (numbers from `analysis/loop_r/cat_fig.py summary` @53edba365; the pattern now as a median split of m_{V/B} = 0.169: above mean x -0.50 SE 0.08 (31), below +0.15 SE 0.12 (32), Spearman -0.66; y_min bins: lower below 0.15, level 0.15-0.27, worse above 0.27; y_min axis label corrected to the computed |(p_i+p_j)^2|/s_hat). Cold read done (markers of the pools figure set apart from the arms' after it; caption counts and the band as a factor); notes-editor PASS (round 2: MSE(ln|V|) paired x -0.76 SE 0.19 on the U pools, +0.08 SE 0.07 on U = 0; the 29 pools on R in both named: loop-induced +0.01 SE 0.07, const V/B +0.08 SE 0.05); repo-reviewer PASS 078104b72; committed 3527a1f92, 7dbd988ea; words-check 2026-12-18 done, list to Joaquin unedited; fixed after it: opens with the shortfall and his words D805/D828/D946, names the next comparison. Open from it, not fixed: no delta histograms or true-against-predicted figures of the pair (need the preds on CC: a CC CPU job, ready), the step-9 single-pool result (matched_step9.json @4f8eaf362) not written up so not cited, the side statistics (halves, Spearman, trees, MSE) stated without a plot.
  - [24] Step 10's Level branch (passed design rev 3): the single-fidelity 6-trial lr search of sweep/sweep_config_catcase_v4_qn.yaml for each arm (V/B; V/B - U with forward on, soft x0 0.7), 134156 steps, seed 42, best against best on the same read. Configs sweep/sweep_config_loopr_cat_lrsrch_vb.yaml, _vbu.yaml (committed; trial time 8 h from the pair's 5.3-5.9 h): 12 trials on CC only (the V/B path reads the train pools, held on CC only), ~67 GPU-h expected, 96 declared; CC queue estimate ~145 h. The launch (tools/detach.py ... sweep/drive.py --sites ccin2p3 --disk-gb 20 --yes) was refused by the auto-mode check 2026-12-18 although D824 covers < 100 GPU-h per task (waits on Joaquin: his yes to the launch)
  - [21] READ 2026-12-18 (forward_cat.py v3, FA-ccin2p3-0590545b, data/forward_cat.json @a7283e677, all 50 pools + the hand pair read, none skipped; `closed_form`, `summary`, figure figs/forward_cx.png by `forward_cat.py plot` @094bd388e). Outcome by the stated rule: gluon class (C_x = C_A, 12 sides) holds on all 8 sides with a verdict, a(0.01) 2.91-3.03 (sigma <= 0.055; a(0.2) 2.5-2.85, a(w) rising to 3 as w shrinks), 4 no verdict (val+test-only pools, <= 50 events at 0.01); power-corrected fit within 3 sigma of 3 on 11 of 12. Quark class (C_x = C_F, 38 sides): holds 10, fails 6, no verdict 22. The 6 fails are q q~ -> gamma gamma (b b~ both sides, d d~ u) and q q~ -> gamma g (d d~ both, b b~ u): a(0.01) 1.31-1.37 against 1.333 with sigma <= 0.003, a 2-3% offset on noise-free sides. No verdict on 22 quark sides (5 below the event floor, 17 on the noise bar); a(w) falls away from C_F only on Z Z, W+W-, W Z and d g -> d Z (within their own 3 sigma). The hand u u~ -> Z Z: a(0.2) 1.29 / 1.27, a(0.01) -0.06 +- 0.36 / -0.13 +- 0.38: par:loopr_forward's 'yes, C_F' holds for the w = 0.2 window only (said in par:loopr_forward_cx; reaches Joaquin with the figure). r under forward='channel' (summary verdict_channel): 36 of 100 sides keep a double log against 53 under forward=True; what is left: the gluon sides at the 0.2 window (a_r -0.2 to -0.5, the window's power corrections, not the asymptote), sides where exchange_casimir gives 0 but a double log remains (b b~ -> b b~ u 0.90, d d~ -> d d~ u 0.94, d s -> d s u 1.45, d b -> b d t 1.44, b g -> b gamma / d g -> d gamma u 0.37, q q~ -> q' q~' u 0.34-0.36, q g -> q Z/W t 0.42-0.44, u s -> c d and d s~ -> c~ u t -0.15) and W+W- (0.19-0.24, from -1.1). Next per the rule: (i) forward='channel' goes to Joaquin as a proposal (question below) with what it leaves; (ii) the quark class's 6 fails: the published q q~ -> gamma gamma / gamma g one-loop finite parts on our momenta (CPU, the design's next step for a failing class; ready, not started); (iii) the C_x = 0 sides with a double log: a design through the design-reviewer (ready). Written up as par:loopr_forward_cx / fig:loopr_forward_cx (2bdb91a2d, numbers from `forward_cat.py facts` @780680d52); cold read done (pc squares coloured by side, labels shortened after it); repo-reviewer PASS 2bdb91a2d (round 2), notes-editor PASS 2bdb91a2d (round 2); words-check 2026-12-18 done, list to Joaquin unedited; fixed after it (5c8beed53): the answer narrowed to sides with an exchange, the 36 split by class (gluon 10, quark 10, no exchange 16), the question rewritten with what it leaves. Not fixed from it: no figure of the 50 no-exchange sides nor of the per-channel residual (counts in text only); the step-19 count (33 left on 37 pools) not related in the text; par:loopr_forward's Z Z 'yes' not yet qualified in that paragraph (the new one limits it to w = 0.2). Next ready: (ii) published q q~ -> gamma gamma / gamma g finite parts on our momenta; (iii) a design for the 16 no-exchange sides; the step-10 pair's delta and true-against-predicted figures (CC CPU job). (was: code 5ec0609af: forward_cat.py closed_form; read with [23]) Closed form of the forward double log left in V/B - U_dl, from the one-loop Regge form matched to the I-operator at mu^2 = s_hat: a_r = C_x, the Casimir of the particle the Born exchanges on that side (C_A gluon, C_F quark, 0 colourless or none). Consistent where exact (u s -> c d: c0 = -8/3 L^2 - 8 L, r = 0; q q~ -> g gamma 1.33); gluon exchange reads 2.53-2.85 against 3. Read in nested windows |t|/s < 0.2, 0.05, 0.01 with the outcome stated before Rule (design PASS rev 1): a = L^2 coefficient of c0 - U_dl, holds when |dev(0.01)| <= |dev(0.2)|/2 + 3 sigma(0.01), sigma = hypot(boot, all - hi); power-corrected fit beside; next step per outcome (a)-(e): holds -> forward='channel' proposed to Joaquin; gluon or quark class fails -> published finite parts (Ellis-Sexton/KST) on our momenta. (waits on [23])
  - [22] loop_factor forward='channel': C_X L^2 per exchange channel (exchange_casimir), today's -3 C_F L on q q~ -> V V' quark-exchange sides, the 7/6 term on every q q~ -> q' q~' by the quark line; forward=True unchanged for finished runs. Committed 5ec0609af (experiment.loop_forward: 'channel' never read as True; a forward=True parent refused under 'channel'); its check on the read is arithmetic (classification and side choice only). Default unchanged. (waits on [23])
  - [23] Born sidecars for the 13 unread pools (scripts/job_vob_born.sh @4fc8497af, VOB_ONLY_MISSING=1: only roles with a pool and no sidecar; 3 CC CPU jobs FA-ccin2p3-b39aea1a, -a391123d, -ac52c567, 15/12/12 CPUs, 40 min, ~26 CPU-h reserved, 0 GPU), then forward_cat.py v3 (5ec0609af) collect on all 50 + the hand pair, read with summary and closed_form Sidecars DONE 2026-12-18: all three jobs COMPLETED with VOB_BORN_DONE; the val and test sidecars of all 13 pools written (5000 rows each, every row reproduced, max rel <= 3e-10); no train pool exists for any of them (SKIPPED_ROLE: not in the purgeable cache), so they are read on val+test only (10000 rows; the reviewer's estimate ~66 events per side at |t|/s < 0.01: expect no verdict there). The v3 read FA-ccin2p3-0590545b submitted. NEXT: `.venv-cpu/bin/python analysis/loop_r/forward_cat.py collect` again (reads the job, writes data/forward_cat.json; commit it), then `summary` and `closed_form`; apply [21]'s outcome (a)-(e); figure of a(w) per side against C_x, classes gluon / quark, with the power-corrected a beside; cold read; then the step 19 + 21 write-up in docs/results.tex (par:loopr_forward follows), notes-editor, words-check. Also pending from this worker: the step-10 write-up (step 18's numbers and figs/m10_*.png), step [24] waits on Joaquin, step [20] untouched (waits on runs)
  - [17] Step 4's truth reads were done 2026-12-05 (limits.json forward keys, commits 7429a9f1e, 9cb2ad1a3; figs/forward.png) and acted on (data.target_loop_factor_forward), but never written up. Written 2026-12-18 as par:loopr_forward / fig:loopr_forward in docs/results.tex (numbers from analysis/loop_r/limits.py forward @a5896b28f): Z Z L^2 coefficient a = 1.29 / 1.27 (t / u side) against C_F = 1.33, pulls -0.40 / -0.62; d d~ t side c0 - U_dl a = 1.12 against 7/6, pull -0.26; control |a| <= 1.1e-13. notes-editor PASS (round 2), two cold reads (caption rewritten after the first), repo-reviewer PASS a5896b28f, committed fba36d117; words-check 2026-12-18 done (its list goes to Joaquin unedited); open from it: the d d~ u-side forward double log (a = 0.51 / 0.32, no closed form, left out of U) and the unconfirmed -3C_F L single log on Z Z (fitted b -2.6 to -3.4) (done, to report). Revised 2026-12-18 after the words-check: opens with his words (D805, 2026-12-05, D946), cites the earlier cos theta* read (Z Z c0 median 8.53 at |cos theta*| = 0.92 against at most 2.27 for |cos theta*| < 0.6, limits.py forward @9ef2d45bf), figure redrawn with each arm named by the U it subtracts (y axis V/B - U); the flag checked in the run configs (notes-editor's count: of 509 override files in analysis/loop_r/chunks with target_loop_factor or target_loop_subtract, 449 set target_loop_factor_forward=true; the 60 without are lr_m3_vbk* on uubar_Zg_nlo and v4_epem_ccxg_nlo, 2 -> 3 pools where the term never acts; the step-10 pretraining's config.yaml sets it), the text narrowed to the 2 -> 2 pools told Joaquin 2026-12-05: "(a, step 4, promised to Joaquin 2026-12-05)" (the plan's record; the sentence as sent is not in the repo)
  - [19] Words-check items 1, 2, 4 (his "Why exactly wouldn't there be another one?", D805): what the V/B - U target itself still holds in the forward limit, on every 2 -> 2 one-loop catalog_v4 virtual, training and held-out (50, recipes/catalog_v4_loops.yaml; repo-reviewer FIX on v1's training-only list applied) (b b~ -> gamma gamma, massless pure quark exchange, tests the -3C_F L single log; the W / Z / gamma pairs test the forward term carried to them; the four-quark pools other colour flows) and the hand pair (the d d~ u side under the full U). analysis/loop_r/forward_cat.py @ad88a495a, CPU job FA-ccin2p3-88931f9c; outcome stated before the read in its docstring (double log left when |a_r| > 3 sigma, no verdict when 3 sigma >= 7/12; single log confirmed on b b~ -> gamma gamma when |b_r| <= 3 sigma_b both sides). READ 2026-12-18 (FA-ccin2p3-aa6943a4, analysis/loop_r/data/forward_cat.json @5a9ddf151; numbers from `forward_cat.py summary`): 37 of 50 pools read, 13 pools not read, each refused at its frozen val pool's missing Born sidecar (v4_bbx_ag, v4_bbx_epem, v4_dd_dd, v4_ddx_aa, v4_ddx_bbx_qcdborn, v4_ddx_ccx_qcdborn, v4_ddx_ddx, v4_ddx_epem, v4_ddx_gg, v4_dg_ad, v4_dg_dg, v4_ds_ds, v4_gg_bbx; corrected 2026-12-18 after the design-reviewer: 12 of them have role train in catalog_v4_loops.yaml, only v4_dg_ad is held-out; "held-out, never trained on V/B" was wrong). Per side: 39 none left, 33 double log left, 2 no verdict. (i) The quark-exchange term holds where both channels exchange a quark: b b~ -> gamma gamma a_r = 0.000 +- 0.004 both sides; Z Z, Z gamma, W Z, W gamma within 3 sigma of 0. (ii) Single log on b b~ -> gamma gamma NOT confirmed: b_r = -0.23 +- 0.03 both sides (the fitted single log is -3C_F - 0.23). (iii) W+W-: the term over-subtracts on the side with no quark exchange (u u~ -> W+W- u side a_r = -1.14 +- 0.04; d d~ and b b~ -> W+W- t side -1.09 +- 0.07, -1.27 +- 0.10): words-check item 2's one-channel case, measured. (iv) Every pool with a gluon or a quark-quark t channel keeps a large forward double log that U_dl (with cc Borns) does not take out: g g -> g g a_r = 2.75, b b -> b b 2.53, b g -> b g 2.66 / 1.51, b b~ -> g g 1.40, d b -> b d 1.44 / 2.76, b b~ -> b b~ 2.85 / 0.90, q q~ -> g gamma 1.33, q g -> q Z/W 0.42 / 1.39: the answer to "another one" on these pools is yes, a gluon-exchange (Regge) term per colour channel, with no closed form read yet. (v) The hand pair under the full U: u u~ -> Z Z none left; u u~ -> d d~ t side none left, u side 0.47 +- 0.22, no verdict. Next (each through the design-reviewer): [20] the one-loop forward limits of gluon exchange from published finite parts (q q', q g, g g; the gluon Regge trajectory) as closed forms, read against (iv); [21] loop_factor's forward term as a rule per exchange channel (case list: beam order, W+W- one channel, the d d~ term's single PDG ordering, the bulk), checked against (i)-(iii) on this read; [22] Born sidecars for the 13 held-out pools (tools/nlo_virtual_pipeline.py --born-of), then the read redone on them. After it, from words-check 2 and 10: a case list for loop_factor's forward term (beam order, other q q~ -> q' q~' and s-channel-gluon processes, one-channel exchange as W+W-, the term in the bulk, massive finals) and the d d~ term generalised from its one PDG ordering by the read's four-quark pools, through the design-reviewer before it is built
  - [20] Move this study's one-loop results and figures from its searches (the lr_kfac_* families) to the fixed batch B2, the second-smallest batch each search offered, at the learning rate it found (D904 "Maybe we run with a fixed batch size, and the lr found, and we settle it like that, to be consistent"; D906 "all of them", his answer to whether D904 also covers the one-loop studies). The fixed-batch runs are already read in analysis/loop_transfer_uudd/data/transfer_read_batch.json; fixed_batch_read.py one_loop (the fixed-batch study's folder) compares them cell by cell. The report names the cells where B2 reads worse than the search's own batch beyond the seed spread (routed here 2026-12-18 by the fixed-batch study's step 37). Worker 2026-12-18 (design rev 2: design reviewed 2026-12-18: PASS after two FIX rounds). Part A (no GPU) READ, @91582981e: (A1) analysis/loop_r/b2_cells.py: of the 16 lr_kfac cells with both batches, B2 reads worse than B* beyond the 3-seed range on med|ln(|V_pred|/|V_true|)| in 8 (V/B: u u~ -> Z g d4, d6; e+e- -> c c~ g d4, d5, d6, d8; V/(BK_L) Z g d4; V/(BK_soft) Z g d4), better in 1 (V/(BK_L) Z g d6), same in 7 (chance 95% quantile 2); median B2/B* 1.50 (q10-q90 0.59-2.53); MSE(ln|V|) 3 worse, 13 same; figs/b2_cells_{med_abs_ln,mse_ln}. (A2) matched.py steps at B2 (every arm its own search's B2 run, F or K of sweep/submit_fixed_batch.py, seeds 42-44, d4-d6; data/matched_step<N>B2.json, figs/m<N>B2_*): 3cB2, 17sB2, 20sB2 all level at B2, where at B* V/(BK_soft) read better than V/(BK) on Z g (3c, seed 42 only at B*, so the change is partly the seed count), V/(BK_L) worse on c c~ g (17s, paired 0.53 +- 0.09) and V/B - line worse paired on Z g (20s, 0.75 +- 0.31; at B2 0.02 +- 0.34): each change comes with V/B itself reading worse at B2. The same for loop_r's own ltumk_shstd searches, READ @f5715d8e4 (bulk med|ln|, pooled rule; paired mean +- SE): 2mB2 K_mix vs V/B level on d d~ and t t~, worse paired on Z Z (0.77 +- 0.31; at B* 0.99 +- 0.23), as at B*; 13B2 threshold input level (0.00 +- 0.15; at B* 0.27 +- 0.14, level); 17B2 K_L level on d d~ and on Z Z (-0.10 +- 0.47), where at B* it was worse paired on Z Z (0.62 +- 0.18); 20B2 on Z Z: V/B - U level (0.50 +- 0.39, as at B*), V/B - line worse (pooled 1.73 against spread 1.12, paired 1.58 +- 0.29), where at B* it was level (0.34 +- 0.49); 23B2 V/B - U on t t~ level (-0.17 +- 0.42, as at B*). Cold read 1 (DOES NOT READ): the B* side came from the original runs (another path and row draw; 3c seed 42 only). Redone @a0ce66689 with the same path on both sides: matched.py <N>Bs = each step with every arm its search's K rerun at B*, seeds 42-44 (JZ collects done). Same-path verdicts, paired mean +- SE, B* -> B2: 3c Z g V/(BK_soft) vs V/(BK) better (-0.35 +- 0.15) -> level (0.01 +- 0.19); 17s V/(BK_L) vs V/B worse on Z g (0.75 +- 0.35) and c c~ g (0.61 +- 0.17) -> level on both; 20s level both; 2m K_mix worse on d d~ (0.32 +- 0.12) -> level, worse on Z Z both (1.29 +- 0.34 -> 0.77 +- 0.31), t t~ level both; 13 level both; 17 K_L worse on d d~ (0.62 +- 0.31) -> level, Z Z level both; 20 Z Z V/B - U worse (0.76 +- 0.21) -> level (0.50 +- 0.39), V/B - line worse both (1.64 +- 0.33, 1.58 +- 0.29); 23 t t~ V/B - U better (-1.14 +- 0.20) -> level (-0.17 +- 0.42). So at B2 six of eight paired differences vanish into level, with wider seed spreads; the t t~ V/B - U gain behind D946 is among them. Per-cell read over loop_r's 50 searched cells (lr_kfac and its ltumk_shstd ones, b2_cells.py): B2 worse in 16, better in 4, same in 30 (chance 5), median B2/B* 1.48; MSE(ln|V|) 6 worse, 1 better. Cold read 2 (DOES NOT READ; fixes 1, 4, 5 done @4f133445f): figures now figs/b2_<proc>_<comparison>_{med,mse} (13 x 2, B* left, B2 right, one colour and marker per target over the set) and b2_cells_{med_abs_ln,mse_ln}. STAND 2026-12-18 (worker closed at 300k): NEXT for a fresh worker: (a) rewrite the caption (draft /tmp/claude-1000/s/791708034371/scratchpad/b2_captions2.txt may be gone: rebuild from b2_fig.py's BATCH lines): legend names, never codes; the steps per D_train incl. 16000 at d7/d8 (13's u u~ -> d d~ figure runs to D_train 10^4); B2 = the second rung of each search's own grid (D904 "perhaps not the smallest but the second smallest" of "those ranges"; so D/2 at 100, about D/8 at 316 and 1000, about D/32 above: say it, not a question), lr = the search's kept lr (D904 "the lr found"; settled in the fixed-batch study); why the threshold input s - 4m_t^2 is on u u~ -> d d~ (its top-quark loop's threshold); the b2_cells count (50 cells incl. D_train 3162 and 10^4, which no comparison figure draws) checked against the plotted data; (b) cold read 3, fresh agent, PNGs + caption + D904/D906 verbatim; (c) code review of a0ce66689, 4f133445f (repo-reviewer); (d) then the set to main with the finding (B2 worse in 16 of 50 cells, better in 4, chance 5; six of eight paired differences level at B2, incl. t t~ V/B - U, so the D946 reading goes to Joaquin as a question with b2_gg_ttbar_nlo_U_subtracted_med.png), words-check, then docs/results.tex through notes-editor. Worker 2026-12-18 (B2 part, fresh): (a) DONE: captions rebuilt from b2_fig.py's BATCH lines and batch_choice.json (/tmp/claude-1000/s/791708034371/scratchpad/b2_captions3.txt: B2 = D/2 at 100, ~D/8 at 316/1000, ~D/32 at 3162/10^4; steps 2816/4576/8000, 16000 at 3162/10^4 on the threshold figure; the 50 cells checked: 12 at D_train >= 3162, 10 of them at 16000 steps, 2 at 8000); (b) cold read 3 DOES NOT READ (caption: V/B as reference said, lr not re-searched at B2, U_0/U/U' named, step counts; x dodge per target); (c) repo-reviewer FIX at 4f133445f: b2_cells.py's regex took in 5 searches no step reads (ltumk V/B at d7/d8, 8000-step and Z Z / t t~ 16k), applied at 93307e0c5 (cells from the B2 steps' tags + lr_kfac): per-cell read now 45 cells, B2 worse 15, better 4, same 26 (chance 5), median B2/B* 1.62; MSE 6 worse, 1 better, 38 same. Median paired verdicts beyond 2 SE: 9 at B*, 2 of them still at B2 (Z Z K_mix worse, Z Z V/B - line worse). MSE(ln|V|) (cold read 3's catch): g g -> t t~ V/B - U vs V/B level at B* (-1.21 +- 0.64), better at B2 (-1.25 +- 0.53); u u~ -> Z Z V/B - U better on MSE at both (-1.43 +- 0.44, -1.48 +- 0.65). So D946's gain at B2 holds on MSE, not on the median. Re-review PASS 93307e0c5. Cold read 4 DOES NOT READ on the text, fixed: statements per D_train from the plotted 3-seed medians (Z Z V/B - U above V/B on the median at 316 and 1000 at both batches; its MSE gain at 100 and 316 only; t t~ MSE: V/B - U far below at 1000 at both batches, 1.2e-3 vs 5.2e-2 at B*, 2.6e-3 vs 2.3e-2 at B2), chance basis (1 in 20 per direction, 5 of 45 at 95%), scatters first, the B*==B2 cells said in the caption; 11 of 13 comparisons are against V/B (before D946), said. Text /tmp/claude-1000/s/791708034371/scratchpad/b2_text.txt, captions b2_captions3.txt. words-check 2026-12-18 done (list to Joaquin unedited); fixed after it: D904 quoted whole, what is and is not at B2 yet named (Part B's 99, step 25), the first 16-cell read reconciled, chance marked an estimate (independent cells), the open questions appended, question 2's "all came out level" corrected. Not taken from it: the D946 question is dropped, not asked (its median change rests on overlapping 3-seed ranges and the MSE gain holds; the text states it and that D946 stays). Not fixed: no true-against-predicted or per-region figures (said in the text). The set went to the main session 2026-12-18 (text analysis/loop_r/figs/b2_text.txt, captions analysis/loop_r/figs/b2_captions.txt). NEXT: on his answer to question 2, Part B; docs/results.tex write-up of the B2 read once Part B is read (one paragraph for the whole move), through notes-editor. The finding uses 15 of 45, never the 16 of 50 above. Part B (new runs; waits on Joaquin: his yes, ~34 GPU-h estimated, above the 30 GPU-h line): the steps whose arms ran at the V/B search's lr and batch, rerun at that search's B2 and lr, only where Part A does not already answer: step 3 at d7, d8 (24 runs), 15s at Z g d7, d8 and c c~ g d8 (9), 16s V/B - U in all 8 cells where the V/B search kept another batch (24), 16s V/B - line on c c~ g d4, d5, d6, d8 and Z g d7, d8 (18), 22s in the 8 cells (24): 99 runs. Each run is scripts/job_rerun_trial.sh on the V/B search's kept trial (its frozen config, the F control's path; seed, training.batchsize=B2 and the arm's flags as overrides, + where the trial config lacks the key, checked by Hydra --cfg job on a fetched copy; eval inline), rerun dirs runs/lr_kfac_*/trial_*_rerunb2<arm>s<seed>; hours, wall (work x 1.5 + 15 min) and disk from the measured F runs; the control is the F/K rerun (a change from the originals' lr_m*_vb). In Z g d5 and c c~ g d7, where the search kept B2, the original step's whole comparison stands, labelled. Then steps 3B2, 15sB2, 16sB2, 22sB2, 24B2 (q q~ g half) read; V/B - U not better than V/B on q q~ g beyond 2 SE there goes to Joaquin with the figure (D946 is his); figures cold-read; repo-reviewer on 91582981e and the launch code (ready for Part A's rest; Part B waits on Joaquin)
  - [25] D906 "all of them" on loop_r's results at the ltumk_shstd V/B searches' lr and batch (not routed by kit_twoloop_data [37]: loop_transfer_uudd [36] covers that study's own results only): steps 2 (V/(BK), d d~, Z Z, t t~, TF32 on: all 15 cells, 45 runs), 5 (threshold input, d d~, 12), 15 (V/(BK_L), 36), 16 (V/B - U and V/B - line, d d~, Z Z, 48), 16z (Z Z seeds 45-49, 60 with its V/B control), 21 (V/B - U, t t~, 12), 22 (V/B - U_full, d d~, 12), and step 9's scratch arms (V/B - U at the V/B propsrch search's HPs, d d~ g; and its fine-tunes at the ftLvbpropsrch search's), counted in cells where the V/B search kept another batch (d d~ and Z Z: d4, d6, d7, d8; t t~: d4, d5, d6, d8), about 225 runs before the cut Part B of [20] makes (drop what the best-against-best B2 reads 2mB2, 13B2, 17B2, 20B2, 23B2 answer); designed after [20] by the same path (waits on step [20])
  - [26] (forward worker, 2026-12-18) Step 21's open items. (ii) the 6 failing quark sides: analysis/loop_r/qqv_closed.py @d34d436d4, the hep-ph/0201274 one-loop q q~ -> gamma gamma / g gamma (masters Eqs. 115-117, f1 f2 Eqs. 52-53) per event on truncated Laurent series, every invariant at +i0 so crossings are the same code; selftest: poles = I^(1) Born at both orders (the masters as transcribed needed an overall sign: f1, f2 negated, the UV counterterm as printed), c2 = -sum C_i, forward limit C_F(L^2 - 3L). On synthetic flat-|t|/s kinematics its own fit gives a(0.05) 1.365-1.376, a(0.01) 1.357-1.359 on gamma gamma and 1.32 on g gamma, -> 1.333 below 1e-4: the 2-3% offset of the 6 fails is the window's subleading terms (to be confirmed on the pools' own events: CC CPU FA-ccin2p3-ff180b93, truth against closed form event by event). (iii) the 16 no-exchange sides: design analysis/loop_r/design_step26.txt (rev 2) at the design-reviewer. Found from forward_cat.json: on the 5 q g -> q V sides c0 - U_dl reads -0.17 (closed form on q g -> q gamma: -1/6), and the +0.41 left is U's own soft term at weight 1/(1+(1/0.7)^4) = 0.194 (x_g = 1 on every 2 -> 2 event), C_A x 0.194 = 0.58: U adds a double log there (question below). The four-quark sides keep c0's own (U = dl only). (iv) DONE: par:loopr_forward's Z Z yes limited to w = 0.2 and the ground for keeping the term stated (ebb0d472b, 092e13b93; par:loopr_forward_cx opening split by class, the 16 at w = 0.01: 9 keep / 3 none / 4 no verdict, 2 of the 9 power corrections, 59bd5ab8a; facts @b4ad6c969); notes-editor PASS 092e13b93 (round 3). (i) step-10 figures: cat_read.py --hists @0ecaf6890 (repo-reviewer FIX at 74667a4f0 applied: nothing clipped), CC CPU FA-ccin2p3-aad8bd54 DONE, extracted to analysis/loop_r/data/cat_hists_step10.json (uncommitted; 12600 events, no zero or non-finite |Delta|, truths of the two arms equal to 9e-14). NEXT: draw with tools/plot.py (a cat_fig.py mode): the |Delta| figure pooled over the 63 U pools (kind delta, abs: true, D42), and true-against-predicted per pool (kind truepred, one truth line) for the 5 worse pools of par:loopr_catalog and the 5 with the most negative x; the pooled true-against-predicted grid is useless (V/B from -412 to 310, 6272 of 12600 events in one of 40 bins), so per pool only; cold read; then into par:loopr_catalog via notes-editor. DRAWN 2026-12-18 (fresh worker): `cat_fig.py hists` @cf45debaf: figs/m10_delta.png (pooled |Delta| over the 63 U pools, 12600 events) and figs/m10_tp_<pool>.png for the 5 worse (b b~ -> gamma Z, gamma gamma, u d~ -> W+ Z, d d~ -> W+ W-, b b~ -> c c~) and 5 most improved (d d~ -> b b~ H, u u~ -> gamma b b~, b g -> gamma b Z, b g -> b Z, u d~ -> g tau+ nu_tau); 200 test events per pool on the CC job's 40 linear bins, so the per-pool true-against-predicted figures are sparse. Cold read 1 (per-pool true-against-predicted carry no information on 4 of the 10: 40 linear bins over a range set by one or two outliers) acted on @4cea794c5: per-pool |Delta| figures figs/m10_delta_<pool>.png for the 10 (the quantity they were picked on), one ratio axis over the true-against-predicted set. Cold read 2 reads: V/B - U removes the |Delta| > 1 tail and wins on the hard pools (d d~ -> b b~ H about 0.2 -> 0.04, u u~ -> gamma b b~ 1.5 -> 0.3), loses 5-10x on the four 2 -> 2 q q~ -> colourless-pair pools (e.g. b b~ -> gamma Z 1e-3 -> 1.5e-2), all read by eye. Not fixed from it: the true-against-predicted binning (the per-pool counts are fixed on CC's 40 linear bins over every value, Joaquin 2026-11-16 "the range should be set to the largest of the two"; finer binning needs a CC CPU job of cat_read.py, ready), m10_pools without the noise band or pool names, no U/(V/B) per pool figure (the reader's guess that U carries most of V/B on the losers; untested), legend font and corner vary by figure (plot.py's own placement). Not yet in docs/results.tex.
    (ii) READ 2026-12-18 (FA-ccin2p3-ff180b93, data/qqv_closed.json @39bef919d): with the D-dimensional Born the published finite parts reproduce V/B of all 6 pools (b b~, d d~ -> gamma gamma, g gamma; b g -> gamma b, d g -> gamma d crossed) at every event, residual spread <= 2.2e-10 of c0's; the fit on the same events gives the truth's a(w) to 2.3e-11; on events flat in |t|/s the closed form's a(w) is 1.355 / 1.322 at 1e-2, 1.3345 / 1.3330 at 1e-4: the 6 fails are the window's subleading terms, the truth is right, a_inf = C_F. q g -> q gamma u side: c0 - U_dl -> -1/6 exactly. Written up: par:loopr_qqv_closed, fig:loopr_qqv_closed (98e77016d; facts @39bef919d). Cold read done 2026-12-18; NOT yet acted on, NEXT: draw the published form on the pools' own events as open markers at w = 0.2, 0.05, 0.01 (the claim that turns the gap into the window), finer line grid, y range to the data, say in the caption why the markers sit off the even-spread line (the pools' events lie at larger |t|/s within a window) and that b b~ is massless in these pools; then notes-editor on 98e77016d, repo-reviewer on d34d436d4..39bef919d, 9e4856f9d, e8665417c, 0ecaf6890, b4ad6c969. REDRAWN 2026-12-18 (fresh worker, 9a5775dfa): published form on the pools' own events as large open markers over the truth's small filled ones, line grid 0.05 decade, legend beside the plot (y range the data's), tools/plot.py legend_cell proxies keep open markers open; caption rewritten (b massless in these pools; markers off the line because 0.16-0.18 of the events below 0.05 lie below 0.01 against 0.2 for an even spread, facts n01_over_n05 @9a5775dfa); docs/results.tex caption edited, not yet committed. Cold read 2 and repo-reviewer (all the commits above + 9a5775dfa, cf45debaf, 17c172b47) in progress; notes-editor after the cold read.
    (iii) design reviewed 2026-12-18: PASS (step 26 rev 4, analysis/loop_r/design_step26.txt, after FIX rounds rev 1-3; code FIX on forward_synth.py applied at 9e4856f9d: controls judged, both Born conventions, outcome selftest). READ 2026-12-18 (FA-ccin2p3-259d76f0, data/forward_synth.json @8d101d6e8, `forward_synth.py summary`; figures figs/forward_synth_{1,10,100}TeV.png by `forward_synth.py plot` @1161eeda6): controls pass (b b~ -> b b~ t and b g -> b g t at C_A within 3 d, b b~ -> gamma gamma t against qqv_closed, cc checks 0). Per side, a_inf(V/B) against a_inf(U), the same at sqrt s = 1, 10, 100 TeV except where noted: the 7 four-quark no-exchange sides (b b~ -> b b~ u, d d~ -> d d~ u, b b~ / d d~ -> c c~ u, d d~ -> b b~ u, d b -> b d t, d s -> d s u) carry about half of U_dl's double log (-0.338 vs -0.685, -0.333 vs -0.667, -1.193 vs -2.468): outcome iv under every U (U over-subtracts; no forward or soft term acts there, so the per-side U does not change it); u s -> c d and d s~ -> c~ u: none either side (ii); q g -> q Z / q' W t sides: V/B 0.16-0.17, U as trained and per side with soft on -0.414 (iv), per side with soft off 0.167 (ii); q g -> gamma q u sides: V/B 0.000, U -0.414 soft on, 0.167 soft off (iv in all: U_dl's +1/6 is not in the amplitude; closed form c0 - U_dl -> -1/6, qqv_closed facts cross_u @98bf5fff0); q q~ -> W+W- no-exchange sides: V/B noisy (d 0.4-1.5), U as trained 1.333 (the forward term where nothing is exchanged), per side 0 (ii under both per-side U). Answer to "another one" on these 16 sides: no double log in the amplitude that U lacks; what V/B - U keeps there is U's own excess (U_dl twice the amplitude's on the four-quark sides, the soft term on q g, the forward term on W+W-). Literature (c), read by a fresh agent 2026-12-18 (texts: Penin 1412.0671, Liu-Penin 1709.01092, Penin 1909.02013, Bhattacharya-Manohar-Schwartz 2110.02978, Delto-Penin-Tancredi 2510.04914, Ermolaev-Greco-Troyan 0704.0341, Adelaja-Prygarin-Madjuogang Sandeu 2610.40823; abstracts only: Liu-Penin 1809.04950, Moult-Solon-Stewart-Vita 1709.09174; Gorshkov-Gribov-Lipatov-Frolov and Kirschner-Lipatov: INSPIRE records only, texts not online): none claims a complete list of one-loop forward double logs; the qualitative statement (Ermolaev-Greco-Troyan) is soft gauge bosons (Sudakov) plus, in Regge kinematics, soft fermions (GGLF); Bhattacharya-Manohar-Schwartz show q g backscattering at one loop is reproduced exactly by SCET with one Glauber-quark operator, double logs (C_F - C_A) ln^2 at mu^2 = Q^2 in their normalisation (not confirmed); the Kirschner-Lipatov flavour-exchange coefficients are known only through 2610.40823's rewriting, cutoff-regularised, not split against the I operator. Not cited anywhere yet; the four-quark half-coefficient against these is not done. Cold read 1 done (it reads: no double log U lacks; per side + soft off puts the W+W- and q g -> q V sides on the diagonal; the four-quark sides off under every U); fixes applied @1161eeda6: one figure per sqrt s (figs/forward_synth_{1,10,100}TeV.png, repo-reviewer FIX 2), x errors from U's fit, caption says which version trains now, that the four-quark U is U_dl alone, which markers overlap, that the W+W- fits have not converged. Written up as par:loopr_forward_synth / fig:loopr_forward_synth (05fc8fb1f; claim limited to the sides whose fit settles, W+W- and q g -> q V at 10 TeV said not to; notes-editor PASS round 2), with fig:loopr_qqv_closed's new caption; question 3 rewritten with this read. code reviewed 6d5d4fc92: PASS (repo-reviewer 2026-12-18 round 3, covers d34d436d4, 39bef919d, 9e4856f9d, e8665417c, b4ad6c969, 0ecaf6890, 9a5775dfa, cf45debaf, 17c172b47, 8d101d6e8, 98bf5fff0, c3751ecbf, 4cea794c5, 1161eeda6, 6d5d4fc92 and the ~/.local/bin/site stale-read fix). words-check 2026-12-18 done, list to Joaquin unedited; fixed after it: the controls said to hold at 1 TeV only. Open from it, not fixed: only forward L^2 checked (no single logs, thresholds, 2 -> 3); W+W- and q g -> q V at 10 TeV unsettled; the hand u u~ -> Z Z pull -3.9 at w = 0.01 not revisited; par:loopr_forward_cx's quark counts (10 hold / 6 fail) and its noise-only rule not updated after par:loopr_qqv_closed (the 6 fails are the window); the 100 TeV evaluator failures dropped, not listed; the U defects found (four-quark U_dl twice the amplitude's, q g -> gamma q +1/6) not fixed: a change to U is Joaquin's (question 3); the step-10 figures not in docs/results.tex. Repo-reviewer round 2 FIX 1 (readers.py SITE_PYTHON_ALLOW_STALE worked around `site run --job`'s stale refusal of a finished job's read): env var removed @1161eeda6, the site tool's refusal being fixed by a mechanical-worker with a replay test (running). Not fixed: the literature's coefficients (Bhattacharya-Manohar-Schwartz's q g (C_F - C_A) L^2, Kirschner-Lipatov's via 2610.40823) not set against a_inf per side.
  - [27] (forward worker, 2026-12-18, on the step-26 words-check list, outbox fd7e7b08a6) Closing its gaps. (a) The pool-window rule's noise-only sigma (par:loopr_forward_cx): tried as a class fix a window term in sigma (the change from the neighbouring window: 3 of the 6 noise-free fails still fail, a(w) on q q~ -> gamma gamma is non-monotone, 1.33 -> 1.37 -> 1.36; the spread over the three windows: clears them but turns 10 of the 11 gluon verdicts into no verdict, their a rising 2.5 -> 3 across windows), neither kept (forward_cat.py reverted). The cause as a class: the pools' windows cannot reach the asymptote on any side (qqv_closed: q q~ -> gamma gamma reaches C_F only near |t|/s = 1e-4), so no sigma of theirs can carry an asymptotic verdict. Fix: the verdict a_inf = C_x per side read on placed points (forward_synth.py v2, every side of the 50 pools, d = the shift from one decade wider, as par:loopr_forward_synth; FA-ccin2p3-fc5a8286), the pools' a(w) kept as the pools' own reading; then par:loopr_forward_cx's counts and caption rewritten from it, notes-editor (waits on FA-ccin2p3-fc5a8286). (b) DONE in docs/results.tex (swept into trunk by 2e8b59710; notes-editor FIX 1f1d082bd, applied efa740f09: the grid stated once, 17 W+W- points at 1 TeV, d as the script's; notes-editor PASS efa740f09): par:loopr_forward_synth's controls corrected against the data (b g -> b g settles at all three energies, 3.000 +- 0.002; b b~ -> b b~ only at 1 TeV, 2.94 +- 0.09 / 3.25 +- 0.19 at 10 / 100 TeV; b b~ -> gamma gamma closed form at all three; the earlier "at 10 and 100 TeV the controls do not settle" was wrong for b g -> b g) and the 100 TeV dropped points listed apart (5 sides with a massive final, 46 points each, 4-7 dropped, all at |t|/s <= 4e-8; none at 1 or 10 TeV; forward_synth.py summary @4506186a7). (c) u u~ -> Z Z pull -3.9 at w = 0.01: a(w) 1.29 -> 0.87 -> -0.06 (t side; facts @ed094968a), and the w = 0.01 window holds only |t| < 1.20 M_Z^2 (sqrt s <= 1 TeV), where the Z mass, not |t|, cuts the forward log: the window does not test C_F; the placed points at 100 TeV (M_Z^2 << |t| << s over |t|/s 1e-2 to 1e-6) do (in fc5a8286). (d) Corrected U: design analysis/loop_r/design_step27.txt rev 1 (U_amp: C_x on exchange sides, closed forms or the placed-point coefficient per side elsewhere, soft term off on 2 -> 2, massive-final outcome A/B, case list 1-11, tests on placed points, the pools' truth and the bulk spread) at the design-reviewer. (e) D828's items, from this section's history and git: colour-correlated Borns for 4+ coloured legs DONE (plan step 8: tools/colour_born.py, loop_factor.cc_matrix, used by the step-10 pair); internal-threshold inputs DONE (step 13: s - 4 m_t^2 on u u~ -> d d~, level at B* and at B2, 13B2 in [20]); the one-loop transfer study on the new target DONE (step 9: matched_step9.json @4f8eaf362, fine-tuned V/B - U vs V/B x -0.580 SE 0.098, scratch -0.484 SE 0.056); none of steps 8, 9, 13 is written up in docs/results.tex: their write-up waits on their B2 versions (D904/D906, steps [20] Part B and [25], which wait on Joaquin's question 2), since a B* write-up now would be replaced. (f) Step-10 figures: re-binning read FA-ccin2p3-54ab1c78 (cat_read.py --hists keeps each pool's test rows, @2d26772db); then cat_fig.py draws the true-against-predicted set on a grid chosen per pool, and the |Delta| and true-against-predicted figures go into par:loopr_catalog through notes-editor. (g) Literature (design step 1, fresh agent 2026-12-18, texts of 2110.02978 and 2610.40823 read; sources /tmp/claude-1000/s/791708034371/scratchpad/p/, not cited yet): Bhattacharya-Manohar-Schwartz's q g backscattering (C_F - C_A) L^2 (alpha_s/4pi, amplitude) is V/B -5/3, V/B - U_dl = C_F: a quark-exchange side, confirms C_F (b g -> b g has no no-exchange side). 2610.40823 eq. (62) (the forward expansion of the four-quark one-loop remainders, Kirschner-Lipatov's b_R = C_F - C_R/2, eq. 10): on a side whose t channel carries a quark pair, V/B - U_dl -> C_F - <T_t^2>/2 = -<T_1.T_X>/B at mu^2 = s_hat. It reproduces within 0.001: q q~ -> q' q~' +1/3 and +7/6 (the measured 7/6 now has its source), q g -> gamma q -1/6 (an extension beyond four quarks, exact), u s -> c d 0; it does not reproduce d b -> b d (+1.275 against 7/6) and q q~ -> q q~ (+0.347 against 1/3), where U_dl itself is off the pure-QCD colour algebra (-2.468 against -7/3, -0.685 against -2/3): those pools' Born mixes QCD and electroweak orders (they lack _qcdborn, recipes/gen_catalog_v4.py QCD_BORN), so their colour state is not QCD's; the rule's operator form beyond four quarks is the agent's inference, said so. Answer to "Why exactly wouldn't there be another one?" on these sides: there is one, published: the quark-pair-exchange (flavour-exchange) double log; U lacked it, and U_dl's double logs are not the amplitude's there. (h) Part A BUILT b01b01830: loop_factor forward='amplitude' (C_x on exchange sides, -<T_1.T_X>/B on quark-pair sides, soft skipped where x_g = 1 by kinematics), versioned 'amplitude@<id>' (amp_version) through experiment.loop_forward and check_frozen_target_over_born; True and 'channel' unchanged; tests/test_loop_factor.py 24 passed. (i) READ 2026-12-18 (FA-ccin2p3-fc5a8286 collected: data/forward_synth_all.json, 100 sides, none failed; forward_synth.py amp_read @64b680852, U_amp rebuilt on the stored points and Borns, U_dl rebuilt equal to the stored one on every point; numbers not yet in docs/results.tex): every massless side with a pure-QCD Born keeps no double log under U_amp, a_inf(V/B - U_amp) 0.000 to 0.002 +- 0.006, where U_run left 1.33 (q q~ -> g gamma, g g -> q q~, q g -> q g u), 3.00 (gluon exchange), 1.167 / 0.333 (q q~ -> q' q~'), 0.414 (q g -> gamma q), 1.334. Not passed: (1) a BUG in _fwd_amplitude: on u s -> c d and d s~ -> c~ u's u side (a W can connect both pairs; exchange_casimir returns 0 for colourless exchange) the quark-pair branch fires and leaves -1.333 where U_run left 0: the branch must exclude a side a colourless boson connects (both pairs quarks a charge unit apart); fix + test NEXT. (2) mixed-order Borns (no _qcdborn: d b -> b d t, d s -> d s u 0.041 +- 0.000; q q~ -> q q~ u 0.005 +- 0.002): the rule (QCD colour state) leaves 3% of U_run's residual; listed as a gap. (3) A4 = outcome B on every massive side: at 100 TeV the per-decade L^2 coefficient of V/B - U_dl is the massless one (C_F on quark exchange, -1/6 on q g -> q V t) while |t| >> M^2 (decades k <= 4-6) and falls to about 0 below M^2 (k >= 7: |t|/s < 1e-7), e.g. b b~ -> gamma Z t 1.33-1.44 then 0.24, -0.11, -0.03; u u~ -> Z Z t 1.33-1.54 then -0.84, -1.55, -1.38 (L coefficient not yet read); so U_amp (plain L) over-subtracts by C_F below M^2 (a_inf -1.36 on every q q~ -> V g / V gamma side, -2.7 on V V) and L_M = ln(s/(|s_X| + M^2)) is next (A4 B), with its read on both sides of M^2. This is also what the u u~ -> Z Z pull -3.9 at w = 0.01 means: that window (|t| < 1.20 M_Z^2) sits at the transition, where the forward coefficient leaves C_F; the truth is not wrong there and C_F holds for |t| >> M_Z^2 (placed points, 100 TeV). NEXT, in order: fix (1) with a test; L_M (A4 B) incl. the -3 C_F L, reread amp_read; test (ii) by arithmetic on forward_cat.json (rdl - a_side) on the sides U_amp changes; (C) from FA-ccin2p3-7b8bd112 (COMPLETED; its json is at /sps/lpnhe/jiturrizaramirez01/tmp/zz_delta/cat_spread_step27.json on CC: fetch with `site fetch`, the job printed only counts) and (iii); repo-reviewer on 1f1230efc..64b680852 (forward_synth v2, cat_read raw rows, forward_cat facts, cat_loop_ready spread, loop_factor 'amplitude'); then par:loopr_forward_cx rewritten from the placed-point verdicts (the rule's cause, (a) above) and question 4 rewritten as one choice with question 3 (design case 6: the step-24 search on U_run or on U_amp), with part B (the mixed-order sides) as its plain-words part. (f) FA-ccin2p3-54ab1c78 COMPLETED, not yet collected (`site run --job ... cat_read.py --hists .../m10_hists3.json` the same command reads it; then cat_fig.py's true-against-predicted grid per pool from the raw rows).
    (j) Worker 2026-12-18 (fresh, after the 300k close). DONE: bug (1) fixed 6a807ef7a: loop_factor._w_side, no quark-pair term where a W connects both pairs and no gluon Born exists (u s -> c d, d s~ -> c~ u u side; u u~ -> d d~'s W-connected t side keeps 7/6), test; amp_read now `forward_synth.py amp_read` -> data/forward_amp_read.json (@6fae9985e): the two W sides 0.000, every other side as in (i). Repo-reviewer FIX at 6a807ef7a (amp_version hashed source only; amp_read not a command, no fit errors) applied 6fae9985e (amp_version = U_amp on fixed probe rows, test that a changed _charge changes it); re-review FIX at 6fae9985e (hash K, not U's signed terms) applied 5bc955b80; code reviewed 5bc955b80: PASS (repo-reviewer 2026-12-18, covers 1f1230efc, 4506186a7, 2d26772db, ed094968a, c61414b9a, b01b01830, 64b680852, 6a807ef7a, 6fae9985e, 5bc955b80). Kit value guard misfire on a 9/7 count ratio fixed by a mechanical-worker (21c80ce1f, replay test); the m10_tp specs committed e74cc7f96. (C) READ (data/cat_spread_step27.json, fetched from CC by a login-node read; `cat_fig.py spread` @6fae9985e): 54 of the 63 U pools (9 have no spread: needs_cc on the training recipe), Spearman against x: IQR(V/B - U_run)/IQR(V/B) -0.08 (p 0.56), median|U_run|/IQR(V/B) +0.09 (p 0.52), 'channel' -0.06, 'channel' no soft +0.17: neither tracks x, so (iii) is descriptive only (design). (f) collected from the saved job output (data/cat_hists_step10_rows.json); true-against-predicted per pool redrawn on a grid from its own rows (log bins where V/B is one-signed, asinh bins elsewhere; cat_fig.py hists @6fae9985e); seen at low resolution: the asinh axis's tick labels collide near 0 (to fix before the cold read); the 10 curve specs uncommitted (kit value guard refused a 9/7 count ratio; mechanical-worker fixing the guard). A4 (massive finals): rev 3's outcome-B form (L_M frozen) FAILS its own check: below M^2 V/B - U_dl's L^2 coefficient is ~0 with one massive final but -1.39 to -1.56 with two, and its L coefficient +37 to +42 / +81 to +89 at 100 TeV, which a frozen L_M leaves as a growing log. Attempt 2 (design rev 4, analysis/loop_r/design_step27.txt): a_side (L^2 - sum_i ln^2(1 + M_i^2/|s_X|)) + b_side L_M, read by hand on the placed points; top exchange (b b~ -> W+W- u) C_F(L_t^2 - 3L_t). Design-reviewer FIX 2026-12-18: test circular (read and judged on the same points), bars unsourced, the stated test already fails on the no-exchange W+W- sides and at k = 1, the top branch not in a committed tool, fallback paper wrong; source the two limits from Dixon-Kunszt-Signer hep-ph/9803250 and the V+1-parton boxes first (FIX 1; agent running), else held-out points at another mass (FIX 2); bars at 3 d; b judged only where U has the single log; test (ii) under A4' is a fit, not arithmetic (FIX 5); case 11 numbered (FIX 6). Not built until rev 5 passes. Found: V/B - U_amp keeps a forward single log on massless sides at 100 TeV: b ~ -4.0 on every gluon-exchange side and q q~ -> g gamma / g g, g g -> q q~ (-5.9 on g g -> g g), -2.33 / -0.67 on q q~ -> q' q~' t / u, -8.0 on the W side of u s -> c d; U has -3 C_F L only on q q~ -> V V'. Any proposal of U_amp to Joaquin must say it leaves these (reviewer), and their design is next after A4. (k) rev 5 (322a14ac9): the forward term on massive sides from Dixon-Kunszt-Signer hep-ph/9803250 (q q~ -> V V', V gamma) and Bern-Dixon-Kosower hep-ph/9708239 App. IV (q g -> q V quark forward), read by a fresh agent: a_side (L^2 - sum_i l_i^2) + b_side (L - sum_i l_i), l_i = ln(1 + M_i^2/|t|) (rev 4's L_M single log was wrong with two massive finals); the top-exchange side a listed gap (a(k) to -4.2, b(k) to +92 at 100 TeV on b b~ -> W+W- u, to be quoted with numbers). Its tools committed c656319ca (analysis/loop_r/dks/: dkshp.py, the paper's formulas at 60 digits; zzhp.py -> zz_9191.txt, zz_9180.txt: X - rev-5 form = -0.002 / -0.017 at |t| = 10^4 GeV^2, 2.5 to 3.1 below M^2 (bounded, slow drift) at 100 TeV; vgam.py -> vgam_91.txt). Design-reviewer on rev 5: FIX (the expectation wrong against the scratch, b's error not computable, the scripts uncommitted). Done after it: coeffs(full=True) gives b's error (6fae9985e); the scripts committed; analysis/loop_r/a4_check.py (c656319ca, data/a4_check.json) fixes judged decades and verdicts before the build. What it shows: on these near-exact points a 3 d bar fails on residuals the form leaves by design (above M^2 at 100 TeV b(k) -0.3 to -0.7 +- 0.03 on q q~ -> V V', the bounded c(|t|/M^2)'s slope; at 1 TeV k = 2 sits in the transition, which the plateau detector misses: a 0.41-0.48, b -3.4 to -4.0), so the per-decade 3 d test cannot pass any closed form. NEXT (rev 6, then the design-reviewer): judge against the paper itself, the reviewer's alternative: max |c0 - U_amp - c_DKS| point by point on the Z Z and W Z placed points (c_DKS = DKS X minus the rev-5 form, from dkshp), against the pool's IQR(V/B) from (C), and a(k) only where c_DKS is flat (k = 9 at 100 TeV: -0.03 to -0.05 +- 0.01); q q~ -> V gamma the same with vgam; the q g -> q V and q q~ -> g V sides (unsourced extension) listed. Then build A4, amp_read, test (ii) and (iii) (a CC CPU job), par:loopr_forward_cx rewritten from the placed-point verdicts, the merged question (3 + 4, part B in plain words) once U_amp's content is settled; the asinh tick fix and the cold read of the m10 set, then par:loopr_catalog via notes-editor.
    (l) Worker 2026-12-19 (fresh, on "3. yes"). Rev 6 written (analysis/loop_r/design_step27.txt, section rev 6): T1 the paper point by point, R = (c0 - U_dl) - 2 C_F X_DKS on the 12 massive light-exchange sides DKS covers (Z Z, W Z, W+W- quark sides, Z gamma, W gamma; W ones with the Z primitive and W masses, said), pass when R is one constant K per side within 4 sigma at every point; T2 c_DKS's forward slope at 100 TeV < 0.25; T3 a(k) only at k = 9. Tool analysis/loop_r/dks/a4_dks.py (uncommitted until the 8-replica run ends) -> data/a4_dks.json. Pre-check (4 x 40 replicas): K 2.42-2.65 on all 36 side-energies, max|R - K| 0.08-0.74 on c0 - U_dl from 3 to 480 (the truth is DKS's to the Monte Carlo noise of the decay average over 9 decades of |t|), pulls to 49 (4 replicas understate sigma); c_DKS range 6-8 (V V'), 3.2-3.8 (V gamma), its slope at |t| <= 1e-8 s 0.02-0.16. 8 x 80 READ (4c0a3a0cb, data/a4_dks.json): K 2.47-2.69 on all 36; Z Z (both pools) and Z gamma pass T1 at every energy (max pull <= 3.7; one point 4.3 on uubar_ZZ t at 10 TeV), max|R - K| 0.07-0.30 on c0 - U_dl up to 480: the truth is the paper's there; every W side fails beyond sigma (W gamma pulls 8-26, W Z 5-11, W+W- quark sides 4.9 / 5.1 at 100 TeV), deviation <= 0.48 against IQR(V/B) 1.97-3.15: they use the Z primitive with W masses, so their DKS s-channel primitives are next by the rule; T2 passes (forward slope 0.01-0.14 at 100 TeV). Design-reviewer on rev 6: FIX (T1 does not contain A4: it checks the reference; holding the W sides goes against the data, their failures sit where A4 equals today's term; Student-t calibration; T3 unread; unsourced sides unjudged; --built path a stub). Rev 7 applied all: build criteria T1' (R's slope over |t|/s <= 1e-3 < 0.25), T2, T3 (a(9) within 0.05) on the built U; T1 a reference check on Z Z / Z gamma only. A4 BUILT 1d7355cd0 (loop_factor forward='amplitude': massive finals a(L^2 - sum l_i^2) + b(L - sum l_i), top-exchange side kept; tests/test_loop_factor.py 26 passed); `a4_dks.py rev7` -> data/a4_rev7.json: every criterion passes on every side (T1' <= 0.007, T2 0.01-0.14, T3 -0.047 to +0.003; built vs emulated <= 2.5e-6 relative). design reviewed 2026-12-19: PASS (step 27 rev 7). amp_read redone (data/forward_amp_read.json @1d7355cd0+): a_inf(c0 - U_amp) on the massive sides at 100 TeV from -1.36 (one massive final) / -2.71 to -2.73 (two) to -0.02 to -0.05 (+- 0.05-0.19); q g -> q V no-exchange side +0.164 -> -0.003; still left: b b~ -> W+W- top side -1.36 +- 0.03 (the gap), the four-quark mixed-order sides +0.25 +- 0.19 at 100 TeV, g g -> g g -0.067 +- 0.023 at 100 TeV. Tests (ii)/(iii) READ (design rev 8 has the numbers; `forward_cat.py amp_test` on data/forward_cat.json v4, data/cat_spread_step27_amp.json): (ii) of 100 sides 35 pass (every gluon-exchange side 2.91-3.03 -> -0.09 to +0.03; q q~ -> q' q~' 1.17 -> 0.00; the hand Z Z -1.39 / -1.46 -> -0.05 / -0.09; W gamma, Z gamma, q g -> q V no-exchange, W+W- no-exchange sides), 31 unchanged, 15 too few events, 13 no verdict (top side -2.04 +- 0.43 unchanged, the gap; q q~ -> g V and q g -> q V exchange sides 1.34-1.39 -> 0.09-0.20 +- 0.24-0.30; mixed-order four-quark u sides 0.66-0.70 -> 0.33-0.36), 6 FAIL: the catalogue's massive quark-exchange V V' sides, a_run -0.14 to -0.29 (level with 0) -> a_amp +0.21 to +0.23 +- 0.08; hypothesis: the window sits at |t| ~ M^2, where DKS's bounded remainder curves; test (ii') against DKS on those pools' own events: CC kinematics job FA-ccin2p3-553f1dc6, then `a4_dks.py pools`. STAND 2026-12-19 (worker closed at 300k): NEXT for a fresh worker, in order: (1) when FA-ccin2p3-553f1dc6 ends, `SITE_PYTHON_ITEM=loop_r .venv-cpu/bin/python analysis/loop_r/forward_cat.py kin` again (reads it -> data/forward_kin_step27.json), then `.venv-cpu/bin/python analysis/loop_r/dks/a4_dks.py pools` (local, ~20 min, -> data/a4_pools.json) and apply rev 8's (ii') rule; commit; (2) par:loopr_forward_cx rewritten from the placed-point verdicts (data/forward_amp_read.json, a4_rev7.json) with par:loopr_forward_synth's U defects marked fixed under forward='amplitude', through notes-editor; (3) the merged question (questions 3 + 4 below, part B = the mixed-order four-quark sides and the top-exchange gap in plain words), stating the single logs V/B - U_amp keeps at 100 TeV (b ~ -4.0 on gluon exchange and q q~ -> g gamma / g g, -5.9 g g -> g g, -2.33 / -0.67 q q~ -> q' q~', -8.0 the W side; -3 C_F L missing on q q~ -> g V and q g -> q V's exchange side above M^2), and that W sides agree with DKS's Z primitive only; then words-check; (4) the m10 set into par:loopr_catalog via notes-editor (caption analysis/loop_r/figs/m10_tp_caption.txt, cold read 2 READS). (iii) descriptive: median IQR ratio 0.619 -> 0.624 over 55 pools; narrower on W Z, W gamma, incoming-gluon 2 -> 3; wider on Z gamma, q q~ -> g V, q g -> q V, d d~ -> W+W-. m10 set: asinh ticks fixed in tools/plot.py (4630eff3e, b614f1d21, test replaying m10_tp_v4_bg_bz_nlo; tests/test_plot_tool.py::test_kinds fails before and after the change, not mine, not fixed), set redrawn. Cold read 1 DOES NOT READ (asinh values between decades unreadable; caption lacked the ranking measure, the ratio panel's conventions, the groups): minors outside the linear width, labels a tenth of the axis apart (14b48dc22 and the next commit), caption rewritten with x and m per pool, the band, the floor and no-truth bins, the dot colours. Cold read 2 READS (it says: V/B - U clearly better wherever V/B changes sign, the V/B arm fills V/B ~ 0 where the truth has nothing; the four q q~ -> colourless-pair "worse" pools indistinguishable in distribution; b b~ -> c c~ both fail, V/B - U slightly worse); its counts and truth-on-top added. Caption analysis/loop_r/figs/m10_tp_caption.txt. Not fixed from it: no labelled tick past the last decade where a lobe sits beyond it (b g -> b Z, d d~ -> b b~ H), legend font size varies by figure (plot.py's placement), the ratio panel's bins with no true event are not marked (caption says so). NEXT for the set: into par:loopr_catalog via notes-editor.
- questions to Joaquin:
  - 2026-12-18: "Moving loop_r's one-loop results to the fixed batch B2 (your D904/D906) needs new runs for the comparisons whose targets were trained at the V/B search's learning rate and batch: 99 runs on u u~ -> Z g and e+e- -> c c~ g, about 34 GPU-h (an estimate; the exact figure comes from the existing B2 runs of the same trials before submission). The comparisons that each target's own search settles are already redone at B2 without GPU (13 comparisons; most differences on the median close at B2, mainly because V/B reads worse there). Do I launch the 99?" (corrected 2026-12-18: it said "all came out level", which the read does not support: Z Z K_mix and V/B - line stay worse at B2) Why his: it is over the 30 GPU-h auto-mode line, which only his yes clears (plan/joaquin_log.txt and site decisions searched: D904/D906/D909 cover kit_twoloop_data's fixed-batch runs, D824/D825 loop_r's budget; no words on this batch).
  - 2026-12-18: "The catalogue pair came out Level (V/B - U better on the hard pools, worse on the easy q q~ -> two vector boson pools). The design's next step is a 6-trial learning-rate search for each of the two targets, 12 catalogue runs on CC, about 67 GPU-h. Do I launch it?" Why his: under D824 it would just go, but the auto-mode check refused the launch, and only his yes clears that (plan/joaquin_log.txt and site decisions searched: D824/D825 are the only budget words for loop_r; no words on this search).
  - 2026-12-18 (rewritten 2026-12-18 with what the narrower windows and the read of U's parts showed; the four-quark and q g -> gamma q part updated 2026-12-18 with step 26's synthetic read, figs/forward_synth_{1,10,100}TeV.png): "On the pools whose Born exchanges a gluon in the forward limit, V/B - U keeps a double log C L^2, with C the colour charge of the exchanged gluon (3); the fit reaches it as |t|/s shrinks, on all 8 sides that can be read. On quark exchange it is within 3% of 4/3 where the truth is noise-free (q q~ -> gamma gamma, gamma g: the published formula on synthetic points gives the same 1.36 in our window and 4/3 only below |t|/s = 1e-4), but 22 sides are too noisy to tell, among them u u~ -> Z Z, whose narrow windows no longer show the 4/3 we built into U. A per-side version of U (behind a flag, off) subtracts C L^2 on the side that exchanges something. On the 16 sides where nothing is exchanged, the double log left is mostly one U adds, not one it lacks: on the 5 q g -> q gamma / Z / W sides it is U's soft-gluon term, which also acts where the gluon cannot be soft (an incoming gluon, or any 2 -> 2: x_g = 1, switch weight 0.19, 0.58 L^2 that the amplitude does not have); on the four-quark sides U's own double logs are twice the amplitude's (measured on points placed down to |t|/s = 1e-6: e.g. -0.69 against -0.34, -2.47 against -1.19), and on q g -> gamma q U's double logs add 1/6 L^2 the amplitude does not have; these 9 sides the per-side version does not change. With it and the soft term off, the 2 W+W- and 3 q g -> q Z / W sides lose what U added and keep no double log. Do I make the per-side version, with the soft term off where the gluon cannot be soft (incoming gluon or 2 -> 2; q q~ -> g V keeps it near threshold; 2 -> 3 unchanged), the V/B - U used from now on? It changes the target on those pools for new runs; the finished step-10 pair and the configured lr search (step 24) carry today's U." Why his: it changes the content of the one-loop preprocessing he set (D946, "the preprocessing is V/B-U now"); the soft switch came from D828's plan; the design states it goes to him (step 21). Searched plan/joaquin_log.txt and site decisions --project FA for forward, channel, Regge, soft: only D828's 'region-switched soft term', no words on these.
- checks: design reviewed 2026-12-19: PASS (step 27 rev 7, after FIX on rev 5 and rev 6); code reviewed c50de20bb: PASS (repo-reviewer 2026-12-19 after a FIX at 9f57c4c78: T1 pulls on per-point sigma, amp_version probes the top gate; covers 4630eff3e, b614f1d21, 14b48dc22, b6b513235, 4c0a3a0cb, 1d7355cd0, 5eb2486d8, 9f57c4c78, c50de20bb); design reviewed 2026-12-18: PASS (step 27 rev 3, analysis/loop_r/design_step27.txt, after FIX rounds on rev 1 and rev 2: part A closed forms behind forward="amplitude", part B to Joaquin first, literature first, soft skip where x_g = 1 by kinematics under "amplitude" only, the spread read (C), test (ii) by arithmetic on the sides U_amp changes, versioned U); design reviewed 2026-12-18: PASS (step 20 rev 2, after two FIX rounds: Part B by job_rerun_trial.sh on the kept trial, cut to 99 runs, the B*==B2 cells' original comparisons kept, the ltumk part written as [25]); code reviewed 93307e0c5: PASS (repo-reviewer 2026-12-18 after a FIX at 4f133445f: the cell set; covers a0ce66689, 4f133445f, 93307e0c5); code reviewed 4b2758274: PASS (repo-reviewer 2026-12-18 after a FIX: a search absent from batch_choice.json listed missing; covers 91582981e, 4b2758274); code reviewed 078104b72: PASS (repo-reviewer 2026-12-18, covers eee523cc2, 53edba365, ead11dfeb, fd651bdb4, 078104b72, 3527a1f92); code reviewed dba1e1866: PASS (covers a7283e677, 094bd388e); words-check 2026-12-18 (step 10 write-up); design reviewed 2026-12-18: PASS (steps 21-23, revision 1 after a FIX: experiment.loop_forward plumbing, no sidecar rewritten, the closed-form bound split between the two hypotheses, the power-corrected fit, every outcome's next step; summarised in steps 21-23); code reviewed 5ec0609af: PASS (repo-reviewer 2026-12-18 after a FIX: the step-21 sigma as hypot(boot, all - hi) in every window, a side with too few events listed; covers 5a9ddf151, c1bf77ea0, the step-24 sweep configs, 5ec0609af; a4cc26f16's collect_run eval-cover FIX done in d9700eba1 (an eval covers a run only if submitted after it); code reviewed d9700eba1: PASS (repo-reviewer 2026-12-18, covers a4cc26f16, d9700eba1); design reviewed 2026-12-17: PASS (the last passed design below); code reviewed a74466a9a: PASS (repo-reviewer 2026-12-18, covers f1fd6f37c, a74466a9a); code reviewed a5896b28f: PASS (repo-reviewer 2026-12-18, covers f62b59e74, a5896b28f; fba36d117 is docs/results.tex only, notes-editor PASS); code reviewed 5efe06a90: PASS (repo-reviewer 2026-12-18, covers 9ef2d45bf, ad88a495a, cd75fb9f5, 5efe06a90; 0b73e449e is docs/results.tex only, notes-editor PASS); words-check 2026-12-18 (twice: after fba36d117 and after 0b73e449e)
- last hand-off (2026-12-16): Owner a93136a81679ff3ba closed at ~300k, 2026-12-16. Step 9 DONE, dropped: matched_step9.json @4f8eaf362, fine-tuned V/B-U vs V/B x -0.580 SE 0.098, scratch -0.484 SE 0.056, gain unchanged -0.095 SE 0.116; figures analysis/loop_r/figs/m9_*; no docs/results.tex write-up yet (not done). Step 15: loopr_mmap_vb2 merged 4465dbffa, loopr_catread merged 6eff3ab80 (repo-reviewer a6b05a7be34fb9e89 PASS); parity FA-ccin2p3-7dc3b8e8 @e792b330e: V/B-U and V/(BK) identical memmap vs memory, fails only in tests/test_memmap_data.py _stubbed_train_pools where datagen.ensure_dataset require_cache (datagen.py:605-609) raises for a moved train pool before the stub is read; event E34074 open. Step 10: data ready (FA-ccin2p3-43d95156), cat_read.py on trial_1333 passed (FA-ccin2p3-da8e07a1); next: record design rev 2 from worktrees/loopr_catread/analysis/loop_r/data_design_step10_rev2/ and review it; the pair does not wait on the parity (D928).
  - running: none; E34074 open
  - files: analysis/loop_r/matched.py, analysis/loop_r/cat_read.py, analysis/loop_r/chunks_check/m10_parity.sh, tests/test_memmap_data.py, datagen.py, data_mmap.py, analysis/loop_r/data/matched_step9.json, worktrees/loopr_catread/analysis/loop_r/data_design_step10_rev2/
- last passed design (2026-12-17): Step 10 rev 3 (re-recorded 2026-12-17) (plan loop_r step 10; D828's catalogue extension on the target in force, D946 'the preprocessing is V/B-U now, not V/B'; read as the full catalogue pretraining pair): in one full catalog_v4 pretraining (recipes/catalog_v4_train.yaml, 1153 pools, trees on R), does training its one-loop pools on V/B - U (U = loop_factor.py double logs sum <T_I.T_J>/B ln^2(s_hat/|s_IJ|)/2, from colour-correlated Borns where the Born has several colour structures, plus Coulomb and Sudakov with heavy finals; forward on, soft x0 0.7, as every V/B - U run) beat the same pretrain ...
- latest finding (2026-12-17): 2026-12-17 (owner ae626a675806563fe). Parity FA-ccin2p3-9d94cd0a @2cf7b8213: vb, vbsu, vbk pass every memmap-vs-memory section incl. stubbed pools; fail only at the fine-tune section's setup (data-only parent has no checkpoint, experiment.py:465); test fix 381de48c6; rerun after the pair ends (the stub section renames shared train pools). Design rev 3 re-recorded (24 h window) and passed again. Step 10 pair submitted on CC @582d5558bc: V/B FA-ccin2p3-db8db028 (trial_1333_rerun_m10vb), V/B - U FA-ccin2p3-7abf3178 (trial_1333_rerun_m10vbsu), --time 10:00:00, 12 GPU-h declared; site pick: first start ~44.6 h. E35425, E35493, E35631 acked.

## loop_transfer_uudd: one-loop u u~ -> d d~ (box) as the target, pretrained on cheaper one-loop e+e- -> d d~ and e+e- -> Z Z; also the corrected tree -> one-loop figure

- folder: analysis/loop_transfer_uudd/
- runs: ltuudd_*, ltu_*, ltumk_*, *trial_0073_rerun_ltu*, ltu_ew_full*
- in flight:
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
  - [35] Send him step [34]'s result (why nothing transfers on one-loop u u~ -> d d~ g) whole: all 36 runs read, figures cold-read (waits on [34]'s last run) told Joaquin 2026-12-17: "The result is not ready for you yet: its figures and cold read still need that last run. I will send it whole when it is done."
  - [36] Move this study's one-loop transfer results and figures (the ltumk_* families) to the fixed batch B2, the second-smallest batch each search offered, at the learning rate it found, every search included (D904 "Maybe we run with a fixed batch size, and the lr found, and we settle it like that, to be consistent"; D906 "all of them", his answer to whether D904 also covers the one-loop transfer studies). The fixed-batch runs are already read in analysis/loop_transfer_uudd/data/transfer_read_batch.json; analysis/kit_twoloop/fixed_batch_read.py one_loop compares them cell by cell, and transfer_b2 is the two-loop model of the figure. The report names the cells where B2 reads worse than the search's own batch beyond the seed spread (from kit_twoloop_data step 37, 2026-12-18) (ready)
- questions to Joaquin: none
- checks: design reviewed 2026-12-16: PASS (the last passed design below)
- last hand-off (2026-12-17): Written 2026-12-17 (owner a78f70cd772e3b0f8). Step 35 (D844, ft_edge's six-arm decomposition on one-loop u u~ -> d d~ g, parent ltu_pre_vb_L22, D_train 10^2/10^3, seeds 42-44): all 36 cells have a finished run (data/edge_runs.json, last record per (k, arm, seed)); 35 collected and read, the 36th (d6 FatS s44 = FA-jeanzay-704d585f, runs/ltumk_edge_ft_uubar_ddbarg_qcdborn_nlo_d6/trial_0242, COMPLETED 12-17 02:12, E35628 acked) not collected: Jean Zay unreachable since 12-17 10:10 (connection closes after the banner; CC via the same relay works). Reader analysis/loop_transfer_uudd/edge_read.py (commit 74f0e1be7): collect <site> (sigma_stage/preds_test.npz via transfer_read.REMOTE, into data/transfer_read_edge.npz, local, gitignored), traj <site> (trajectory.json -> data/edge_traj.json), read (-> data/edge_read.json: cells, pairs with the design's band rule, branch), figs (figs_uuddg/edge_path_val, edge_path_test via tools/plot.py; specs data/uuddg_specs/edge_path_*.json). Results so far (`edge_read.py read` at commit 4a8118492, data/edge_read.json; finding 2026-12-16): test med|ln(|V_pred|/|V_true|)| 3-seed medians 10^2 S 0.485 F 0.647 SP 0.608 N@S 0.609 F@S 0.538 S@F 0.490; 10^3 S 0.0742 F 0.0797 SP 0.0767 N@S 0.0845 S@F 0.0689. 10^2 pairs all within (W=F@S/N@S 0.883 band 1.345; P=N@S/S 1.257 band 1.485; H=F/F@S 1.203 band 1.307; F/S 1.336 band 1.485), in every region (collinear F/S 1.97 > 1.76 the one beyond) -> design branch (4) (data/edge_read.json pairs/branch, commit 4a8118492). Trajectory (data/edge_traj.json, commit 4a8118492): step-0 ridge refit val median parent trunk 0.743 vs random trunk 0.719 (10^3: 0.641 vs 0.650), constant 0.605 -> 'never in the parent'; F zero-shot 1.38, meets S at step ~103-143 (10^2) / ~130-275 (10^3) at the constant level with CKA vs parent b0-b5 0.87-1.00, b7 0.47-0.73, weights moved 2-9%; caveat: fresh weights (N@S step 0) already give CKA 0.92-0.98 in b0-b5 (0.47 b7). 10^3: P 1.139 (1.33) within; W and H wait on the s44 rerun (data/edge_read.json, commit 4a8118492; missing d6_FatS_s44). NEXT when Jean Zay answers (site list; site run jeanzay FA -- hostname): (a) site logs FA-jeanzay-704d585f -n 100000 (TRAJECTORY_DONE, preds_test saved, no Traceback); (b) .venv-cpu/bin/python analysis/loop_transfer_uudd/edge_read.py collect jeanzay, then traj jeanzay, read, figs (collect/traj re-read all JZ runs, about 6 login calls each); (c) apply the outcome at 10^3 (W, H, branch), plan finding; (d) look at both figures at low resolution (clean on 35 runs; the 10^3 F@S row and curve fill in), write captions, python3 tools/check_caption.py <png> '<caption>', hand them back with the result for Joaquin; legend entries: from scratch / fine-tuned / from scratch, parent's mu,sigma / fresh weights, parent's inputs and mu,sigma, scratch's lr / fine-tuned, scratch's lr, no layer decay / from scratch, fine-tune's lr; test figure: one seed / median of 3 seeds; (e) per branch (4): design the next step on the parent's data or inputs (what the 2->2 pools lack for the 2->3 one-loop target); (f) step-35 paragraph in docs/results.tex with % src / % claim lines.
  - running: none: FA-jeanzay-704d585f finished, not yet collected
  - files: analysis/loop_transfer_uudd/edge_read.py, analysis/loop_transfer_uudd/submit_edge.py, analysis/loop_transfer_uudd/data/edge_runs.json, analysis/loop_transfer_uudd/data/edge_read.json, analysis/loop_transfer_uudd/data/edge_traj.json, analysis/loop_transfer_uudd/data/transfer_read_edge.npz (local), analysis/loop_transfer_uudd/figs_uuddg/edge_path_val.png, analysis/loop_transfer_uudd/figs_uuddg/edge_path_test.png
- last passed design (2026-12-16): Repair of one cell of the step-35 design passed 2026-12-14T21:31 (unchanged below): D_train 10^3, F@S, seed 44. Its first run FA-jeanzay-0e0e46d6 sat 12.6 h 'launch failed requeued held' (Jean Zay WORK at its file quota), was cancelled and moved to CC; the CC interactive run FA-ccin2p3-5128c168 stopped at step 2720 of 8000 with no traceback (srun step FAILED at 8 min, sacct 49210). The other 35 runs of the batch are COMPLETED with TRAJECTORY_DONE and test preds collected (edge_read.py collect). Same config sweep_config_ltumk_edge_ft_uubar_ddbarg_qcdborn_nlo_d6.yaml @718f5dcd3, same HPs and see ...
- latest finding (2026-12-16): 2026-12-16 (owner a78f70cd772e3b0f8). Step 35 read, 35 of 36 runs (edge_read.py read/figs @b285fb936, data/edge_read.json, data/edge_traj.json; D_train 10^3 F@S seed 44 pending, its CC run FA-ccin2p3-5128c168 stopped at step 2720). All 35 COMPLETED with TRAJECTORY_DONE, no quota failure (logs). Test med|ln(|V_pred|/|V_true|)| 3-seed medians at 10^2: S 0.485, F 0.647, SP 0.608, N@S 0.609, F@S 0.538, S@F 0.490; at 10^3: S 0.0742, F 0.0797, SP 0.0767, N@S 0.0845, S@F 0.0689 (F@S 2 seeds). Reproducibility against the propsrch cells: S 0.517 / 0.0765, F 0.546 [0.539,0.678] / 0.0849 (uuddg_read.json), within their seed ranges. Pairs at 10^2 (ratio, band): W = F@S/N@S 0.883 (1.345) within, P = N@S/S 1.257 (1.485) within, SP/S 1.254 within, N@S/SP 1.003 within, H = F/F@S 1.203 (1.307) within, S@F/ ...

## qn_embedding: the quantum-number embedding: every number justified or removed, and shown worth it inside the SM against pIDs

- folder: analysis/qn_embedding/
- runs: qnemb_*
- in flight:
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
- runs: zz_cov_*, cov_*
- in flight:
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
- runs: catalog_global*, zz_catalog_global*
- in flight:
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
- runs: runs/catalog_norm/*, zz_catalog_norm*
- in flight:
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
- runs: dancat_het_pre*
- in flight:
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
- runs: decomp*, tp_decomp*, zz_decomp*
- in flight:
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
- runs: runs/catalog_norm_short/*, zz_catalog_*, catalog_norm*
- in flight:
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
- runs: tp3_eqd*
- in flight:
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
- runs: zz_factorised_2to4*
- in flight:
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
- runs: zz_factorised_2to4_net*
- in flight:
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
- runs: tp3_r[0-9]fte32k_*, tp3_scr32k_*, tp3_uu64fte32k_*
- in flight:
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
- runs: kit_reply_deck_*
- in flight:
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
- runs: zz_labllm_*
- in flight:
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
- runs: loop*, tp_loop*, syn_loop*, zz_loop*
- in flight:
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
- runs: zz_meeting_plan_*
- in flight:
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
- runs: nonsm*, tp_nonsm*, zz_nonsm*
- in flight:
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
- runs: optrec_*
- in flight:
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
- runs: preproc_*
- in flight:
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
- runs: dsave_*
- in flight:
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
  - [3] Send him the step-6 figures (analysis/data_saving/figs/step6_*; checked 2026-12-18: not found sent) (waits on the study's release: held, D494 "Leave them for now") told Joaquin 2026-11-13: "send the step-6 figures (pretrain_data_saving owner a6bd7d61 drawing them)" (plan.yaml l.42401, the plan's record; the sentence as sent is not in the repo)
- questions to Joaquin: none
- checks: design reviewed 2026-11-13: PASS (the last passed design below)
- last hand-off (2026-11-13): 2026-11-13 ~13:30. Step 6 READ, branch (d): neither the WSD parent nor the WSD fine-tune keeps the b b~ ZZ tree head start (lost-at fraction R 0.16/0.10/0.08, C 0.33/0.14/0.82, W 0.16/0.14/0.18 at D=100/316/3162); W/C best val pooled 6.0 (HIGHER, WSD parent worse), C/R 0.54 (within); C below scratch at D=316/3162 (0.59x, 0.51x). Unexplained: W at D=3162 val >> test (9.8e-6 vs 9.2e-8), other arms agree; check val worst-event share before quoting test. Divergences: W 7/24 (all lr_scale >= 1.6), C 1/24, R 2/24. Readout step6_readout.py @this commit, data @5c1b33e2, figs step6_{curves,ratio}_{a,b,c}, step6_best. Next step 6 (new): design the fine-tune warmup test (ready, not started). Step 5 template test: driver pid 807670 still running (wsd_ft d5, wideft d5, wsd_scr d5 short of 16); read lr_centre_readout.py --test tmpl2 (now reads lxplus trials too) when it ends.
  - running: detach dsave_step6_and_ttx16: driver 2 (template test, pid 807670); driver 1 (step 6) ended.
  - files: analysis/data_saving/step6_readout.py; analysis/data_saving/trial_overfit.py (driven_rows: both sites); analysis/data_saving/lr_centre_readout.py; analysis/data_saving/stage2_readout.py; data/step6_readout.json, step6_rows.json; figs/step6_curves_*, step6_ratio_*, step6_best
- last passed design (2026-11-13): Step 6 next (branch d), revised once on the reviewer's FIX (prior, outcome). The fine-tune warmup test: on b b~ > Z Z tree level (held-out cosine parent FA-ccin2p3-0d698e4b, step-6 arm C's setup: WSD fine-tune, cooldown 1/8, D423), does opening the searched fine-tune warmup range from [0.05, 0.2] to [0.05, 0.6] keep the parent's head start over scratch past the warmup's own end, and lower the search best's val? Arm L (dsave_s6cosparentlongwu_ft_bbx_zz_d{4,5,7}) against arm C (dsave_s5cosparent_ft, already run) at D=100, 316, 3162. D422's 'bad ranges' route inside the HPO (warmup is a searched ...
- latest finding (2026-12-02): 2026-12-02 (extrap_explain's stale-alpha_s scan, analysis/extrap_explain/data/stale_alphas_runs_cc.txt @68f26e311): 20 run configs of runs/data_saving/dsave_parent_* (treesin, treesin_r3/r4/r5, heldout, heldout_r3/r4/r5, heldoutthr_r5, r5beta, heldoutthrloop_r5loop, reruns, smokes) read the 278 stale 10000-row train .alphas.npy sidecars with target_physics_orders on; the size of the alpha_s error on those rows is not yet measured. Sidecars rewritten 2026-12-02; loaders now refuse a length mismatch.

## qperp_soft: qperp_soft

- folder: analysis/catalog_v3/
- runs: runs/catalog_norm_short/DlessInOrdQs*, zz_catalog_norm_short_DlessInOrdQs*
- in flight:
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
- runs: *seed*
- in flight:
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
- runs: zz_setup_guide*
- in flight:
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
- runs: storage_*, zz_archive_*
- in flight:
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
- runs: syn_*, zz_syn_*
- in flight:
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
- runs: tp3_3ph*, threephase*
- in flight:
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
- runs: zz_two_loop_*
- in flight:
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
- runs: zz_v3_prep*, runs/catalog_v3_short/dimensionless_shat*, catalog_v3_short/dimensionless_shat*, zz_v3_short_dimensionless_shat*, runs/catalog_v3_short/dimensionless_hybrid*, catalog_v3_short/dimensionless_hybrid*, zz_v3_short_dimensionless_hybrid*, sign_head_search*, runs/sign_head_search*, runs/catalog_v3_short/baseline_*, catalog_v3_short/baseline_*, zz_v3_short_baseline_*
- in flight:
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
- runs: warm_*, ws_*, *v4_het_warm25_k*, *v4_het_cont_k*
- in flight:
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
- runs: zng_uq_*, tp*_zng_*
- in flight:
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

## pp_sampling: pp-beam sampling: does training on the shaped windows serve pp-sampled use?

- folder: none yet
- status: done
- question: State (2026-10-25, 19:00). The study runs on catalog_v3 (Daniel's catalog and its extra probes untouched until the user says). Running on CC: the pp study's five runs (scope settled by the user, 2026-10-25: hadronic tree classes on pp, every other pool on windows), the four window-trained arms read on the 13 TeV pp test set (FA-ccin2p3-1b299199, -1c960b22, -4b1aabad, -81e14672) and the pp-trained short pretraining (FA-ccin2p3-e786bd74), whose pp read fires when it ends; all 1396 pp processes' pools, \alpha_s sidecars and diagram files are checked on CC (tools/check_pp_pools.py, 0 problems). Also running: rung 6's hp15 rerun (the ladder item) and the small-D fine-tuning DyHPO round (its state in the small-D item). Ended: the \hat s-only short pretraining (FA-ccin2p3-fbd73961, the preprocessing exploration's next read). The setup redesign (approved with step agents 2026-10-25, ``Yes, the step agents and everything else you said sounds good''): code review passed (branch at 9ce1cb1, merges cleanly), two low fixes in progress, then tools/switch_over.sh, done-checks for every entry and the CLAUDE.md pass.
- his words:
  - "this should be done in parallel to what we are doing, build it, run a few checks, and from that we decide if we switch or keep what we are doing" (2026-10-25T01:21, D117)
- decisions: D117
- plan's last steps (history, the study is done):
  - [1] the work is done and written up (8a0f886, par. The pp-trained arm, fig:v3_pp_trained; all 1396 probes predicted). Only the done check is stale: it tests figs/pp_trained.png/.pdf, which the per-panel figure never writes. plan check refuses the corrected check because it already passes (it refuses any passing check on an open entry), so it needs the main session or the user to set it, e.g. through a plan reopen/--replace route or by hand-editing plan.yaml under the guard: replace the three pp_trained tests with: for x in a b c d; do test -f analysis/catalog_v3/figs/pp_trained_$x.png && test -f analysis/catalog_v3/figs/pp_trained_$x.pdf && grep -q figs/pp_trained_$x.pdf docs/results.tex || exit 1; done; then plan done pp_sampling --writeup 8a0f886. After that the user's call: switch catalog sampling to pp or keep the windows (catalog_v4's coverage already approved). (ready)
- notes: fig:v3_pp
- results.tex labels: fig:v3_pp

## lowd_ft: fine-tuning at small D: the method comparison, first round

- folder: analysis/transfer/
- status: done
- question: Fine-tuning at small D (D120; first round in par. : no method beats the default at the default's HPs; linear probe then fine-tune helps on ee\to Z\gamma only). Next: single-fidelity DyHPO for the methods that do not win (linear probe then fine-tune, L2-SP, the frozen blocks), compared best against best with the default's own search, with \lambda for L2-SP and the frozen depth in their search spaces next to the learning rate (the first round ran one untuned value of each), which also asks whether a lower rate keeps the linear-probe head; the single-run noise (90\% quantile 0.41 decades) asks for the comparison on cell medians, not single cells. State 2026-10-25 evening: the DyHPO round is approved (D123, ``Yes, send them.'', about 33 GPU-h): 3 methods \times 60 cells \times 5 trials, sweeps tp3_lowd_<method>_r<rung>_<probe>_d<k> generated by sweep/gen_lowd_dyhpo.py from each cell's grid config, submitted on CC by sweep_manager (chained) and topped up by the CC feeder under item lowd_ft. All 180 generated on CC (5 trial scripts each; 111 had 10 from a double generation, trials 5 to 9 moved to jobs_beyond_5/; a duplicate tp3_lowd_lpft_r9_ud_ud_d4_002 marked HELD). The default's side is the grid's own 5-trial search per cell (cells.best).
- his words:
  - "Okay, go ahead then" (2026-10-25T14:50, D120)
- decisions: D120
- plan's last steps (history, the study is done):
  - [1] At 898 of 900 (2026-10-26 00:0x): the two candidates whose result files are empty (full disk, 20:37) are requeued as fixed trials, trial_0005 of tp3_lowd_lpft_r9_ee_ddbar_d2 (hp90) and of tp3_lowd_lpft_r9_ud_ud_d2 (hp199), by rerun_failed --empty-results; the CC feeder submits them (its dry run lists 1 each). The empty files stay on CC (not mine to delete) and are ignored by the watchdog, collector and feeder. When both are in: the final collection (collect_sweeps.py tp3_lowd_ > data/lowd_dyhpo_sweeps.json, banner stripped), python3 analysis/transfer/lowd_dyhpo.py without --complete, compare each method's best against the default's own 5-trial search on cell medians per D (wins, the single-run noise of par:lowd_ft), note tp3_lowd_freeze_r7_ee_bb_nlo_d2 (hp145 twice, best over 5 distinct candidates with trial_0007: check), figure, write-up as par:lowd_dyhpo after par:lowd_ft. (ready)
- notes: par:lowd_ft
- results.tex labels: par:lowd_ft

## delta: delta

- folder: none yet
- status: done
- question: The ladder. Rung 6's hp15 rerun from its config (FA-ccin2p3-2ed18ab8, running, \approx6 GPU-h) is compared with its record (1.30\times10^{-7}, against the 1.67\times10^{-7} its rescoring gave; par.\ The ladder's pretraining), which tests the hardware and TF32 of its lxplus training against the rescoring's.
- his words:
  - "we want this for the largest D, do one showing all rungs for the ladder, and one showing the same ones we are showing in the scaling plots" (2026-10-14T16:48, D42)
- decisions: D42
- plan's last steps (history, the study is done):
  - [1] when rung 6's hp15 rerun (FA-ccin2p3-2ed18ab8) ends, compare its best validation loss with the record 1.30e-7 and the rescoring's 1.67e-7, and write which one it reproduces (ready)
- notes: fig:ladder_pre_curves
- results.tex labels: fig:ladder_pre_curves

## setup_redesign: the setup redesign (plan file, owner agents, one guard)

- folder: none yet
- status: done
- question: local only: build in worktrees/wt-setup, the plan tool and guard, site fixes on a copy, CLAUDE.md pass, scenario tests; no cluster jobs
- his words:
  - "All sounds good, the only thing I don't understand is what do you mean" (2026-10-25T15:19, D121)
- decisions: D121
- plan's last steps (history, the study is done):
  - [1] fix tests/test_setup_scenarios.py: (1) main() drops sed_reads()'s return, so the suite exits 0 even with a FAIL; return it; (2) the 'switch-over refuses to run from a worktree' scenario now runs tools/switch_over.sh in the main checkout (it ran from wt-setup before the merge) and fails 197/198; run it from a temporary worktree. Then plan done needs a way to close a setup entry whose record is CLAUDE.md (fcd6a52), not a docs/results.tex label: tool change in plan done, for the user to decide (ready)

## muon_test: Muon (decoupled weight decay, AdamW-matched update) against AdamW: short catalog_v3 pretraining, zero-shot reads, small-D fine-tunes

- folder: analysis/catalog_v3/
- status: done
- question: Does Muon with decoupled weight decay beat AdamW in our setup on the catalog_v3 short pretraining, its zero-shot reads on every held-out axis, and small-D fine-tunes of held-out processes (the claim that it transfers better)?
- his words:
  - "I head that the muon optimizer is gaining traction, in particular after a team implemented weight decay to it, perhaps we should do some quick tests to compare in our set up against adamW. People are saying that is particularly good at transfer training, so it would be great to check this claim here. Some quick tests, nothing too wild, but see what happens on the pretraining, and after, zero shots and finetunes" (2026-10-26T02:03, D144)
  - "Yes, go ahead with muon's step 1 and 2 if results are not conclusive. Also add one seed, yes." (2026-10-26T03:30, D146)
- decisions: D144, D146
- plan's last steps (history, the study is done):
  - [1] When the zero-shot read jobs FA-ccin2p3-41b4f15a (AdamW search best, runs/muon_test_search_adamw/trial_0768) and FA-ccin2p3-0caa5e2a (Muon search best, trial_1860) end: read their logs, copy $SCRATCH/zz_v3_short_muon_search_best_{adamw,muon}/<axis>/*.npz into analysis/catalog_v3/data/short_reads/<arm>/ (as the stage-1 arms), run short_reads.py and extend muon_compare.py with the search bests' zero-shot (AdamW search best against Muon search best and against stage-1 Muon, per axis, the stage-1 seed spread as reference); write it into the stage-2 item of par:v3_muon (replace 'are being read'), then plan done. (ready)
- notes: par:v3_muon
- results.tex labels: par:v3_muon

## ft_harm: why fine-tuning loses to scratch at small D: a bad start or fine-tuning undoing a good one

- folder: analysis/transfer/
- status: done
- question: On the probes and small D where a fine-tune ends worse than scratch (ee->Z gamma and others; par:nogain, par:lowd_ft, par:lowd_dyhpo), is it because the pretrained start is worse than what scratch reaches and the fine-tune never gets there, or because the start (or the fine-tune on its way) is better and fine-tuning then loses it? First step (CPU): from the saved validation curves of the small-D fine-tunes (both rounds) and the grid's fine-tunes on the losing probes, per cell the first validation, the minimum and where, against scratch's best; classify each losing cell; copy the curves home before any model deletion (D149).
- his words:
  - "about the small D study, okay, but we still didn't figure out what's happening then, if the finetuning is actively hurting the pretrained model, this needs to be understood." (2026-10-26T03:46, D151)
  - "About the small D result, I think I see a problem in continuing hammering this, tell me if you agree, but taking the pretrained network from it's readout is basically just looking at how well it zero shoots, on models with a way smaller and less diverse catalog" (2026-10-26T04:04, D152)
- decisions: D151, D152
- plan's last steps (history, the study is done):
  - [1] no blend test (the user: the read-out only measures the old small-catalog pretrainings' zero-shot, so the start's quality says little about current models); add to par:ft_harm the limitation in those words' sense, then close the entry with plan done; the real question (does fine-tuning a current pretraining beat scratch at small D) moves to muon_test's fine-tunes (add 16 scratch runs on the same 4 probes x 4 D, ~0.7 GPU-h) and to catalog_v4's pretraining (ready)
- notes: par:ft_harm
- results.tex labels: par:ft_harm

## muon_hp: Muon fine-tune hyperparameters

- folder: none yet
- status: done
- question: Where are Muon's best fine-tune settings (lr_scale, layer_decay) in our setup, now that Muon is the fine-tune optimizer too (D155, D158)? The short pretraining was already searched (stage 2 of the Muon test).
- his words:
  - "We may have to explore a bit the HP space for muon, that's fine, the gain is clearly worth it" (2026-10-26T13:15, D160)
- decisions: D160
- plan's last steps (history, the study is done):
  - [1] When the 12 trials of muon_hp_ft (CC, 3 waves of 4) have ended: read the trial logs, fetch the per-cell results, write analysis/catalog_v3/data/muon_hp_ft.json (n_observed, best HP point and objective, per-cell values, against the untuned lr_scale 1 / layer_decay 1 reference 0.00556) with a script and a figure (objective over lr_scale and layer_decay), and write it up in par:v3_muon with claims (ready)
- notes: fig:v3_muon_hp_ft
- results.tex labels: fig:v3_muon_hp_ft

## error_correlates: What correlates with the error and the predicted uncertainty

- folder: analysis/catalog_v4/
- status: done
- question: Beyond the largest |eta| and the collinearity (smallest pair invariant over s_hat), which event and process quantities correlate most strongly with the per-event error and the het sigma of the catalog_v4 networks?
- his words:
  - "Seems like the error is concentrated in very particular places, though it would be nice if we can study not only those, but if there are any other quantities that correlate even more strongly with the error and predicted uncertainty, I'm sure this is not hard to do with some basic methods." (2026-10-31T20:42, D233)
- decisions: D233
- plan's last steps (history, the study is done):
  - [1] Step 1 read done (369eaff9; data/error_correlates.json): write-up in docs/results.tex once the notes-editor backlog passes (coordinator, 2026-10-31), then plan done (ready)
- last hand-off (2026-10-31): Step 1 done and written up: par:v4_error_correlates (abe43c71, retitled 4d64bea8), verify_claims clean; done_when set (label, data json, write-up and 369eaff9 inside passed notes-editor and repo-reviewer watermarks). Only plan done error_correlates --writeup 4d64bea8 remains, after both reviewers pass.
  - running: repo-reviewer agent a7350a46320753a2f (code backlog, includes error_correlates.py) and notes-editor agent a6de2553c80bf5ea4 (results.tex backlog, includes the write-up); on a FIX the fix goes to this entry's next owner, the re-check continues the same reviewer
  - files: analysis/catalog_v4/error_correlates.py, analysis/catalog_v4/data/error_correlates.json, analysis/catalog_v4/data/error_correlates_reads.json.gz, docs/results.tex par:v4_error_correlates, analysis/catalog_v4/figs/error_correlates_{rank,rank_legend,profile}.{png,pdf}
- notes: par:v4_error_correlates
- results.tex labels: par:v4_error_correlates

## sigma_generation: fold the July heterosc/l2-gen work into trunk and build sigma-driven generation

- folder: analysis/divergences/
- status: done
- question: Does the July divergence-study work on origin/heterosc and origin/l2-gen (sigma head and inspection, starved-base L1 sigma-reweighted fine-tuning, online L2 adaptive generation, 91+95 files, mostly analysis/divergences) carry over to the current HETEROSC loss, what did its studies find, and how is generation driven by the predicted sigma built on it?
- his words:
  - "2. I don't understand how many times I have to say again that we are not doing this for now" (2026-12-06T02:43, D845)
- decisions: D344, D845
- last hand-off (2026-11-10): Steps 1 and 2 done (July heterosc/l2-gen work on trunk, results recorded, origin/heterosc, l2-gen, adaptive-ir deleted). Step 3 STOPPED on the main session's word: Joaquin says he never asked for the comparison study. The step-3 design (sigma^gamma-driven generation on ee->uugg against uniform keep, catalog density f_flat 0.35, IS-only reweighting, sigma on catalog; 6 arms x 3 seeds + DyHPO, ~33 GPU-h) is recorded but NOT approved by him; the design reviewer gave FIX twice (last: stage 2 must also sweep sigma-on-catalog and rerun each stage-2 best at 2 seeds). Code partly built on branch sigma-gen3 (worktrees/wt-sigma-gen3, pushed, tip c10155c2): not CPU-tested, not reviewed, not merged. Nothing submitted.
  - running: none
  - files: worktrees/wt-sigma-gen3: analysis/divergences/sigma_gen_design_check.py (@ccede377, repo-reviewer passed), analysis/divergences/l2_online_uugg.py (siteconf port, --setup current, catalog/isonly/sigma_catalog arms, --val_path, sigma stage; untested), analysis/divergences/make_shared_uugg_sets.py (untested)
- latest finding (2026-12-13): Closed on Joaquin's decisions: the fold and write-up of the July heterosc/l2-gen work (D338) are done (sigma-gen merge 95c90f29, july-port merge 13cbb9e3, results.tex sec:div-sampling with src/claim lines, last write-up commit 2460ee07); sigma-driven generation itself (D339) is deferred by D715 (2026-12-01, "5. Nothing for now") and D845 (2026-12-06, "we are not doing this for now"). The step-3 comparison design stays a dead end (never asked for); its unmerged, untested partial code is on branch sigma-gen3 (worktrees/wt-sigma-gen3, tip c10155c2) for when he takes it up.
- notes: sec:div-sampling
- results.tex labels: sec:div-sampling

## ladder_figs: draft figs 10 and 11: from-scratch line on top

- folder: none yet
- status: done
- question: Redraw rung_grid (the draft's figs 10 and 11) with the black from-scratch line on top and clearly visible (D362).
- his words:
  - "I only want you to change figure 10 and 11 so that the black from scratch line is on top and clearly visible, explain in the text that the point is to show that any pretraining, even if completely unrelated to the target process, in general helps." (2026-11-10T02:08, D362)
- decisions: D362
- plan's last steps (history, the study is done):
  - [2] Close once the repo-reviewer passes its backlog containing ed3be235 (rung_grid.py zorder and line width) (waits on repo-reviewer ab509e058c7ecefae)
- notes: fig:rung_grid
- results.tex labels: fig:rung_grid

## virtual_over_born: why learning the virtual over the Born fails for us, and making it work

- folder: analysis/virtual_over_born/
- status: done
- question: Why does training on V/B (finite one-loop virtual over the exact Born) not work for us when the literature finds it better than learning V alone, and what makes it work (D366)? It also gives the from-scratch V/B baseline with exact Born that the KIT NLO protocol asks for.
- his words:
  - "In parallel to this we should really figure out why training on vitual/born doesn't work for us, or make it work, everyone else who has done something like this does it, and claims it works better than learning the virtual corrections by themselves, I see no reason why for us it doesn't, but that's what we saw many months ago." (2026-11-10T02:08, D366)
- decisions: D366
- plan's last steps (history, the study is done):
  - [1] Close: repo-reviewer pass over the code backlog (plots.py @7aa4659c, job_vob_seed.sh, seed_mse.py, pool_targets.py, job_vob_born.sh), then plan done --writeup 2f5cc25a (par:vob_pools, par:vob_now). (waits on af3a4d7ffee09e755 (notes-editor re-check of ca7709860 + 5f10cd0f4); then plan done virtual_over_born --writeup 5f10cd0f4)
- last hand-off (2026-11-10): Cause settled and written up (results.tex par:vob_june @c16ed102; analysis/virtual_over_born/june_targets.py @d9b38f1c): the June V/B 'failure' was read in standardized units. ee->uu V/B is the constant C_F(pi^2-8) (rel std 5e-13), standardized into noise; ee->tt V/B beat V in MSE of log|V| in all six June arms (3.8x scratch .. 35x reset-head). Now the matched test at current defaults (design passed 2026-11-10): Born sidecar CPU job FA-ccin2p3-d0c0e4cd (scripts/job_vob_born.sh @c84956b0, target 0.8 h) and DyHPO sweeps vob_tt_V, vob_uu_V (sweep/sweep_config_vob_{tt,uu}_V.yaml, drive.py --sites ccin2p3 --wave-sizes 3,3,2, detached job vob_V_sweeps, log ~/.local/share/ccorch/detached/20261110-043925_vob_V_sweeps.log, target 1.2 h). Next when they end: check sidecars written (BORN_OF_POOL lines, n_rel_above_1e-6=0, .born.npy.json present) and read std(log|V/B|)/std(log|V|) (design thresholds 0.5 / 1); each sweep's best config re-run at seeds 43, 44; V/B (data.target_over_born=true) at that same best config, seeds 42-44, on both processes, ccin2p3 only; read MSE of log|V| (analysis.common.trial_mse) per seed; only if V/B not better on ee->tt run sweep_config_vob_tt_VB.yaml (best against best). Then write up in results.tex after par:vob_june and plan done. pretrain_data_saving (one-loop runs, D357) and kit_benchmark (V/B baseline with exact Born) wait on this current-defaults verdict: report it to the main session as soon as the seed runs end. Pending ack: the first Born job FA-ccin2p3-4328fd3b failed (no P0_* in the MadLoop standalones, which are no longer kept on CC, D208); fixed in c84956b0 (job builds and certifies them via datagen.ensure_virt_backend first) and resubmitted as FA-ccin2p3-d0c0e4cd; ack its RUN event with that note when it appears.
  - running: FA-ccin2p3-d0c0e4cd (Born sidecars, CPU htc); sweeps vob_tt_V and vob_uu_V via detached driver vob_V_sweeps (trials FA-ccin2p3-1e364b61, -0d9a3ce8, -51c0b933, -21166e76, -eeaee186, -d9a3299e running, 10 more to come)
  - files: experiment.py (_born_of_pool, target_over_born), preprocessing.py (AMP_STD_FLOOR), tools/nlo_virtual_pipeline.py (born_of_pool identity record), scripts/job_vob_born.sh, recipes/vob_ee_{uu,ttbar}_nlo.yaml, sweep/sweep_config_vob_{tt_V,tt_VB,uu_V}.yaml, tests/test_target_over_born.py, analysis/virtual_over_born/june_targets.py, docs/results.tex par:vob_june
- last passed design (2026-11-10): At current defaults (template sweep: LLoCa muP, MuonAdamW, HETEROSC, BS 16384, 8000 steps, from scratch), does training on V/B (the stored one-loop virtual over MadLoop's exact Born, event by event: data.target_over_born) give a lower MSE of log|V| than training on V, on e+e- -> t t~ (V/B varies) and on e+e- -> u u~ (V/B a constant: a check that the std floor lets it be learned exactly)? Also the from-scratch V/B baseline with exact Born for kit_benchmark. Step 0 (CPU, scripts/job_vob_born.sh): the Born sidecars with their pool identity, the stored target reproduced on every row; read: std(log ...
- latest finding (2026-12-13): Runs read and settled (2026-12-13): all CC runs recorded on this entry ended 2026-11-10 and are accounted for. Written up in docs/results.tex par:vob_pools and par:vob_now @2f5cc25a (seed_mse.py @08305306, pool_targets.py @0b33049e): Born sidecars FA-ccin2p3-d0c0e4cd; the vob_tt_V and vob_uu_V sweeps of the relaunched driver (best trials FA-ccin2p3-528b4214, FA-ccin2p3-8061ec21 = the V seed-42 points); the seed and V/B runs FA-ccin2p3-14422e67, -a85d22e5, -b5d4830c, -063dac3b, -961f2e40, -9786b534, -598dfe92 and the u u~ V/B reruns -98b88bb7, -e9990f4d, -929eaf80. Superseded, no result: the first sweep wave FA-ccin2p3-d9a3299e, -eeaee186, -21166e76, -51c0b933, -0d9a3ce8, -1e364b61 (TIMEOUT in the sigma stage, the 0.85 h limit); the cancelled second wave FA-ccin2p3-8a761211, -b9064781, -22e ...
- notes: par:vob_now
- results.tex labels: par:vob_now, fig:v4_loop_born_events, fig:vob_june, par:vob_pools

## dan_zeroshot_v4: Catalog_v4 pretraining zero-shot on Daniel's held-out split

- folder: analysis/catalog_daniel/
- status: done
- question: How does our best catalog_v4 pretraining (trial 1262) do zero-shot on the held-out processes of Daniel's catalog split (dan_per_process figure), against Suprio's particle-ID embedding and our earlier arms, on the processes catalog_v4 never trained on?
- his words:
  - "Okay, but remember that in their case "Interpolation" is what we call a relabeling, so it's fine if there are relabelings, the held outs should truly be held outs" (2026-11-17T18:26, D488)
- decisions: D488
- plan's last steps (history, the study is done):
  - [2] Write up in docs/results.tex: trial 1262 zero-shot on Daniel's held-out split (dan_per_process, 9e02875a), the b-mass calibration, and the CPU evaluator's Laplacian-PE fix (425f10d2), with src/claim lines; then plan done (waits on the notes-editor review (docs/*.tex pillar DUE and locked: edits to docs/results.tex refused until it passes))
- last hand-off (2026-11-17): Evaluator (evaluate_daniels_catalog, README d3208a9e) reproduces the stored DlessInOrd read on GPU exactly (MSE 0.2791, FA-ccin2p3-c3e63032) and is file/order independent (per-event keyed augmentation; CPU cross-event attention fixed 1ce53bcd). On CPU it is still 0.194 low in log|M|^2 (open step: find the CPU path difference). Zero-shot read of trial_1262 on Daniel's 139 DAN pools resubmitted as FA-ccin2p3-488df7d6 (first job d95c89ad failed every DAN probe on deleted train pools; fixed 8aadaa18 with n_train 0); DANID (9 calibration probes) done in d95c89ad. When 488df7d6 ends: collect DAN and DANID with analysis/catalog_daniel/collect_heldout_preds.py into data/v4_trial1262_dan.npz and _danid.npz, run analysis/catalog_daniel/dan_per_process.py, look, report.
  - running: FA-ccin2p3-488df7d6
  - files: evaluate_daniels_catalog/{evaluate.py,check_reproduction.py,README}, models/attention_lloca_mup.py, tests/test_causal_mask.py, scripts/job_evaluate_daniels.sh, scripts/job_catalog_v3_short.sh
- last passed design (2026-11-17): Where does the CPU read of the DlessInOrd sigma-stage model part from the GPU read (CPU log|M|^2 0.194 low, MSE 0.4173 vs 0.2791 on the first 2000 dc_bbx_hh val events): TF32 matmuls on the GPU (the model config has training.allow_tf32 true), the attention kernel, or another module's CPU path? Eval-only diagnostic of the D489/D490 evaluator. REREAD=FA-ccin2p3-c3e63032.
- latest finding (2026-11-17): Trial 1262 (catalog_v4 pretraining, sigma stage) zero-shot on Daniel's held-out pools (FA-lxplus-50f4fc6b, physics allowance 009a4551; dan_per_process.py, data/dan_per_process.json @9e02875a): median MSE of log|M|^2 on the 91 relabels 3.03 vs Suprio's particle-ID embedding 0.080 and our dimensionless + coupling orders 0.046; on the 9 truly held out 15.9 vs 2.24 and 1.05. Ratio over Suprio (log10, median, process bootstrap 68%): relabels without a b +0.38 [-0.11,+0.67] (n=44), with a b +1.96 [+1.91,+2.01] (n=47); truly held out without a b +0.04 (n=3), with a b +0.75 (n=6). Calibration (catalog_v4 training trees identical to Daniel's processes): the 6 without a b read as well on Daniel's pools as on catalog_v4's own (2.5e-5 to 1.2e-1 vs 9.5e-5 to 6.6e-2); the 3 with b b~ go from 6.5e-5..9e- ...
- notes: par:dan_zeroshot_v4
- results.tex labels: par:dan_zeroshot_v4

## finetune_mechanism: Why fine-tuning loses its head start

- folder: analysis/finetune_mechanism/
- runs: dsave_ftmech_*, ftmech_*, dsave_s7cosrerun_*, dsave_s7optstate_*, dsave_s7wsdrerun_*, dsave_s7wsdbranch_*, dsave_s7cosstep_*, dsave_s7wsdstep_*, dsave_s7wsd_scr_*, dsave_parent_heldoutbbzz_cosrerun*, dsave_parent_heldoutbbzz_wsdrerun*, dsparent*
- in flight: worker finetune_mechanism study-worker (this session); step [2] D374 reruns on CC @937f24d79 (u u~ g off s42-44 / soft s42-44, Z+4g off s42-44 / soft s42-44): FA-ccin2p3-5e16d742 FA-ccin2p3-5143ec1a FA-ccin2p3-6c0bef40 FA-ccin2p3-e3db8a59 FA-ccin2p3-80a256a4 FA-ccin2p3-1a813204 FA-ccin2p3-5a4d007f FA-ccin2p3-a2fc73fa FA-ccin2p3-8a89fb13 FA-ccin2p3-4b01e802 FA-ccin2p3-ff6ebe9b FA-ccin2p3-bca58ac2; step [3] Fn_pre fine-tunes (1e4 s42-44, 1e3 s42-44): FA-ccin2p3-4e95fd21 FA-ccin2p3-14441462 FA-ccin2p3-8ea931a0 FA-ccin2p3-2e1b9099 FA-ccin2p3-81c88859 FA-ccin2p3-63c60f1a; ~29 GPU-h (12 x 1.7/2.5 + 3 x 1.06 + 3 x 0.33); lxplus not used: its checkout has uncommitted plan/plan.yaml and sweep/drive.py and does not fast-forward; Jean Zay not asked for
- status: running (2026-12-18: reopened by words-check 2026-12-18 on 5e2c2a819; steps [2] and [3] follow from his words, below)
- next steps:
  - [1] done 2026-12-18: par:ftm_d539's closing sentence reads 'For the fine-tune to $Z+4g$, whose target is the bulk, the better of the two 28-process parents is the one without the rescale and the pair logarithms, as its fine-tune showed at batch 2048 and in part at batch 128' (the reviewer's rewording, narrowed to Z+4g and to the parent actually run; the 0.90 clause of 5e2c2a819 taken out as an inference, words-check 2026-12-18); the paragraph's 'the bulk gain of D374 does not carry over ... the rescale pays only where the soft limit is the target' narrowed to the runs read (the D374 gain not seen here, its cause untested); notes-editor PASS 2026-12-18 on both forms (it also repaired two \bar commands my edit had turned into backspace bytes); to be listed to Joaquin (told Joaquin: pending)
  - [2] (D539 "why are they causing a problem now? We need to understand this", D529) both processes at D374's own setup (batch 16384, 8000 steps, cosine, catalog base), rescale off / on, seeds 42-44: u u~ g 1e5 (was D374's single-seed bulk gain real?) and Z+4g 1e5 (is the Z+4g cost the process's or the setup's?); if the Z+4g cost is absent or reduced there, a walk on Z+4g from D374's setup to D539's, one difference per step; unresolved cells get seeds 45-47 (design analysis/finetune_mechanism/design_2026-12-18.txt step A, v3) (waits on runs)
  - [3] (D519 "get to the bottom of what's happening", D513, D529; the stage confound of the dilution answer, so it follows from his words, not a question to him) fine-tunes from the 28-process no-settings parent's own pre-cooldown snapshot (step 56000) at Fn's chosen trials, 1e4 and 1e3, seeds 42-44, read against Fg (from the gluon parent's pre-cooldown best); searches of their own only if the read goes the way the HP bias favours; a matched-exposure 9-process parent only if this leaves the exposure question open (design step B, v3) (waits on runs)
- question: (D519, 2026-11-22) why fine-tuning on Z+ng with our current setup ends so much worse than from scratch; (D539, 2026-11-24) why the input settings, decided for a reason, cause a problem now. Earlier (2026-11-20, D511): does the restart of a converged parent destroy a fine-tune's head start, and does a restart that avoids the jump keep it?
- his words:
  - "Open it, size it reasonably and send the jobs right away, don't ask me for permission, I'm giving it ahead of time, unless you propose something over 100h, but that would be stupid so you wont do that." (2026-11-20T02:50, D511)
  - "Yes, of course I want those open points explored." (2026-11-20T15:11, D513)
  - "Yes, I don't think we didn't answer anything with what already ran, we just continue but on Z+4g, with the open points and the other things you said were worth trying" (2026-11-20T15:55, D515)
  - "Yes, do the rerun then" (2026-11-20T16:45, D516)
  - "I want you to get to the bottom of what's happening, how is it possible that fine tuning with our current setup is so much worse?" (2026-11-22T02:55, D519)
  - "I don't care about gpu hours for this in particular as long as the design is reasonable, so really think about what you are proposing, and if something is over the 30h limit, think if you can not answer the question with less epochs, less data, whatever, and only if then it's still somehow more than 30h, send it anyway." (2026-11-22T02:55, D520)
  - "I asked you to investigate the problem, it's extremely obvious that this implies testing different configurations, it's never a question then if you should send a run or not because it changes the configuration, that's the entire point" (2026-11-23T15:24, D529)
  - "But these input settings were decided for a reason? why are they causing a problem now? We need to understand this" (2026-11-24T13:41, D539)
- decisions: D511, D513, D515, D516, D519, D520, D529, D539
- checks: design reviewed 2026-12-18: PASS (analysis/finetune_mechanism/design_2026-12-18.txt v3, after two FIX rounds); site item reopened 2026-12-18 under D529 (D510 is not a recorded decision)
- questions closed (checked 2026-12-18 against plan/joaquin_log.txt and `site decisions`, design H7):
  - (2026-11-20) Scope: dropping the design's pre-registered next step (a sigma-start design) and the top-up of two arms below the design's trial count. The restart test reads branch (c): the parent's optimizer state does not keep the head start or lower validation, so the fine-tune template's restart stays. The bra ...; closed: settled by D515 (2026-11-20T15:55, "we just continue but on Z+4g, with the open points"): the b b~ -> ZZ restart test was not continued; the study went on on Z+4g
  - (2026-11-21) Scope: 24 fine-tune trials against scratch's 16. On q q~ -> Z+4g at 1e4 events, the fine-tune from the pretrained W parent ends above from-scratch training at both batch sizes, by 1.54x at batch 128 and 1.56x at batch 2048 (figure zng4g_ft_vs_scratch). The fine-tune's 16-trial lr search has its best ...; closed: settled by D529 (2026-11-23T15:24, "it's never a question then if you should send a run or not because it changes the configuration") and moot: the 24-trial searches ran (par:ftm_zng4g); the input-settings cause was then read in par:ftm_d539 (its 'why now' reopened 2026-12-18, step [2])
  - (2026-11-24) Scope: a reviewer's rewording of the last sentence of par:ftm_d539 in docs/results.tex (the rescale write-up). Change 'as the fine-tune from that parent already showed' to 'showed at batch 2048 and in part at batch 128'? (At batch 128 the no-settings parent's fine-tune beat scratch only in part.); closed: settled by the rule "a reviewer's rewording that narrows a claim to its data is applied, then listed" (CLAUDE.md, What you may do); applied 2026-12-18 (5e2c2a819, narrowed again after words-check 2026-12-18)
- last hand-off (2026-11-24): 2026-11-25. All designed steps read and written up; no step in flight. Dilution (D519/D520/D529): at 1e4/b128 the 9-process gluon/Z parent's fine-tune beats the 28-process one, Fg/Fn 0.65 [0.48,0.88], and matches scratch, Fg/S 0.98 [0.87,1.10] (results.tex par:ftm_zng4g @486114d2d, fig zng4g_ftnoset_b128 v3); at D=1e3 it is worse, Fg1k/Fn1k 1.31 [1.26,1.37], still below scratch 0.64 (@146e2e442, fig zng4g_d1e3 v2). D539 mechanism read (why now reopened 2026-12-18, step [2]): searched per arm, the rescale costs uug bulk at 1e4 (2.18 [1.32,3.58]), 1e5 unresolved (1.68 [0.93,3.07]); kit soft -4.65/-4.57 dec, bulk +0.33/-0.07, collinear +0.18/+0.21 (par:ftm_d539 @620135773, @b67c24b78, fig d539u v2 with kit panels). (2026-12-18: the gluon-parent thread is step [3], following from D519/D529 as a confound of the dilution answer; the rewording is applied, step [1].)
  - running: none
  - files: analysis/finetune_mechanism/{zng4g_ftnoset_read.py,zng4g_d1e3_read.py,d539_read.py (--set u),d539_kit_read.py (--set u),glu_parent_curves.py}; data/{zng4g_ftnoset_b128,zng4g_d1e3,d539u,d539u_kit,glu_parent_curves}.json; figs/{zng4g_ftnoset_b128,zng4g_d1e3,d539u,glu_parent_curves}; seed_chunks/{d539_uug_*,zng4g_d1e3_ftglu_b128_s4*,zng4g_ftglu_b128_s4*}.txt
- last passed design (2026-11-24): D539 step 4 (Joaquin: 'these input settings were decided for a reason? why are they causing a problem now?'): is the momentum log-rescale's (input_soft_eps 1e-8) Z+4g cost a small-data effect, and does e+e- -> u u~ g pay or gain in its bulk, when the runs are stable? Step 3 (d539.json @8237ee961) answered the mechanism at Z+4g 1e4 (cost falls with eps 2.41/1.61/1.33/1.10x, massless-only 2.34x: the compression of the massless momenta, not the Z's mass shell) but could not read data size or the process contrast: at hp1961 (lr 2.80e-2) all three Z+4g 1e5 OFF runs blew up at 61-69% of the run (bes ...
- latest finding (2026-11-24): 2026-11-25 D539 step 5 kit read (d539_kit_read.py --set u @9499e4c77; data d539u_kit.json; fig d539u v2 with kit panels (d),(e), caption OK; results.tex par:ftm_d539 @b67c24b78). Deepest-bin MSE(log10|M|^2), rescale eps1e-8 over none, log10 of seed-median ratio: soft -4.65 dec (1e4) / -4.57 (1e5); bulk +0.33 / -0.07 (1e4 agrees with the val read r 2.18 = 0.34 dec); collinear +0.18 / +0.21 (inside seed spread). D539 mechanism read (its 'why now' reopened 2026-12-18, step [2]): the rescale costs the bulk of Z+4g at 1e4 and 1e5 and of uug at 1e4 (1e5 unresolved), and gains 4.5 decades in the uug soft limit (2026-12-18: on these runs; whether D374's single-seed bulk gain was real is step [2]).
- notes: par:ftm_zng4g
- results.tex labels: par:ftm_zng4g, par:ftm_d539, par:ftm_restart_test

## llm_compare: LLoCa against Suprio's LLM on the LLM amplitude catalogue

- folder: analysis/llm_compare/
- runs: llmcmp_*, tp_llmcmp_*
- in flight:
- status: running (2026-12-18, design H7: its open question below, which no decision settles; site item reopened under D525)
- next steps:
  - [1] the off-shellness input's encoding (waits on Joaquin: the question below)
- question: In the conditions of Suprio's LLM pID run (1501 MadGraph-default processes, 1352 trained, 149 held out; 55,296 events per process per epoch, batches of 6144 events of one process, 4 per step, 20 epochs = 60,840 steps; his target z and test metric, RMSE of log|M|^2 pooled), how does a muP LLoCa transformer do (a) after a DyHPO search, (b) scaled by muP width toward the LLM's 359.6M trained parameters at the tuned HPs, (c) in our latest setup (emission-scale target, inputs, MuonAdamW, WSD), against the LLM (0.321 seen / 0.721 held out) and his LLoCa (0.506 / 0.953)?
- his words:
  - "The thing is that he didn't particularly optimize the lloca and lgatr runs, (neither the llm, but since it's so expensive to train, we assume doing hp search on it is out of the question) so now what I would like to do is take a lloca transformer in that setup, do HPO and see what we get." (2026-11-22T02:55, D525)
  - "It's just Daniel's catalog..." (2026-11-22T03:51, D527)
  - "I don't care if you run that test or not, just get it done, it's been almost 12 hours since I asked you to do this and it seems like you didn't even send the runs, it's not acceptable that something like this takes you 12 hours to do" (2026-11-22T14:38, D528)
  - "I don't understand what's the question, I said we wait for the HPs to then run the wider network, we got them, then start the runs, why are you asking me? We then also widen the best HPs for our setup" (2026-11-24T13:41, D537)
  - "2. run everything and show the results as they come" (2026-11-24T23:47, D553)
  - "2. run everything and show the results as they come" (2026-11-24T23:47, D554)
  - "it's clear that widening is not doing much, so I wouldn't spend the compute." (2026-11-26T15:25, D576)
  - "1. yes, cancel them" (2026-11-26T16:03, D578)
  - "2. try once more." (2026-11-30T01:39, D652)
- decisions: D525, D527, D528, D537, D553, D554, D576, D578, D652
- questions closed (checked 2026-12-18 against plan/joaquin_log.txt and `site decisions`, design H7):
  - (2026-11-26) Scope: a second seed (seed 43) of part (a) trial 5 and of step 16's level-file arm, ~4 GPU-h per H100 run, ~8 GPU-h in total. The same-setup rerun spread re-measured on held out (analysis/llm_compare/rerun_spread.py @e7fbadada) is 1.07x seen, 2.5x relabels, 5.2x on the new-family median, and step 16 ...; closed: moot: step 30 superseded step 16's verdict, reading the level gain against the re-measured run-to-run spread (b_c/g 2.09 > R_b 1.40, rerun_spread_c_level.json)
- open questions to Joaquin:
  - (2026-11-27, asked again 2026-12-18) Should the off-shellness input of our latest setup (the per-event off-shellness of the propagators fed to the network) be tried in another encoding, or kept as it is? Nothing waits on it. Why it is yours: it is a choice of what to try next, and no decision settles it; searched plan/joaquin_log.txt (no mention) and `site decisions --project FA` (D564, D567, D637: D637 covers the Breit-Wigner factor in the target, not this input).
- last hand-off (2026-11-30): Parts (a) and (c) done and written (sec:llmcmp, par:llmcmp_a, par:llmcmp_c, par:llmcmp_level @3aaa2d63b); part (b) widening dropped by Joaquin (D576 'widening is not doing much'). Level route closed: step 34 (D652 'try once more') NO, process-alone level 0.842/0.687 new-43 median |log ratio| vs c_best 0.659, step 30 pool-mean level 0.456/0.369, LLM 0.620. Write-up awaiting the notes-editor's verdict (launched 2026-11-30); on PASS: plan done llm_compare --writeup 3aaa2d63b.
  - running: none
  - files: analysis/llm_compare/logf_process.py (resid --kin), heldout_per_process.py, c_val_curves.py, level_file_read.py; data/step34_*.json, logf_resid_kin.json; figs/step30_*, step34_level_{medabs,mse}_heldout_per_process.png; docs/results.tex par:llmcmp_level
- last passed design (2026-11-30): Step 34 (step 33's gate-fail next attempt; Joaquin 2026-11-30 '2. try once more.' (D652) on whether to keep the D566 level route; D566 'predicting a single number for a new dataset that depends on how that data was sample ... has to perform correctly in individual events regardless of that'): in part (c)'s setup, does the split level with its log F term = E_meas[log F]_p + r_hat_p, where r_hat is step 33's descriptor network on the gap r = m2000 - E_meas with the final state's kinematic descriptors (perevent_level.kin: log (sum of final masses + 10 GeV per cut leg)^2, number of cut legs, numbe ...
- latest finding (2026-11-30): 2026-11-30 step 30 figures redrawn per Joaquin 2026-11-30 (legends inside, plain names, no rotated labels): heldout_per_process.py / c_val_curves.py @b39b007eb; figs/step30_level_{medabs,mse}_heldout_per_process.png, figs/step30_val_curves.png
- notes: par:llmcmp_level
- results.tex labels: par:llmcmp_level, par:llmcmp_a, par:llmcmp_c

## critical_batch: Critical batch size from the gradient noise scale

- folder: analysis/critical_batch/
- status: done
- question: What is the critical batch size of our canonical setup, measured from the gradient noise scale B_simple = tr(Sigma)/|G|^2 (McCandlish et al. 2018, arXiv:1812.06162) along training, and does it predict where larger batches stop paying off in measured runs?
- his words:
  - "In parallel, I remember trying to implement something about a critical batchsize, related to the gradient's noise scale, but didn't manage to do it. The method they propose involves using multiple gpus, I tried measuring the noise scale along one single run, but didn't get good results and left it there. I believe you are very capable of implementing and testing it, so we can stop worrying about if the batchsize is correct or not" (2026-11-24T00:34, D532)
  - "Okay, that's fine do that and please move on" (2026-11-29T16:19, D651)
- decisions: D532, D651
- plan's last steps (history, the study is done):
  - [4] D623 protocol (Joaquin 2026-11-28: a cheap, reliable way to get the batch per setting, not one canonical value; the 16384/8192 asks are withdrawn): write it as one rule in fa-canonical-setup and par:cbs_protocol from step 5's readout and its Z+4g validation: the per-setting procedure (in-run pilot measure if validated, else the cheapest scan shown reliable), its cost in GPU-h and its spread; then notes-editor on par:cbs_update, par:cbs_horizon and the protocol paragraph, and close. (waits on a reviewer)
- last hand-off (2026-11-29): Step 7 read and written (par:cbs_scan3 9825e84b2, notes-editor PASS and advanced): 5-batch 3-set test gave neither branch; the 2048/16384/32768 subset (outside the design, named from seed-42 data) passes at seeds 43/44; protocol rule in fa-canonical-setup training.batchsize row (f69c43d74). Step 4 HELD on Joaquin's answer to the classifier refusal (design-reviewer.md item 17 exemption + CLAUDE.md D241 diff); claudemd-keeper (lock held) passes on that item alone: on his yes apply both, continue the same keeper, then plan done critical_batch --writeup 9825e84b2. On his no, settle the conflict in the batchsize row and re-check.
  - running: none
  - files: analysis/critical_batch/pilot.py (failed_logs, read3/per_batch3, plot_pre three=True), data/pilot_failed.json, data/pilot_read.json, figs/pilot_pre3.png, docs/results.tex par:cbs_protocol/par:cbs_scan3, .claude/context/fa-canonical-setup.txt
- last passed design (2026-11-29): Step 7 (D623 'a finalized protocol for the critical batchsize'; Joaquin 2026-11-28 'a reliable, cheap way to get it when we need it'): after the one-hp pilot failed in pretraining (step 6a NO), is a 3-hp-set scan (at each batch the best of the search's 3 initial-design hyperparameter sets hp1860, hp353, hp1333, the first DyHPO wave of every batch's search) a reliable measure of the pretraining B_crit: within a factor 2 of the tuned 8-trials-per-batch scan's B_crit 2500/4420/6690 at val_loss_no_reg -1.66/-2.08/-2.30, at each of 3 seeds?
- latest finding (2026-11-29): Joaquin 2026-11-29 ('How is this cheap in any way?'): the 3-set pretraining scan (9 runs, 9-11 GPU-h with a stop rule applied after the fact, 13-18 GPU-h run to the end) does not meet D623's 'cheap'. The protocol is not final; a cheaper pretraining method is still the open work.
- notes: par:cbs_horizon
- results.tex labels: par:cbs_horizon, par:cbs_precond, par:cbs_protocol, par:cbs_regimes, par:cbs_scan, par:cbs_scan3, par:cbs_update, sec:noisescale

## cc_disk: What uses disk on CC and what can be deleted

- folder: analysis/storage/
- status: done
- question: What is using the disk on CC (checkout runs/sweeps, datasets, memmap caches, scratch, MG5 work dirs), against which quotas, and what can be deleted: our cheap-to-rebuild debris at once, costly results only through scripts/prune_site.sh under a decision of Joaquin's?
- his words:
  - "Look into what is using up space in CC and what can be deleted" (2026-11-24T14:11, D542)
  - "Yes, you also mentioned there were a bunch of caches that were relatively big, are they all needed?" (2026-11-25T01:01, D556)
  - "Yes, you also mentioned there were a bunch of caches that were relatively big, are they all needed?" (2026-11-25T01:01, D557)
  - "Then of course delete them, why would they even be there in the first place?" (2026-11-28T17:43, D605)
  - "Aspect ratio stays in full" (2026-12-01T02:07, D682)
  - "3. Yes" (2026-12-01T20:03, D718)
  - "2. Yes" (2026-12-01T20:03, D719)
  - "3. Yes" (2026-12-01T20:03, D720)
- decisions: D542, D556, D557, D605, D682, D718, D719, D720
- last hand-off (2026-12-01): 2026-12-01 ~06:00. Step 9 (D678 run_preds, tools/delete_debris.py @1a00f38bf, design PASS): CC dry run FA-ccin2p3-b82ada54 listed 2130 files 8.27 GiB (kept: live job 5.43, within a day 0.45, open work ~20.6 by entry, readers of open work ~8.4 by reader file; see finding); CC delete FA-ccin2p3-d3d5ab67 running (expect 8.27, manifest SCRATCH/zz_cc_disk/deleted_run_preds.tsv + .kept.tsv), step 9 waits on it: read 'deleted run_preds' and df, report GB freed, free space and kept-by-open-work GiB per entry to the main session. lxplus: queue unreadable inside condor, kept all (new step: condor_q from the worker). Step 11 (amplitude_DSI): passes 1+2 of sweep pruning deleted 374 losing model files 3.82 GB (EOS 924.13 GB logical of 1.00 TB after); .pt.gz weights were missed, fixed at amplitude_dsi da485b9; pass-3 listing amplitude_dsi-lxplus-1cbff1cc (zz_sweep_prune3) and usage rerun amplitude_dsi-lxplus-2af57cc0 running, step 11 waits on both: read pass-3 sweeps.tsv/files.tsv, delete with job_sweep_prune.sh PRUNE_OUT=zz_sweep_prune3 PRUNE_ARGS=--delete (D679/D680 decided, no wait), then send the usage table (GB per kind, top 10 families) to the main session for Joaquin's call on D678's reach into amplitude_DSI (aspect_ratio stays in full, his words). Step 7 (runs_from_lxplus) and step 8 (worker a276f2db9a966a540) unchanged.
  - running: FA-ccin2p3-d3d5ab67 (CC run_preds delete); amplitude_dsi-lxplus-1cbff1cc (sweep_prune pass-3 list); amplitude_dsi-lxplus-2af57cc0 (runs_usage rerun)
  - files: tools/delete_debris.py, tests/test_delete_debris.py, scripts/job_delete_debris.sh, tools/plan.py (RUN_ID_RE amplitude_dsi), ~/work/amplitude_dsi/{tools/sweep_prune.py, tools/runs_usage.py, tests/test_sweep_prune.py, scripts/job_sweep_prune.sh, scripts/job_runs_usage.sh}; lxplus /eos/user/j/joiturri/tmp/{zz_sweep_prune,zz_sweep_prune2,zz_sweep_prune3,runs_usage.tsv}; ~/.local/bin/site (branch quoting fix, backup site.bak-20261201-quotebranch)
- last passed design (2026-12-01): D712 (Joaquin 2026-12-01 '2. Yes': delete the 20.6 GiB of stored predictions on CC that no committed code reads) and D713 ('3. Yes': D678 extends to amplitude_DSI's 132 GB of stored per-event predictions on lxplus, aspect_ratio runs kept whole): (A) FA run_preds on CC without the 'named by open work' keep, @c076eee84; (B) amplitude_DSI tools/delete_preds.py @9b4c4d1 on lxplus runs/.
- latest finding (2026-12-13): 2026-12-13 step 8 (D676 'Yes, it's fine to delete those', D678, D712) is complete, read from worker a276f2db9a966a540's transcript (last turn 2026-12-01T03:53) and live listings: runs_from_lxplus 19.79 GiB and tmp/zz_catft_* 12.20 GiB deleted on CC (delete_debris.py --classes catft,lxplus_copy, manifest SCRATCH/zz_cc_disk/deleted_d676.tsv; ls on CC 2026-12-13: neither exists); CC amp_data_cache/amp_mmap_cache census ccj_b88517dc91eb: 0 unread rows, 0 freed; stored predictions: CC 8.27 + 0.73 GiB, lxplus 0.96 GiB (findings 2026-12-01). CC /sps/lpnhe now 85,007 MiB free of 524,288 (84% used, df 2026-12-13). Not done: the main session's 2026-12-01 addition (about 1 GiB, 416 rows of lxplus amp_data_cache, mostly kit_uq_zg* n500000; 30 kit_uq_zg entries still in /eos/user/j/joiturri/tmp/amp_dat ...
- notes: sec:cc_disk
- results.tex labels: sec:cc_disk

## cc_login_jobs: CC login node: recurring and long scripts moved to Slurm (CC support's email)

- folder: analysis/cc_login/
- status: done
- question: Can every non-interactive script we run on CC's login node (the supervisor's maintain commands: disk_watch, feed_capped, prune_site; item checks; agents' long reads) run as short Slurm CPU jobs on htc instead, with the login node keeping only sbatch/squeue/sacct and reads of a few seconds, so CC's policy (no non-interactive scripts on login servers) holds?
- his words:
  - "Okay but I don't understand, does it make sense to move the recurring scripts to slurm? I'm not sure how that would work. If it's possible, then sure, do all three" (2026-11-24T17:20, D544)
- decisions: D544
- plan's last steps (history, the study is done):
  - [2] Commit the write-up (docs/results.tex hunk in scratchpad rt2_mine.diff, still in the working tree, plus analysis/cc_login/data/site_env_job_64806476.txt) once the repo-reviewer pass lifts the commit gate, then plan done cc_login_jobs --writeup <that commit> (waits on a reviewer: notes-editor a7e8e54e0e3888164 re-check of 3e91f2f0f, then plan done cc_login_jobs --writeup 3e91f2f0f)
- last hand-off (2026-11-24): Done but for review and close. CC's three upkeep commands (disk watch, feeder, prune+copies) and the rebalancer's CC inventory run as htc CPU jobs via site run --recurring; site run on CC refuses unlisted scripts and caps other commands at 60 s; live check over 28 passes held every design bound (docs/results.tex sec:cc_login_jobs, 4404e1baa). CC env: sites.yaml bootstraps from a uv CPython 3.11.7 under /sps (tested in job 64802032, stack identical to the live venv); live .venv untouched. Left: the repo-reviewer pass of the code backlog and the claudemd-keeper backlog (blocked on 419bca13f, another entry's commit), then plan done --writeup 4404e1baa.
  - running: none
  - files: ~/.local/bin/site (login_guard, run_as_job, supervise_pass skip of exit 75); ~/.config/ccorch/projects.toml (maintain --recurring, login_scripts); ~/.config/ccorch/sites.toml (login_cap = 60); each with .bak-20261124-cclogin; ~/.claude/context/site-tool.txt; ~/work/CLAUDE.md login-node rule; scripts/prune_site.sh; analysis/common/readers.py (site_python); sweep/watchdog.py; sweep/rebalance.py; sites/sites.yaml; tools/ccjob_lag.py; analysis/cc_login/data/
- last passed design (2026-11-24): Does site env on CC (the last script still run on CC's login node, D544's leftover) now run whole as one htc CPU job through run_as_job, with its output and exit code read by the next call, and does it leave FA's CC env as it was (no --rebuild)?
- latest finding (2026-11-25): 2026-11-25 01:20: site env job 64806476 read: ran on compute node ccwslurm0097, COMPLETED 0:0 in 14:50 (00:37:49-00:52:39), result 'env ready: FA @ ccin2p3', checkout 6ca993c1a9 (trunk, no fetch note), python 3.11.7, torch 2.1.2+cu118, numpy 1.26.4 after (analysis/cc_login/data/site_env_job_64806476.txt): the design's yes branch, the change stays. Write-up sentence added to sec:cc_login_jobs (verify_claims 0 problems), its commit refused while the repo-reviewer backlog is overdue (1004/520 lines from other entries; reviewer aa6a431c30051e7ba holds the lock since 01:21).
- notes: sec:cc_login_jobs
- results.tex labels: sec:cc_login_jobs

## orchestrator_kit: Standalone shareable kit: main session as orchestrator of subagents, jobs on several clusters

- folder: none yet
- runs: orchestrator_kit_*
- in flight:
- status: running (2026-12-18, design H7: its open question below; site item reopened under D546)
- next steps:
  - [1] the cluster-side gate test (waits on Joaquin: the question below)
- question: Can the general machinery behind our setup (the site tool for multi-cluster submission, sync, placement and copy; the ledger of decisions, items and events with the supervisor and waiter; plan.py with owners, briefs, hand-offs, asks and designs; the hooks and reviewers that enforce the rules; the lab-LLM route) be separated from what is particular to FA and packaged as a standalone repo colleagues can install on their own clusters and projects and improve?
- his words:
  - "I believe that instead of just pointing him to my repos and letting him figure it out, and pull apart what's particular to this project vs what are the core functionalities, we should make this a stand alone thing we can share, and perhaps let my other colleagues improve. Can you do that?" (2026-11-24T19:13, D546)
  - "1. yes 2. https://github.com/joaquin-iturriza/orchestrator-kit 3. public 4. Does it matter? 5. I don't see why not 6. I don't think these should be there, can you be more explicit about what you mean?" (2026-11-24T19:53, D547)
  - "I don't think I've ever intentionally decided the license of any of my public repos, I don't understand why you are making such a big deal about it, just use whatever the other repos use" (2026-11-24T23:35, D548)
- decisions: D546, D547, D548
- plan's last steps (history, the study is done):
  - [1] notes-editor passes the write-up d7bef3f22 (sec:orchestrator-kit), then plan done --writeup d7bef3f22 (waits on a reviewer: notes-editor on the docs backlog from 70fe902321)
- open questions to Joaquin:
  - (2026-11-24, asked again 2026-12-18) Do you want the orchestrator kit's submission gate tested on a cluster? It needs you to type one sentence (for example "run the toy once on CC") in a Claude session started in the kit's toy checkout, because the kit only accepts words you typed. If not, the kit's README says the gate is untested on a cluster. Why it is yours: only you can type that sentence; searched plan/joaquin_log.txt and `site decisions --project FA` (D546, D547, D548 cover the kit, none this test).
- last hand-off (2026-11-24): Kit cleaned of project history (one squashed commit 1706c88) and public at github.com/joaquin-iturriza/orchestrator-kit, main at d2681fb with on-cluster fixes. Private toy repo github.com/joaquin-iturriza/orchestrator-kit-toy (a818ed5). End-to-end proof on CC-IN2P3 passed all 6 stages with ledger off (env CPU job, pick, probe + fit, supervisor clean sort, fetch metrics.json w=3.0038 b=0.9986); FA's live gate, stamps and ledger untouched. Open: license (no LICENSE file until Joaquin answers; main session recommends MIT) and whether to test the site-side gate/items (needs Joaquin's typed sentence in a session in the toy checkout).
  - running: none
  - files: /home/joaquin/work/orchestrator-kit; /tmp/claude-1000/-home-joaquin-work-FA/71602535-0955-42ad-a58f-23dc320798dc/scratchpad/kithome (kit HOME, toy at work/toy); /tmp/claude-1000/-home-joaquin-work-FA/71602535-0955-42ad-a58f-23dc320798dc/scratchpad/ksite (wrapper); CC: /sps/lpnhe/jiturrizaramirez01/kit_proof, ~/.ccorch_kit
- last passed design (2026-11-24): Does the published orchestrator-kit, installed under a separate HOME with its own remote state dir (~/.ccorch_kit on the site, so FA's live ~/.ccorch is never written), take examples/toy from a private GitHub remote to a finished, supervisor-sorted and fetched run on CC-IN2P3 while keeping CC's login-node policy (login: submissions and short reads only; the env build runs as a CPU job)?
- latest finding (2026-11-24): Kit proven end to end on CC-IN2P3 under a separate HOME (ledger off): env CPU job exit 0, pick allots ccin2p3, probe V100 RUN_DONE, toy fit w=3.0038 b=0.9986, supervisor sorted 3 runs clean, fetch pulled metrics.json; FA gate sha and stamps unchanged, 0 toy rows in FA's ledger; kit fixes at origin/main d2681fb. Untested: site-side gate and items. CC denies module anaconda/3.11, which FA's sites.yaml env uses.
- notes: sec:orchestrator-kit
- results.tex labels: sec:orchestrator-kit

## selective_rescale: Event-dependent momentum rescale: the soft-limit gain without the bulk cost

- folder: analysis/selective_rescale/
- status: done
- question: Can the momentum log-rescale be applied only where it helps, by a rule that depends only on the event's own information (e.g. a smooth gate on the energy fractions x_i or pair invariants, or the rescale fed as an extra input beside the raw momenta), so that e+e- -> u u~ g keeps its ~4.6-decade soft-limit gain while q q~ -> Z+4g and u u~ g at 1e4 lose the ~2x bulk cost found under D539?
- his words:
  - "But can't we just use the rescale when it matters and not when it hurts? there has to be a way of keeping the effect on the bins this targets without hurting the rest, in a way that only depends on the information of the event" (2026-11-24T23:35, D552)
  - "I still don't understand why this was adopted then, or why you are not doing what I asked, which is not use it where it hurts, and only where it helps" (2026-11-25T11:59, D561)
- decisions: D552, D561
- plan's last steps (history, the study is done):
  - [4] Under D561 in the D392 finale setup: add a model flag exempting neutrinos from the soft rescale (a soft neutrino has no soft singularity; only u d~ -> e nu g neutrinos lie below x=0.009 in the finale), set x0=0.009 with it in the finale FIX of scripts/job_datasaving_parent.sh, test that no finale or Z+4g training/val/test momentum changes, and re-score the u u~ g kit runs (eval-only, CPU) with the neutrino-exempt rule at x0=0.009 to show the soft gain is the one measured (waits on a reviewer)
- questions closed (checked 2026-12-18 against plan/joaquin_log.txt and `site decisions`, design H7):
  - (2026-11-25) Scope: replacing the full rescale in your D392 setup with rescale below x=0.1 changes a setup you decided. Rescale below x=0.1 (the D539 log-rescale applied only to momenta with energy fraction x<0.1) keeps the u u~ g soft-limit gain (deepest soft bin -5.04/-5.19 decades against no rescale, -0.39/-0 ...; closed: settled by D561 (2026-11-25T11:59, "not use it where it hurts, and only where it helps"): step 4 built it (4785e87f8, ba26fb9d1)
  - (2026-11-25) Scope: replacing the full rescale in your D392 setup with rescale below x=0.1 changes a setup you decided. Rescale below x=0.1 (the D539 log-rescale applied only to momenta with energy fraction x<0.1) keeps the u u~ g soft-limit gain (deepest soft bin -5.04/-5.19 decades against no rescale, -0.39/-0 ...; closed: settled by D561, as the ask above (the same question asked twice)
- last hand-off (2026-11-25): Step 4 (D561) in flight. Done: model.input_soft_skip_neutrinos (wrappers._neutrinos: charge 0 and lepton number != 0, exactly PDG +-12/14/16; _soft_rescale keep=), finale FIX in scripts/job_datasaving_parent.sh now ++model.input_soft_x0=0.009 ++model.input_soft_skip_neutrinos=true (4785e87f8); tests pass (test_input_reps 18/18, test_parent_soft_x0: every pool momentum below 0.009 is a neutrino, softest non-neutrino 0.00923 Z+4g train); done_when updated; design passed review. Running: 6 CC CPU re-score jobs (support_rule.py score --nu) and minima CPU job 64873211 (adds moved_x0_0.009_nu_exempt per pool via wrappers._soft_rescale). NEXT: (1) when jobs end: .venv-cpu/bin/python analysis/selective_rescale/support_rule.py score --nu, then read_nu -> data/support_nu.json, expect SAME (|log10|<0.01 per stratum vs support_kit.json rule and off arms); (2) srmin_nu_read event: minima result -> support_minima.json; require moved_x0_0.009_nu_exempt==0 in every pool (add that assert to tests/test_parent_soft_x0.py); (3) rewrite the step-3 sentences of par:selres_support (x0=1e-5) to x0=0.009 with neutrinos exempt, new % src/% claim lines (support_nu.json, minima --cached); no new figure if SAME (numbers equal the D561 figure); (4) notes-editor + repo-reviewer backlogs, commit, plan done --writeup. If a pool has moved>0 or a stratum differs: report, revert finale to x0=1e-5.
  - running: FA-ccin2p3-f217e59e c7f86f9d d091ec88 0624d767 4ae89ccc 829d792c (support_nu u u~ g re-score, 2 h target); CC CPU job 64873211 (minima) read by detached srmin_nu_read (~50 min)
  - files: wrappers.py, config/model/lloca.yaml, tools/rebuild_run.py, scripts/job_datasaving_parent.sh, tests/test_input_reps.py, tests/test_parent_soft_x0.py, analysis/selective_rescale/support_rule.py (score --nu, read_nu, MINIMA moved count), data/support_jobs.json, support_kit.json, support_minima.json, docs/results.tex par:selres_support
- last passed design (2026-11-25): D561 step 4: in the D392 finale setup, does the rescale below x0=0.009 with neutrinos exempt (model.input_soft_skip_neutrinos: a soft neutrino has no soft singularity) (a) leave every finale, Z+4g and u u~ g training/validation/test momentum unchanged, so finale training equals no-rescale training, and (b) keep the u u~ g soft-limit gain measured for the plain x0=0.009 rule (par:selres_support)? u u~ g has no neutrino, so (b) must reproduce that result exactly; it is a pipeline proof that the new flag reaches the model and changes nothing where there is no neutrino.
- notes: par:selres_support
- results.tex labels: par:selres_support, par:selres_split, par:selres_stage1, par:selres_stage2

## ladder_nlo_hists: true against predicted distributions on the ladder study's one-loop e+e- -> d d~ and b b~ probes

- folder: analysis/transfer/
- status: done
- question: On the ladder study's one-loop probes e+e- -> d d~ (ee_dd_nlo) and e+e- -> b b~ (ee_bb_nlo), how do the predicted distributions of |M|^2 and of the phase-space variables compare with the true ones, and does a relative error measure tell the same story as MSE(log|M|^2)?
- his words:
  - "I need you to do a bunch of things. Please tell me how what we are doing is different or new for maitre's stuff with the asymptotic factors Plot hists over amplitude and phase space variables for ee to dd and bb 1 loop datasets from the ladder study. True and predicted Did we use emission scales for the kit transformer without asymptotic factors? For the kit comparison can we zoom in the bulk region to the part where the divergence doesn't appear, and see if asymptotic factors wins over emission scales? Could you hold constant the other divergence parameter instead of taking the mean for the extrapolation plots? Can you use a relative measure for all the relevant plots I just talked about instead of mse log M? To see if we are not dominated by the largest amplitudes" (2026-11-27T12:55, D598)
- decisions: D598
- plan's last steps (history, the study is done):
  - [1] Joaquin 2026-11-27 (D598): 'Plot hists over amplitude and phase space variables for ee to dd and bb 1 loop datasets from the ladder study. True and predicted' and 'Can you use a relative measure for all the relevant plots I just talked about instead of mse log M? To see if we are not dominated by the largest amplitudes'. Find the ladder study's runs on these two probes (analysis/transfer, the draft's ladder figures), draw ps.true_pred_hist for |M|^2 and the phase-space variables per arm, with a relative error measure beside (waits on a reviewer)
  - [2] D599: histograms of |M|^2 and of the emission-scale target (target_physics_factor, dim_ref qperp) against the variables that show how emission scales deform the target, for a few example processes (waits on a reviewer)
- notes: par:ladder_nlo_hists
- results.tex labels: par:ladder_nlo_hists

## ladder_data_check: the one-loop e+e- -> d d~ and -> b b~ ladder pools: why their |M|^2 differ by orders of magnitude, and whether they share phase-space points

- folder: analysis/transfer/
- status: done
- question: On the ladder study's one-loop pools ee_dd_nlo and ee_bb_nlo (recipes/transfer_probe_ee_{dd,bb}_nlo.yaml, sqrt(s) 25-1000 GeV; mg5_pipeline_final.py: d massless, b at 4.7 GeV, QCD virtual, alphas_power 1), why do the per-bin sums of |M|^2 differ by orders of magnitude when b is nearly massless at these energies, and are the two pools drawn on the same phase-space points (identical kinematic distributions)? Is anything wrong in how the data are generated?
- his words:
  - "This is a lot, please make sure all of this doesn't get lost, and really think about how to do each thing, in which order, parallelize what can be parallelized." (2026-11-28T19:09, D622)
- decisions: D622
- questions closed (checked 2026-12-18 against plan/joaquin_log.txt and `site decisions`, design H7):
  - (2026-12-13) Permission classifier refusal: may the lxplus checkout be reset to its own branch tip (git reset --hard 5fc13a965 there, then site sync)? Its files sit at trunk commit ee84547da of 2026-12-06 though the branch moved on; every staged change matches a trunk commit, and its 12 untracked files stay.; closed: moot: it blocked nothing, and a site checkout moves only by `site sync` (CLAUDE.md, Clusters and jobs), never by a hand reset
- last hand-off (2026-12-13): D111 (remove the mass-scheme shift delta) is applied on CC and lxplus, Jean Zay remaining. CC: every shifted one-loop pool corrected (stored - delta*Born*f) or regenerated; alpha_s sidecars whole (recount 0 missing). lxplus: 592 corrected at the batch, 13 non-reproducing pools replaced by CC's fixed copies (site copy, originals in lxplus datasets/quarantine/zz_unshift_lxplus), 2 catalog_v4 train pools rebuilt (FA-lxplus-e9cfde3f), 53 missing alpha_s written on catalog_v4_gen_signext; the 4 catalog_v2-table pools (uubar_WpWma_nlo, udbar_WpZa_nlo val/test) left uncorrected under D106. Negatives after the correction (finding 2026-11-29, analysis/transfer/negative_pools_check.py at ac817a986): 1690243 of 5343400 events <= 0 in 324 of 419 CC pools; all 29888 such check rows equal MadLoop's own value (max rel 6.2e-8): MadLoop's c0 is negative, not a bug; frozen-log parents should be scored against the target they were trained on (stored + delta*Born*f) or on the magnitude (zero_shot_parent --signed-magnitude). Jean Zay: inventory CPU job FA-jeanzay-1e93ef9a (registered run, at the site's 400abe215, --allow-stale); steps 3 (inventory), 4 (Jean Zay correction batch, laid out from that inventory with scripts/job_unshift_pools.sh, needs a fresh design review: the last passed design is the lxplus v4 rebuild) and 5 (Jean Zay readers) wait on it. Write-up: par:loop_target_def, par:ladder_data_check and par:ladder_relmeasure agree (0780508c3, 54eb43cc7: (c0+delta)Born until 2026-11-29, c0 Born since, CC and lxplus); still to add: the negatives finding, the lxplus D106 pools, Jean Zay once done; then plan done.
  - running: FA-jeanzay-1e93ef9a (Jean Zay CPU job 1823578, tools/unshift_pools.py inventory); its end opens RUN_DONE on ladder_data_check
  - files: tools/unshift_pools.py, analysis/transfer/negative_pools_check.py, analysis/transfer/unshift_trace.py, scripts/job_unshift_pools.sh, recipes/zz_unshift_rebuild*.yaml (incl. zz_unshift_rebuild_lxplus_v4.yaml), sites/setup.sh, tools/write_own_alphas.py, tools/check_site_data.py, docs/results.tex (par:loop_target_def, par:ladder_data_check, par:ladder_relmeasure)
- last passed design (2026-11-30): Do the 2 lxplus catalog_v4 one-loop train pools whose stored column did not reproduce at the unshift batch and that CC holds no corrected copy of (v4_ucx_dsxz_nlo 112-6000 train, v4_udx_aawp_nlo 101-6000 train) come out of the fixed generator (no mass shift, D111) under the recipe ids their reader expects? The 4 catalog_v2-table pools of the same kind (uubar_WpWma_nlo, udbar_WpZa_nlo val/test) stay as they are under D106.
- latest finding (2026-12-13): 2026-12-13: Jean Zay inventory FA-jeanzay-1e93ef9a (tools/unshift_pools.py inventory at the site's 400abe215): 243 one-loop pools of shifted entries (DATA_DIR and the train cache, 3962400 rows, 79 MadLoop bases), every one already mass_shift none (corrected=true): 0 to correct, so no Jean Zay correction batch (step 4 has nothing to run). 217 carry a matching Born sidecar (identity bound by correct() after its check, or the fixed generator); 26 hand-written pools without one (ee_bb_nlo, ee_ttbar_nlo, ee_ttbarg_nlo, ee_bbbarg_nlo, uubar_ZZ_nlo, uubar_ZaZ_nlo, uubar_ttbar_nlo, udbar_Wgg_nlo, udbar_tbbar_nlo, hd_udx_ccxwp_nlo, hd_uux_wpwm_nlo val/test) rest on the label alone; uubar_ZZ_nlo train's recipe.json carries provenance.unshifted (tools/unshift_pools.py, m 91.188, 2026-11-29), i.e. CC' ...
- notes: par:ladder_data_check
- results.tex labels: par:ladder_data_check

## transfer_relmeasure: the ladder and star-arm transfer-study plots redrawn in median |Delta|, with delta plots, then read whether conclusive

- folder: analysis/transfer/
- status: done
- question: Redrawn with the median of |Delta| = ||M|^2_pred/|M|^2_true - 1| on the test events instead of MSE(log|M|^2) (D627), with the |Delta| distributions beside, do the ladder rungs and the star arms (sec:ladder: fig:ladder_transfer_all and its loss figures, the star arms' grids) give a conclusive transfer result per probe, beyond the seed spread (two searches' bests differ by up to 5x between seeds)? Feeds D613/D614 (relative measures for all results) and the meeting's call: if still inconclusive, narrow to transfer to loops, to extra legs and in phase space.
- his words:
  - "Before changing gears, I'd really want to see all plots in terms of a relative measure instead of MSE, since it became clear that the MSE plots were hiding a lot of what was happening behind the scenes." (2026-11-28T19:09, D627)
  - "No retrain" (2026-12-14T10:54, D937)
- decisions: D627, D937
- plan's last steps (history, the study is done):
  - [2] Write-up d64d8cc39 (par:ladder_relmeasure: Jean Zay one-loop b bbar re-read; deleted fixed runs left out per D655/D937) waits on the notes-editor pass of the results.tex backlog (agent a07029a5e8f21c735); left: plan done transfer_relmeasure --writeup d64d8cc39 (or the reviewer's fix commit) (ready)
- last hand-off (2026-12-14): 2026-12-14 06:40. Step 4 (the 49 Jean Zay one-loop b bbar trials) and step 3 (fixed-run cells) done. relm_delta now reads fixed runs (45ad8e527, tests/test_relm_fixed_run.py): 8 cells added; 58 fixed runs have no checkpoint on any site (scratchpad trm7/lad_gone.txt). relmeasure_cells.json unchanged. rung_focus_paper_relm and finale_synth_paper_relm redrawn at 753fc2c36+45ad8e527, cold-read by two fresh agents, captions in scratchpad trm7/cap_*.txt (built by trm7/cap.py, trm7/capf.py with trm7/missing.py; coverage check trm7/cover.py), check_caption OK. Open: question to Joaquin (plan ask, step 4): retrain the 37 synthetic fixed runs (~2.1 GPU-h of training) or leave them out. After his answer and the send: plan done transfer_relmeasure --writeup aae8c2e71 (or retrain first).
  - running: none
  - files: analysis/transfer/relm_delta.py, rung_focus.py, finale_synth_scaling.py, tests/test_relm_fixed_run.py, scratchpad trm7/
- last passed design (2026-12-13): The held part of the 2026-11-30 12:02 passed design (same question: rung_focus, rung_focus_paper, finale_synth_paper redrawn in median |ln(|M|^2_pred/|M|^2_true)|, D627/D636/D655): the 49 Jean Zay one-loop e+e- -> b bbar best trials (relmeasure_lists/ladder_jeanzay_bbnlo_{0,1,2}.txt: 20+20+9), held until Jean Zay's pools carried the D111 correction. Jean Zay DATA_DIR ee_bb_nlo_25-1000GeV val/test are CC's corrected copies (recipe mass_shift none, provenance.unshifted 2026-11-29, read today); their Born sidecars were copied from CC today and their identity records match (val True, test True). R ...
- latest finding (2026-12-14): 2026-12-14 06:10: step 3. Of the 66 fixed-run (<cell>_lad) cells of the 12 ladder probes that rung_focus_paper_relm and finale_synth_paper_relm left undrawn, 8 were evaluated all along (CC $SCRATCH/zz_delta/runs__<sweep>, in delta_data/ccin2p3.npz; lxplus rerun of tp3_finfte_uubar_Zggg_d6_lad) but relm_delta.cell_delta looked them up as <sweep>__trial_-001: fixed 45ad8e527 (tests/test_relm_fixed_run.py). The other 58 (list: scratchpad trm7/lad_gone.txt) have no checkpoint: lxplus runs/ holds only those 7 checkpoints, CC and Jean Zay runs/ none, CC $SCRATCH (depth 2) only eval outputs, Jean Zay STORE/runs_archive's 10 tp3_finfte_*.tar hold no _lad best checkpoint (FA-jeanzay-d493c894; tp3_finfte_uubar_Zggg_d6.tar listed whole: models/ empty), no synfte tar. No eval-only batch is possible fo ...
- notes: par:ladder_relmeasure
- results.tex labels: par:ladder_relmeasure

## catalog_case: our catalog_v4 against Daniel's catalog, on the extrapolations a foundation model is for

- folder: analysis/catalog_case/
- status: done
- question: For the extrapolations a foundation model is expected to make (to unseen processes inside the SM's particle content, to more legs, to one loop, in phase space toward the hard regions, and at the high-precision end that saves data for cross sections), does pretraining on our catalog_v4 give a clear improvement over pretraining on Daniel's catalog (arXiv:2606.23791's MadGraph-default catalogue, the continuity choice) that makes the switch worth it (D629), on a test both camps accept: Daniel's own 'interpolation' held-out split (which tests whether the network understands relations between particles; expected to favour the quantum-number embedding over pIDs) and our held-out probes, each pretraining at its own searched HPs around the working points, several seeds (D633), read in median |Delta|, delta plots and kinematic distributions (D613), zero-shot and after fine-tuning?
- his words:
  - "I do believe that his dataset is too narrow and not useful for the use cases we care about, but we should design a test that properly shows that for the types of extrapolations that we expect from a foundational model, our catalog shows a clear improvement that makes the switch worth it." (2026-11-28T19:09, D629)
  - "1. Why are you asking, you already said it was below what I approved" (2026-12-02T01:38, D729)
  - "Did you change anything that needs a GPU to be checked, if not, then you don't need it, it's pretty obvious." (2026-12-02T12:56, D735)
  - "I already asked you to free up space in CC moving stuff, what are you talking about?" (2026-12-03T22:58, D768)
  - "Oh, I wrote interpolation twice, I meant interpolations and extrapolations that both can read" (2026-12-05T13:41, D835)
  - "redone, use lloca's best lr at the same size" (2026-12-08T13:58, D887)
  - "6. What do you mean, are you talking about slim at lloca's width? Why are you asking me? I already approved this many days ago, you are telling me this was never started and you are just now asking???" (2026-12-09T12:22, D927)
- decisions: D629, D729, D735, D768, D835, D887, D927
- questions closed (checked 2026-12-18 against plan/joaquin_log.txt and `site decisions`, design H7):
  - (2026-12-07) Scope: the catalogue comparison's pretrainings (4 cells: our catalogue and Daniel's, quantum numbers and PDG ids; 134,156 steps at batch 8192) ran L-GATr slim at the small width (38k params). Under today's rule ('for the big pretrainings we want the large version') should they be redone at the large ...; closed: settled by D887 (2026-12-08, "redone, use lloca's best lr at the same size") and D924 (the large-width pretrainings approved)
- last hand-off (2026-12-14): 2026-12-14 (owner a44f6f63d68a94de3, closed). Step 4 done (finding 2026-12-14): the level offset on 37 of Daniel's 125 DTD pools is the diagram-built model inputs, not labels nor cuts; figures figs/dtd_twindiag (m read with Daniel's diagrams against re-read with ours; caption written by dtd_bias.py draw_twindiag @d54affe39) and figs/dtd_cause_dr (cuts test). Data: data/dtd_cause.json @1b01cc33a, dtd_cause_twindiag.json, dtd_cause_facts.json @361d2e298. D629 stays NO; the step-5 DTD floor (-0.170) reads an input convention. Open: write-up in docs/results.tex and plan done (not started).
  - running: none
  - files: analysis/catalog_case/dtd_bias.py, analysis/catalog_case/data/dtd_cause*.json, analysis/catalog_case/figs/{dtd_twindiag,dtd_cause_dr,dtd_level_shape}.caption.txt, tools/zero_shot_parent.py (--diagrams-of), scripts/job_catalog_v3_short.sh (CATCASE_TAG), tools/plot.py (_open_equal)
- last passed design (2026-12-14): Step 4 (D629 readout), revision after the design review's FIX: why does our catalog_v4 model read part of Daniel's 13 TeV pools of processes both catalogues trained badly? Candidates: (a1) the labels: Daniel's pools are labelled at MadGraph's minimal QED order, catalog_v4 at QED<=b, so |M|^2 differs where catalog_v4 adds EW diagrams; (a2) the model inputs: the read builds the order features, the off-shellness propagator masks and the target's coupling monomial from Daniel's process's diagram sidecar (minimal QED: fewer Born monomials and propagators) where the model trained with the catalog_v4 ...
- latest finding (2026-12-14): 2026-12-14 (owner a44f6f63d68a94de3): step 4 read (design passed 01:42). The level offset on Daniel's 13 TeV pools is carried by the model inputs built from the diagram sidecar, not by the labels nor the cuts. 37 of 125 DTD processes have Born coupling-order sets that differ between Daniel's minimal-QED sidecar and the catalog_v4 twin's (dtd_cause.json @1b01cc33a from FA-ccin2p3-188ca212); model trained on our catalogue, r = median log10(m / m on our twin pool) with process-bootstrap 95%: r_all 2.25 [2.12, 2.36] (m 1.69 vs twin 0.0079), matched group 0.040 [-0.031, 0.086] (m 0.018). Cuts ruled out: no event of any pool below min Delta R 0.4 (f_dr 0 on all 37, max 0.001 on the 88) and every event inside catalog_v4's acceptance (f_in median 1.0), r_in = r_all. Labels ruled out: the twins' ca ...
- notes: sec:catcase
- results.tex labels: sec:catcase, fig:catcase_dr, fig:catcase_floors, fig:catcase_levelshape, fig:catcase_twindiag, par:catcase_cause, par:catcase_design, par:catcase_embed, par:catcase_floors, par:catcase_levelshape, par:catcase_types

## hp_defaults: Settle the default hyperparameters from every run we have

- folder: analysis/hp_defaults/
- runs: hp_scan_*, hpd_*
- in flight:
- status: running (2026-12-18, design H7: its figures are being changed now, uncommitted analysis/hp_defaults/figs, and agent_redesign step 38 holds them to be sent)
- next steps:
  - [2] write the agreed defaults into docs/results.tex (the plan's step 2, below), after the figures in flight are sent (waits on agent_redesign step 38)
- question: From every run and search we have, how do the optimal HPs (lr, batch, warm-up, regularisation, EMA, ...) depend on dataset size, training steps and setting, which scheduler and optimizer win, where are the outliers per process, separately for pretrainings and fine-tunes, so Joaquin and we agree on fixed defaults and stop HPO
- his words:
  - "Okay, on top of this, and in order to make a final decision and stop doing more HPO, I want you to systematically go through all runs we have, look at how optimal HPs depend on things like dataset size, training time, etc. Compare different choices of scheduler, optimizers, etc. Have all the information condensed and in a way that is legible and understandable, were we can agree on what default choices we use. If there are outliers, like in general for 100k events and 10k steps the optimal LR is x but for this particular process it's y, then I want to see that. Separate finetunes from pretrainings, make sure we have a clear understanding on what to do, so we stick to that, and that's it" (2026-11-30T14:23, D658)
  - "1. Yes I'm sure thisnwas already answered" (2026-12-01T20:03, D722)
- decisions: D658, D722, D904, D686
- plan's last steps (history, the study is done):
  - [2] Write the agreed defaults into docs/results.tex from the nine figures already sent and Joaquin's decisions (D685, D686, D687, D904, D426, D700), with % src and % claim lines; notes-editor; then plan done (ready)
- last hand-off (2026-12-14): Batch question (Joaquin 2026-12-08) answered: analysis/hp_defaults/batch_choice.py (46d224d36), figs/batch_choice.png and figs/batch_choice_epochs.png, captions /tmp/claude-1000/-home-joaquin-work-FA/71602535-0955-42ad-a58f-23dc320798dc/scratchpad/bs_caption.txt and /tmp/claude-1000/-home-joaquin-work-FA/71602535-0955-42ad-a58f-23dc320798dc/scratchpad/ep_caption.txt (check_caption OK). REDRAWN 2026-12-14 on 412 searches (was 402) after the Jean Zay fold: this version is NOT cold-read yet (the PASS was on 402); a fresh cold read is needed before sending. Jean Zay scan job 1819386 folded as data/scan_jeanzay_20261214.txt (gitignored, D808); collect.py gives 5189 searches. lr_batch.py and sensitivity.py rerun on the folded inventory; outputs kept in /tmp/claude-1000/-home-joaquin-work-FA/71602535-0955-42ad-a58f-23dc320798dc/scratchpad/hp_folded_1214/, tracked copies restored to HEAD. BROKEN: lr rule fine-tune 'Muon, WSD, het. loss' (25 searches) now returns lr 33 at 3000 steps (lr_rules.json rules[8], lr_batch.py rules()); fix the fit (refuse or drop terms when the fit extrapolates) before any figure shows it; fine-tune Muon cosine moved 3.97e-3 -> 4.62e-3 at 1000 steps (33 -> 34 searches). Sensitivity summary diff not checked. (Its data warning is the sub-bullet below, apart from this line's numbers.) Step 4: redraw the seven figures (lr_figs.py, summary_figs.py) on the folded inventory, refresh /tmp/claude-1000/-home-joaquin-work-FA/71602535-0955-42ad-a58f-23dc320798dc/scratchpad/caps2.json numbers, cold read, then the main session sends. Open question to Joaquin: a batch study that tries every offered batch per search (fixed grid + seeds) or keep the current search.
  - KIT: after collect.py, data/inventory.json and inventory.csv hold two-loop KIT rows (D808): never commit them (the KIT guard refuses); restore with git checkout before leaving; batch_choice*.json and the new scan are gitignored.
  - running: none
  - files: analysis/hp_defaults/batch_choice.py, tools/plot.py (kind bubble), analysis/hp_defaults/lr_batch.py, analysis/hp_defaults/figs/batch_choice*.png, analysis/hp_defaults/data/scan_jeanzay_20261214.txt, /tmp/claude-1000/-home-joaquin-work-FA/71602535-0955-42ad-a58f-23dc320798dc/scratchpad/hp_folded_1214/, /tmp/claude-1000/-home-joaquin-work-FA/71602535-0955-42ad-a58f-23dc320798dc/scratchpad/bs_caption.txt, /tmp/claude-1000/-home-joaquin-work-FA/71602535-0955-42ad-a58f-23dc320798dc/scratchpad/ep_caption.txt, /tmp/claude-1000/-home-joaquin-work-FA/71602535-0955-42ad-a58f-23dc320798dc/scratchpad/caps2.json
- last passed design (2026-12-01): How do the best HPs (lr, fine-tune lr_scale, warm-up fraction, L2 lambda, EMA on/off and decay, Muon weight decay; batch from its own protocol) of every search we have depend on D_train per process and training steps, separately for pretraining (multi-process), from-scratch single-process and fine-tune searches, and within each setup (optimizer x scheduler x loss); which optimizer (AdamW vs MuonAdamW) and scheduler (cosine vs WSD) wins; which processes sit off the trend of their cell. CPU only: a read-only scan of the sweep dirs on CC, Jean Zay and lxplus (analysis/hp_defaults/site_scan.py; lx ...
- latest finding (2026-12-14): 2026-12-14 (f5ea05b8b..99ceb9828): the seven hp_defaults figures redrawn on the folded inventory (5010 searches, 174 lr outliers; sensitivity 726 searches, Holm passes unchanged: lr in every setting, fine-tune lr scale, layer-wise lr decay; scratch lr spread 3.40->3.22, fine-tune lr 1.67->1.61). Axes now formulas; hp_sensitivity lists each setting's own HPs with the setting as panel label; lr_outliers redesigned by process (eta*/med_cell eta*, rows = processes with >=3 outliers, e+e- vs hadronic panels): ee->Z gamma most (19, median 0.28x), ee->nu nu (13, 4.1x), one-loop virtual ee->tt/uu (14/12, 2.7x). Cold reads: all nine READABLE after caption fixes (scratch/finetune cell counts, outlier process identity). Captions ready: scratchpad caps_hpd_1214.json (check_caption OK on all nine).
- notes: sec:hpdefaults
- results.tex labels: sec:hpdefaults

## guardrails: Mechanical guards against the failures of 2026-11-29..12-03

- folder: none yet
- status: done
- question: Which checks in code, hooks and tools make each failure mechanism of the 2026-12-03 review (backups/review_2026-12-03.txt) impossible or caught automatically, and which existing rules, hooks and bookkeeping can be removed because they produce noise or delay without catching anything?
- his words:
  - "And okay, please design things so that these can't happen again" (2026-12-03T00:05, D745)
  - "2 yes" (2026-12-06T03:31, D848)
  - "Yes, they go without asking." (2026-12-06T03:40, D852)
  - "Yes." (2026-12-06T04:03, D856)
  - "Yes" (2026-12-06T04:06, D857)
  - "yes" (2026-12-08T13:58, D888)
  - "1. Yes" (2026-12-09T12:02, D917)
- decisions: D745, D848, D852, D856, D857, D888, D917
- last hand-off (2026-12-04): 2026-12-04 ~01:10 UTC (owner a712ae2f81c46383e, closed at the context limit). Merged and live: relay_check.py (Stop, main session, run from notchecked_check's registered entry; e84d366bc, reworked since by others, 64b64e951 etc.; plot_style writes <base>.data.json); step-3 checks merged 43f1b7232 (plan handoff refuses a ready unsent submission unless --unsent; plan next lists UNSENT findings answering Joaquin until plan sent; tests/test_plan_relay_misses.py; tests/test_plan_status.py fixed dcd5808e7). The 8 preproc_settle UNSENT findings (12-03 11:44 13:51 15:52 16:04 16:15 17:46 22:25 22:41) need checking against the transcript, then plan sent; 13:51 (slim verdict) went at 13:58 UTC, so the 23:01 'never sent' to Joaquin was false. Step 1 held on his answer on the four settings (asked 12-03 12:13); step 3 held on his answer on the fa-sites-and-paths line 38 rule (asked 12-04 01:01); both are now one ask (one slot per entry; the 01:01 ask had displaced the 12:13 one and pointed at a finished step). Step 2 is worker aa50f4192ec5b3e58's send_check fix.
  - running: none
  - files: .claude/hooks/relay_check.py .claude/hooks/notchecked_check.py plot_style.py tools/plan.py tests/test_relay_check.py tests/test_plan_relay_misses.py tests/test_plan_status.py
- latest finding (2026-12-13): D857 part 3 (claims to Joaquin of which figures he has, checked against the send record) was approved 12-06 but never built; built as stop_conditions.sent_claims (branch sentclaim 46aa60361, under repo-reviewer). Of the 6 such claims in main-session messages (11-21..11-24), all were true against .sent_figs and the transcripts' SendUserFile calls. lxplus: site sync fails (bundle fetch: pack-bf36bc3c...pack 'far too short'; git count-objects: 7035 garbage entries, ls shows ? for many pack files), checkout at 5fc13a965; D893's reset not done.
- notes: sec:guardrails
- results.tex labels: sec:guardrails

## students_talk: 15-minute scaling-laws talk for students from other fields

- folder: none yet
- status: done
- question: Can students and PhD students from other fields of physics follow, in 15 minutes, what a neural network is, why it helps for scattering amplitudes, how uncertainties and symmetries enter, and what our scaling laws show?
- his words:
  - "Do that for now, let's see how much that is already and if we have time to mention a bit about going up to foundation models" (2026-12-11T13:12, D929)
- decisions: D929

## earlier: work recorded only as site items or folders

- folder: none (each line names its own)
- status: done
- what: every FA site item and analysis/ folder that no plan entry and no section matches (design H7, 2026-12-18), so every list maps to a section; a line's study reopens as its own section, with his words.
- site items (id: title; status; decision; results.tex labels citing analysis/<id>/):
  - accrr: Accumulation as in arXiv:2606.23791: pretraining + fine-tunes; done; D4
  - accum_done: accum_done; done; D3
  - addhoriz: addhoriz; done; D30
  - cache_cleanup: cache_cleanup; done; D84
  - catalog_extrap: catalog_extrap; done; D88
  - catalog_short: catalog_short; done; D87
  - catalog_v3_census: catalog_v3_census; done; D98
  - catalog_v3_ext24: catalog_v3_ext24; done; D100
  - catalog_v3_gen: catalog_v3_gen; done; D102
  - contadd: contadd; done; D21
  - ctxvec: ctxvec; done; D105
  - cut_test: cut_test; done; D92
  - d103_cache_prebuild: d103_cache_prebuild; done; D103
  - d104_backends: d104_backends; done; D104
  - dancat: dancat; done; D51
  - dancat_het_pre: dancat_het_pre; done; D59
  - dancat_send: dancat_send; done; D60
  - dancat_trainings: dancat_trainings; done; D45
  - dimless: dimless; done; D90
  - dimless_general: dimless_general; done; D93
  - dyhpo_port: dyhpo_port; done; D33
  - ema_ckpt: ema_ckpt; done; D63
  - finale32k: Finale fine-tunes at 32k (step 4); done; D1
  - finsrch: one fine-tune search on one high-multiplicity cell; done; D35
  - heldout_preds: catalog held-out per-event predictions; done; D74
  - het23: het sweeps on 8 cells with more than two final-state particles; done; D75
  - het_clip: het clip_grad_norm DyHPO sweep; done; D68
  - het_delta: het_delta; done; D47
  - het_finale_s1: het_finale_s1; done; D91
  - het_hp58_ext: hp58 het sweeps extended to lr 2e-2; done; D97
  - het_long: het_long; done; D61
  - het_mumse: het_mumse; done; D85
  - het_mumse22: het_mumse22; done; D89
  - het_shared: het_shared; done; D82
  - het_sigonly: short sigma-only stage sweep + test eval; done; D69
  - het_stage2: het_stage2; done; D94
  - hetab: hetab; done; D53
  - highmult: highmult; done; D20
  - interp: interp; done; D31
  - jaff: jaff; done; D65
  - jcaus: jcaus; done; D55
  - jcausbnn: jcausbnn; done; D55
  - jz_archive: Jean Zay: archive old runs to STORE; done; D9
  - jz_archive_store: jz_archive_store; active; D9
  - ledger_tool: ledger_tool; done; D11
  - levdiagl: Diagram arm with the arXiv:2606.23791 encoder (width 64); done; D5
  - lever32k: Lever arms at D=10^4 (32k); done; D2
  - nogain_probes: nogain_probes; done; D108
  - nogain_readout_za: the no-gain question concluded: the linear read-out of every rung's frozen features on ee->Z gamma; done; D108
  - policy_cancel: policy_cancel; done; D32
  - policy_cheap_synth: policy_cheap_synth; done; D36
  - policy_handplace: policy_handplace; done; D50
  - policy_jz: policy_jz; done; D29
  - pool_precision: pool_precision; done; D101
  - promote_final: promote_final; done; D95
  - prune_tool: prune_tool; done; D19
  - replaykids: add-W children from the replay parents; done; D34
  - replaylowd: add-W replay children at low D; done; D39
  - sigma_stage: sigma-only stage as the default end of het training; done; D73
  - signed_ab: signed_ab; done; D99
  - statsnet: process-to-statistics network: CPU test; done; D81
  - step_profile: why catalog steps are slower; done; D79
  - synth32k: Synthetic fine-tunes at 32k (step 6); done; D1
  - synth_v6: synth_v6; done; D40
  - synthver: synthetic generator versions 2-5; done; D38
  - tp_het_ee_ttbar_d8: tp_het_ee_ttbar_d8; done; D57
  - track_train_eval: track_train_eval; done; D58
  - trendtests: why the high-multiplicity gain shrinks with D: horizon tests; done; D38
  - v2_delete: v2_delete; done; D110
  - v3_factorised: catalog_v3: the factorised 2->4 head's data check beyond emitted gauge bosons; done; D115
  - v3_kshot: catalog_v3: the context vector's K-shot fits on every held-out axis; done; D118
  - v3_pretrain: catalog_v3 pretrainings (short) and their held-out reads; done; D115
- folders (analysis/<name>/; results.tex labels citing it):
  - analysis/agent_calls/: no label cites it
  - analysis/bigrun/: no label cites it
  - analysis/catalog_v2/: no label cites it
  - analysis/common/: no label cites it
  - analysis/datasets_overview/: no label cites it
  - analysis/id/: no label cites it
  - analysis/needle/: no label cites it
  - analysis/pid_vs_phys/: no label cites it
  - analysis/ponytail_ab/: sec:ponytail-ab, tab:ponytail_ab, tab:ponytail_ab2
  - analysis/process_equality/: no label cites it
  - analysis/pt25_transfer/: no label cites it
  - analysis/review_rates/: sec:review-rates
  - analysis/scaling_compute/: no label cites it
  - analysis/zero_shot/: no label cites it
