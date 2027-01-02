> Guidance for autonomous coding agents
> Read this before writing, editing, or executing anything in this repo.

# Relevant commands

* The project uses `uv` for management of virtual environments. This means:
  * To install packages, use `uv add <package-name>`.
  * To run Python scripts, use `uv run <script-name>.py`.
  * To run other commands related to Python, prefix them with `uv run `, e.g., `uv run <command>`.
* The project uses `pytest` for testing. To run tests, use `uv run pytest tests/`.
* The project uses `ruff` for linting and formatting:
    * To format code, use `uv run ruff format .`.
    * To lint code, use `uv run ruff check . --fix`.
* The `.env` (see `.env.example`) sets every path once and is never switched between datasets: the CGPS1 and CGPS10
    variables carry the prefix `CGPS1_`/`CGPS10_` (`<dataset>_IMAGE_FOLDER`, `_IMAGE_PATTERN`, `_SEGMENTATION_FOLDER`,
    `_SEGMENTATION_PATTERN`, `_META_DATA_FILE`, `CGPS10_ES_SEGMENTATION_FOLDER`), the CFA-2 ones `CFA_`, and
    `TRANSLATION_DATA_FILE` and `COMPARISON_DATA_FILE` are shared. The unprefixed `IMAGE_FOLDER`/`SEGMENTATION_FOLDER`
    are only for other datasets (e.g. ImageCAS). A script that runs on one dataset finds its scans with
    `dataset_inputs(dataset, data)` of `LVM_thickness/pipeline.py` and its metadata with `load_metadata_file(dataset)` of
    `measurements/BSA.py` (the unprefixed `META_DATA_FILE`/`ES_SEGMENTATION_FOLDER` are only a fallback for old .env
    files). Check a .env on the server with `uv run pytest tests/test_env_metadata.py -v -rs`.
* The project uses `invoke` for task management. To see available tasks, use `uv run invoke --list` or refer to the
    `tasks.py` file.
* The valve open/closed classifier side project is trained and tested with GloViTa (a separate clone) through
    `uv run side_project/valve_planes/valve.py <command>` (`check`, `smoke`, `train`, `logs`, `runs`, `test`,
    `errors`, `plots`, `review`, `oof`, `attention`, `classify`). Against overfitting, `train` takes `--label-smoothing`,
    `--drop-path`, `--weight-decay`, `--undecay-norm`, `--layer-decay` and `--freeze-blocks` (the last two applied
    by `train_glovita.py`; all default to off in `valve_config.yaml`). `oof <valve>` lets every fold's best model
    predict its own validation patients and tabulates errors and loss per phase group (CGPS ED/ES, CFA-2 by offset
    from the patient's ED/ES via `df/cfa/patient_curves.csv`) in `results/runs/<valve>/<run>/oof/`.
    `attention <valve>` (after `oof`; or `--scans <ids>`) checks where the model looks with attribution maps made by
    `valve_attention.py` in GloViTa's Python. The maps are occlusion sensitivity, attention rollout and
    gradient-weighted attention, each from the scan's out-of-fold model. It writes per-scan overlays on the en-face
    and long-axis planes, the mean map per class and the attribution share at the valve (`attention_summary.csv`;
    `--nifti` for 3D Slicer; `--replot` only redraws the figures from the saved maps) to
    `results/runs/<valve>/<run>/attention/`. `classify --images <ct folder> --segmentations <seg folder>
    --run <name> --workers 8` classifies both valves of a new unlabelled dataset in parallel (defaults: `IMAGE_FOLDER`,
    `SEGMENTATION_FOLDER`, `IMAGE_PATTERN`, `SEGMENTATION_PATTERN` in `.env`) and writes
    `side_project/valve_planes/results/classify/<run>/<run>.csv` with an open/closed column per valve (planes and crops
    stay in `<VALVE_DATA_DIR>/classify/<run>/`; all tables and plots of the side project, also of `test`, `plots` and
    `review`, go to `side_project/valve_planes/results/`, or `VALVE_RESULTS_DIR`). `review` lists the labelled scans where the model disagrees with `labels.csv`; relabel
    them with `uv run side_project/valve_planes/label_valves.py <planes folder> --only <ids file>`. Settings are in `side_project/valve_planes/valve_config.yaml`, paths in `.env`
    (`VALVE_DATA_DIR`, `GLOVITA_DIR`, optional `VALVE_PLANES_DIR`). See `side_project/valve_planes/REMOTE_TRAINING.md`.
    `classify --pipeline CGPS1` (or `CGPS10`) classifies exactly the linked scans the LVM thickness pipeline measured: the ids in `df/CGPS1_CGPS10_links.csv` (after `clean_links.py`), each from the image and segmentation in its `output/<dataset>_0mm/<id>/done.json`, as run `<dataset>_linked` (skipped links with the reason in `skipped.csv`; the CSV also has the segmentation of every scan).
    Links whose scans are not in diastasis (mitral open, aortic closed) are reviewed by hand after both linked runs:
    `uv run side_project/valve_planes/diastasis_review.py select --n-check 50` writes per dataset the ids to label (every
    scan not classified as diastasis, `failed` included, plus a blind random sample of diastasis scans as a check) to
    `side_project/valve_planes/results/diastasis_review/` and prints the `label_valves.py --only ... --labels-path ...`
    commands (own labels file, not the training `labels.csv`); then `diastasis_review.py collect` keeps a scan when the
    classifier or the manual label says diastasis, removes a scan without valve planes (which `label_valves.py` cannot
    show), removes the whole link when either scan is removed or not classified, lists any scan still pending, and writes `df/CGPS1_CGPS10_links_diastasis.csv` (decision and reason per link),
    `df/CGPS1_CGPS10_links_non_diastasis.csv` (links to remove) and the classifier's accuracy on the check sample.
    They are removed with `uv run comparative_analysis/clean_links.py --exclude df/CGPS1_CGPS10_links_non_diastasis.csv
    --dry-run` (then without `--dry-run`), like the unfinished links: out of the links table, into
    `CGPS1_CGPS10_links_removed.csv` with the reason, and both output folders deleted.
    `classify --env-prefix CFA` reads `CFA_IMAGE_FOLDER`, `CFA_IMAGE_PATTERN`, `CFA_SEGMENTATION_FOLDER` and
    `CFA_SEGMENTATION_PATTERN` from `.env` instead (see `.env.example`) and names the run `CFA`. `--scans <ids or file>` classifies only those scans, or all phases of a patient id (e.g. `--scans CFA-2_0012,CFA-2_0040`), in a run named `<run>_scans` unless `--run` is given (then
    `valve_cycle.py --run CFA_scans --patient <id>`). The valves over the
    cardiac cycle of the multiphase CFA-2 scans: `uv run side_project/valve_planes/valve.py classify --env-prefix CFA`
    (`--limit 60` = 3 patients), then `uv run side_project/valve_planes/valve_cycle.py --n 5` plots per patient the LV
    and LA volume over the R-R interval (from `cfa/volume_curves.py`) above a strip with the open/closed state of both valves, and
    a filmstrip of the valve-plane images (en face and long axis A) of every phase with the classification (from
    `<VALVE_DATA_DIR>/classify/CFA/valve_planes/`; `--no-filmstrip` to skip), and
    writes `cycle_phases.csv` and `cycle_summary.csv` (valve states per patient, e.g. phases with both valves open) to
    `side_project/valve_planes/results/classify/CFA/cycle/`. The image noise per phase (SD of HU in the eroded LV and LA
    blood pool, to check whether ECG dose modulation makes the systolic phases noisier; with the high-res best phase
    for comparison) is measured with `uv run side_project/valve_planes/phase_noise.py --n 10 --workers 8` (reads the
    `CFA_*` variables) and saved with a plot in `side_project/valve_planes/results/cfa_noise/`. Whether the classifier
    follows the size of the heart instead of the valve (shortcut learning) is tested with
    `uv run side_project/valve_planes/valve_shortcut.py` (after `valve_cycle.py`): every phase gets the window ejection
    (ED+10% to ES-5%), filling (ES+10% to ED-5%) or transition from the LV volume curve, the accuracy against the
    expected state per window is computed, and the per-patient correlation and slope of P(open) on the relative LV
    volume within a window (shortcut: aortic negative, mitral positive) with patient-bootstrap CIs; saved in
    `side_project/valve_planes/results/classify/CFA/shortcut/`. CFA-2 phases are added to the training data with
    `uv run side_project/valve_planes/add_cfa_scans.py --n 30 --workers 8` (`--dry-run` first): it draws patients with a
    volume curve (not in the classify run `CFA`, which stays for evaluation, nor already added), takes the grid phases
    at ED, ED+5, ED+10, ED-10, ES-5, ES, ES+5 and ES+10, appends them under new blinded ids to `blinded_key.csv`
    (phase `CFA_<pct>`), links them into `<VALVE_DATA_DIR>/blinded/`, makes their valve planes in the planes folder and
    writes the ids to `side_project/valve_planes/results/cfa_labelling/cfa_to_label.txt` for `label_valves.py --only`;
    then export the crops (the patient-level split is redrawn) and retrain.
* The LVM thickness pipeline runs the CGPS1 and CGPS10 scans of the linked subjects with
    `uv run LVM_thickness/main_pipeline.py --workers 8 --dry-run` (then without `--dry-run`): it reads
    `COMPARISON_DATA_FILE`, keeps the rows with `Link found (yes/no)` = yes and ED at both visits
    (as `comparative_analysis/compare.py`), finds each linked scan by its `Baseline NIFTI file` / `Follow-up NIFTI file`
    name with the `CGPS1_*` and `CGPS10_*` image and segmentation variables in `.env` (see `.env.example`), runs both
    datasets in one worker pool into `output/CGPS1_<mm>mm/<id>/` and `output/CGPS10_<mm>mm/<id>/` (one batch summary
    in each) and writes `df/CGPS1_CGPS10_links.csv` with the scan names and the status of every scan (`done`,
    `not_done`, `missing_input`). `--dataset CGPS1` or `CGPS10` runs one of them; any other `--dataset <name>` runs
    every id with one image and one segmentation in `IMAGE_FOLDER`/`SEGMENTATION_FOLDER` (e.g. ImageCAS) into
    `output/<name>_<mm>mm/`. `done.json` records the image and segmentation, so an output made from another series is
    rerun, and `main_statistics_df.py` measures the recorded segmentation. `uv run measurements/main_statistics_df.py
    --dataset <name>` updates the existing statistics tables: it measures only the finished patients missing from them,
    those whose `done.json` is newer than the tables and those without an ESV whose ES segmentation now exists, keeps
    the rest and drops patients no longer finished; `--overwrite` measures every patient again. For CGPS1 and CGPS10
    it takes sex and age from `TRANSLATION_DATA_FILE` and height and weight from the dataset's own
    `CGPS1_META_DATA_FILE` / `CGPS10_META_DATA_FILE` (else `META_DATA_FILE`), the CGPS10 ES segmentations from
    `CGPS10_ES_SEGMENTATION_FOLDER` (else `ES_SEGMENTATION_FOLDER`) and a segmentation `done.json` does not record
    from the `<dataset>_SEGMENTATION_*` variables; it stops before
    measuring when the metadata file has no scans of the dataset or no patient is in the translation table, and
    prints how many patients have each demographic value and an ES segmentation. After the run,
    `uv run comparative_analysis/clean_links.py --dry-run` (then without `--dry-run`) keeps only the links whose CGPS1
    and CGPS10 scans are both done (status checked again in the run folders), saves the removed links with the reason
    in `df/CGPS1_CGPS10_links_removed.csv` and the table before cleaning in
    `df/CGPS1_CGPS10_links_before_clean_<date_time>.csv`, deletes the output folders of removed links and folders in no
    link from `output/<dataset>_<mm>mm/`, prints every deleted folder and written file, and compares the number of
    patient folders of the two datasets; if they differ it lists the cause (ids linked more than once, folders in no
    kept link, kept links without a finished folder). Scans of low CT quality (`preprocessing/ct_quality_checks.py` and
    `preprocessing/analyse_ct_quality.py --dataset <CGPS1|CGPS10>`, optionally `--k-only`) are removed by link: after
    both datasets are analysed, `uv run preprocessing/ct_quality_links.py` (same `--k-only`) writes the links with an
    excluded scan at either examination, with the reason, to `df/CGPS1_CGPS10_links_ct_quality.csv`, which
    `uv run comparative_analysis/clean_links.py --exclude df/CGPS1_CGPS10_links_ct_quality.csv --dry-run` (then without
    `--dry-run`) removes like the non-diastasis links.
* Who the linked CGPS1 and CGPS10 subjects are (the links in `df/CGPS1_CGPS10_links.csv`, after `clean_links.py` the
    subjects in the output folders) is described with `uv run initial_data_investigation/demographics_analysis.py`: sex
    and age (translation table), height, weight, BMI and BSA (`CGPS1_META_DATA_FILE`, `CGPS10_META_DATA_FILE`; most
    CGPS1 subjects have no height or weight, nothing is imputed) per dataset, for all, men and women, with the number
    missing in the table and every figure, and the years between the examinations; the number of links per sex change (e.g. women to men) is printed.
    Saved in `reports/figures/statistical_analysis/demographics/` (`table1.csv`, `missing.png`, `distributions.png`,
    `age_pyramid.png`).
* Repeated measures statistics between CGPS1 (baseline) and CGPS10 (follow-up) live in `repeated_measures/`. The
    spaghetti plot (women and men side by side in one figure, `spaghetti_<measurement>.png`) is made with
    `uv run repeated_measures/spaghetti_plot.py --measurement lvm_g`; it needs
    `df/CGPS1_CGPS10_links.csv` (from `comparative_analysis/compare.py`, which also adds the point in the R-R interval
    of each scan from the series descriptions in `COMPARISON_DATA_FILE`; a paired t-test of the two
    R-R percentages is run with `uv run repeated_measures/rr_ttest.py`, saved in
    `df/repeated_measures/rr_ttest.csv`) and each dataset's
    `output/<dataset>_<mm>mm/statistics/statistics_patient_summary.csv` (from `main_statistics_df.py`). The lines are
    coloured by `df/repeated_measures/CGPS10_LVH.csv` (with the mean and 95% CI of each LVH class on top), made with `uv run LVH/lvh_classifier.py
    --threshold-men 115 --threshold-women 95` (LVH when the CGPS10 LV mass index `LVMI`, `lvm_g / bsa_m2` in
    g/m², which `main_statistics_df.py` adds to the patient summary, is above the threshold of the patient's sex;
    defaults from ASE/EACVI 2015; CGPS10, as only its metadata has the BSA, so every script groups the subjects by
    the class of their CGPS10 scan). It also writes the number of patients per sex with and without LVH and without a
    class (`CGPS10_LVH_counts.csv`) and the histogram of the LVMI of women and men with the thresholds and these
    numbers (`reports/figures/LVH/CGPS10_LVH_histogram.png`). The change
    (CGPS10 - CGPS1) of every patient summary feature is computed with `uv run repeated_measures/deltas.py`, saved
    in `df/repeated_measures/deltas.csv` (together with the CGPS1 and CGPS10 values). The correlation matrices of the
    CGPS1 values, the CGPS10 values and the deltas of the linked subjects are made in one run in R with
    `Rscript repeated_measures/correlation_matrix.R pearson` (or `spearman`; needs the R package `corrplot`). The change of LV
    mass, MadWT and LV blood pool volume is plotted against age, BSA (CGPS10) and the CGPS1 sphericity, maximum, median
    (`lvm_median_thickness_mm` of the patient summary) and MadWT thickness (two blocks of 3 x 3 scatter plots, points by
    sex, Pearson r starred when Holm-adjusted p < 0.05; ΔMadWT against its own baseline left out) with
    `uv run repeated_measures/scatter_correlation_matrix.py` (after `deltas.py`), saved as `scatter_correlation.png` in
    `reports/figures/repeated_measures/` and `.csv` (r, p, Holm p and n per panel) in `df/repeated_measures/`. The
    bullseye plots of the change in median wall thickness (%) per AHA segment (1x4: women and men with LVH, then
    without LVH; apex greyed out) are made with `uv run repeated_measures/bullseye/bullseye_segment_delta.py`; it needs the links table,
    `CGPS10_LVH.csv` and each dataset's `output/<dataset>_0mm/statistics/statistics_thickness_per_segment.csv` and
    `statistics_patient_summary.csv`. The wall thickness itself per AHA segment, one value per segment (the mean over the
    subjects of the segment's average thickness; `--statistic median_thickness` or `max_thickness`), is drawn as a 2 x 2
    grid of bullseyes at page width (women and men, at CGPS1 and CGPS10; one colour scale per sex, thicker is redder) with `uv run repeated_measures/bullseye/bullseye_thickness.py`, from
    the linked subjects with the segment at both examinations; saved as `bullseye_thickness_<statistic>.png` in
    `reports/figures/repeated_measures/` and `.csv` (n, mean, SD) in `df/repeated_measures/`. The change per subject on the mesh itself is made in three steps in
    `repeated_measures/bullseye/`, which share `--n 20 --seed 0` (the same random subjects), `--subjects`, `--all` and
    `--workers`: `uv run repeated_measures/bullseye/mesh_delta.py --all --workers 8` registers CGPS10 rigidly onto
    CGPS1 with ICP, moves the CGPS10 thickness to every CGPS1 endocardial vertex along a straight line through the wall
    (the vertex normal averaged over its neighbours, as the pipeline's thickness vectors, followed inwards and outwards
    up to `--max-distance-mm` to the nearest crossing of the CGPS10 endocardium facing the same way) and saves each subject's
    difference mesh and the registration QC in `output/CGPS1_CGPS10_mesh_delta_0mm/` (needs the links table and both
    datasets' `output/<dataset>_0mm/<id>/` pipeline folders). With `--match deformable` (and `--stiffness-mm 4`)
    mesh_delta.py instead matches anatomically corresponding points when the two walls differ in length or shape: it
    reuses the rigid ICP of the normal_line run, deforms CGPS10 onto CGPS1 with a multichannel demons registration of
    the signed distance maps of the LV cavity, left atrium and aorta (not the myocardium) and starts each line search
    from the deformed vertex; results and the deformation QC (LV cavity Dice before and after, deformation size,
    smallest Jacobian) go to `output/CGPS1_CGPS10_mesh_delta_deformable_0mm/`. It needs `CGPS1_SEGMENTATION_FOLDER`,
    `CGPS1_SEGMENTATION_PATTERN`, `CGPS10_SEGMENTATION_FOLDER` and `CGPS10_SEGMENTATION_PATTERN` in `.env` (see
    `.env.example`). `bullseye_mesh_delta.py`, `bullseye_smooth_delta.py`, `bullseye_group_mean.py`,
    `compare_segment_methods.py`, `diagnose_segment_bias.py`, `match_distance.py`, `check_min_thickness.py`,
    `myocardium_length.py` and `slicer_overlay.py` take the same `--match deformable` to read that run; their figures
    and tables get the suffix `_deformable`. `uv run repeated_measures/bullseye/bullseye_mesh_delta.py`
    projects the raw relative change of the difference meshes, 100 * (CGPS10 - CGPS1) / CGPS1 in %, into the CGPS1
    bullseye and plots it (vertices thinner than `MIN_THICKNESS_MM` at either examination have no value;
    `--keep-nifti` keeps the projection's NIfTI images); `uv run repeated_measures/bullseye/bullseye_smooth_delta.py
    --fwhm-mm 0 5 10 15` smooths the thickness on the mesh with a Gaussian (heat kernel along the wall), takes the
    relative change of the smoothed thicknesses and plots one figure per FWHM plus a side-by-side comparison. How many
    vertices each candidate `MIN_THICKNESS_MM` leaves out per AHA segment, and how the relative change spreads on thin
    walls, is checked with `uv run repeated_measures/bullseye/check_min_thickness.py --workers 8` (after
    `mesh_delta.py`; summary and figure `min_thickness_check` in `reports/figures/repeated_measures/bullseye`). Without registration, `uv run repeated_measures/bullseye/bullseye_quarter_distribution.py --n 20` projects
    each scan's thickness into its own bullseye, splits every AHA segment into four quarters (radius half x angle half)
    and plots per subject the change of the percentiles P10-P90 and the Wasserstein distance per quarter (64 cells;
    table in `output/CGPS1_CGPS10_quarters_0mm/quarter_distribution.csv`). The bias between the mesh and segment
    methods is diagnosed per segment (a third, registration-free method from the quarter points; correlation of the
    difference with the size of the change, the unmatched share and the segment's share of the wall) with
    `uv run repeated_measures/bullseye/diagnose_segment_bias.py --workers 8` (after `compare_segment_methods.py`,
    `bullseye_quarter_distribution.py --all` and, optionally, `match_distance.py`). The group maps (mean and median per
    cell over the subjects of women and men with and without LVH; cells with data in less than `--coverage` of a group
    are grey) of the smoothed mesh change (mean of the subjects' % changes) and of a quarter percentile change (mm) are
    made with
    `uv run repeated_measures/bullseye/bullseye_group_mean.py --fwhm-mm 10 --coverage 0.5 --percentile 50 --workers 8`
    (after `bullseye_smooth_delta.py --all --fwhm-mm 10` and `bullseye_quarter_distribution.py --all`; needs
    `CGPS10_LVH.csv` and the patient summaries). How far the CGPS1 vertices had to reach along their line to the CGPS10
    endocardium per AHA segment (share above a threshold and share unmatched, over the subjects processed so far) is
    summarised with `uv run repeated_measures/bullseye/match_distance.py --threshold-mm 3`. Whether CGPS1 and CGPS10
    cover the same length of the myocardium is checked with
    `uv run repeated_measures/bullseye/myocardium_length.py --workers 8`: it measures per scan, along the pipeline's
    long axis (lv17.nii.gz and lv17_transform.txt), the apex tip to the basal end of the bullseye, to the top of the
    myocardium and the part above the basal end, and per subject the change, the R-R phase change and (after
    `bullseye_smooth_delta.py --all --fwhm-mm 10`) the mean thickness change at the rim of the map (`--rim 0.9`);
    tables `myocardium_length*.csv` (per subject, per group with paired t-test, correlations) in `df/repeated_measures/`
    and figure `myocardium_length.png` in `reports/figures/repeated_measures/bullseye`. The mesh change is checked
    against the registration-free segment method (change of each scan's own segment medians; Bland-Altman, correlation
    and mean difference per segment) with `uv run repeated_measures/bullseye/compare_segment_methods.py`. To look at the
    registration in 3D Slicer, `uv run repeated_measures/bullseye/slicer_overlay.py --subjects <CGPS1 ids>` writes each
    subject's CGPS1 surfaces and the CGPS10 surfaces moved by ICP (myocardium, and endocardium with the thickness), the ICP
    as an ITK transform for the CGPS10 CT and a `load_in_slicer.py` to run in Slicer's Python console, to the subject's
    `slicer/` folder in `output/CGPS1_CGPS10_mesh_delta_0mm/` (after `mesh_delta.py`). With `--match deformable`
    (after `mesh_delta.py --match deformable`; needs the `CGPS1_`/`CGPS10_SEGMENTATION_*` variables) it computes each
    subject's deformation again and also writes the CGPS10 surfaces after the ICP and the deformation (orange in Slicer)
    and the deformation as an ITK displacement field, `CGPS10_deformation.h5`, under which the loader puts the ICP
    transform so a CGPS10 CT is deformed too, to the subject's `slicer/` folder in
    `output/CGPS1_CGPS10_mesh_delta_deformable_0mm/`. A linear mixed model, `value ~ time * LVH * sex + age_c + (1 | subject)`, of one
    patient summary measurement is fitted in R (package `nlme`) with
    `Rscript repeated_measures/LMM.R --measurement lvm_average_thickness_mm` (add `--dropouts` to also use the CGPS1
    subjects without follow-up; needs only `nlme`, which comes with R); it prints and saves the change per LVH class and sex, the LVH and sex interactions and an
    ANCOVA (`CGPS10 ~ CGPS1 + LVH * sex + age_c`) as sensitivity analysis in `df/repeated_measures/LMM_<measurement>_*.csv`.
* The multiphase CFA-2 scans (20 phases 0-95% of the R-R interval plus the scanner's high-res best phase, in `CFA_DIR`
    in `.env`, default `/storage/DTU-CFA-2_v2`) live in `cfa/`. `uv run cfa/volume_curves.py --workers 8` measures the
    chamber volumes of every phase from the TotalSegmentator heartchambers_highres segmentations and saves
    `df/cfa/volume_curves.csv` (one row per scan) and `df/cfa/patient_curves.csv` (EDV/ESV as max/min LV volume, their
    phases, the EF and the best phase's high-res and interpolated grid LV volume). The point in the R-R interval and the
    heart rate of scans are read from the series descriptions in a metadata file with `uv run cfa/scan_phases.py`
    (default: the CGPS10 ED and ES file lists with `CGPS10_META_DATA_FILE`; other scans with `--metadata <csv>
    --folder NAME=<nifti folder>` or `--filelist NAME=<txt>`), saved in `df/cfa/scan_phases.csv`. Our own conversion of
    the CGPS10 proxy EF (best phase to ES at ~35% R-R) to the true EF is fitted on CFA-2 with
    `uv run cfa/ef_calibration.py` (after `volume_curves.py`; optional `--min-ef 50`). The CGPS10 ES scans are timed
    in ms and follow each patient's systole, so by default (`--es-timing own --es-jitter 5`) the ES volume is taken at
    each CFA-2 patient's own end-systole shifted by -5/0/+5%; `--es-timing percent` instead uses the CGPS10 ES phase
    distribution from `scan_phases.py`, unrelated to the patient. It compares the paper's formula with refitted
    linear, linear + ES phase and EDV/ESV models (`volumes`, and `volumes_plus` with the EDV also from the best
    phase's % R-R and LV myocardium volume, both measurable in CGPS10, and the measured ES volume as ESV) by grouped cross-validation and saves `performance.csv`,
    `coefficients.csv` (bootstrap CI), `predictions.csv`, `diagnostics.csv` (unfitted proxy vs true per ES step) and
    `ef_calibration.png` in `df/cfa/ef_calibration_<timing>/`, plus `low_ef.csv` for the low-EF exclusion
    (sensitivity/specificity of each model and of cutoffs on the proxy EF for a true EF below `--ef-threshold`,
    default 50). The `volumes_plus` model (EDV from the best phase LV volume, its % R-R and the LV myocardium volume; ESV as measured)
    is applied to CGPS10 with `uv run cfa/apply_ef_calibration.py` (after `ef_calibration.py` and
    `main_statistics_df.py --dataset CGPS10`; the ED % R-R from `scan_phases.py` and/or `df/CGPS1_CGPS10_links.csv`): subjects with a corrected EF below the cutoff (50 minus `--segmentation-bias`,
    the TotalSegmentator underestimation of the EF, default 9.13, which gives 40.87; `--segmentation-bias 0` for 50; `--cutoff` to override) are flagged as low EF, saved in
    `df/cfa/CGPS10_ef/` (`ef.csv`, `summary.csv`, `no_ef.csv` with the subjects without a valid EF and why (no ES scan,
    negative corrected EF, which is handled like a missing ES scan and not flagged, or a missing input), and `ef_cutoff.png`: histogram of the corrected EF with
    the cutoff and the 50% threshold, the flagged subjects highlighted). It also writes `df/CGPS1_CGPS10_links_low_ef.csv`, the links of the
    flagged subjects with the reason, which `uv run comparative_analysis/clean_links.py --exclude df/CGPS1_CGPS10_links_low_ef.csv
    --dry-run` (then without `--dry-run`) removes like the non-diastasis links. The low-EF and normal-EF groups are compared with
    `uv run cfa/low_ef_groups.py` (after `apply_ef_calibration.py`): per measurement of the patient summary (age, BSA, EF,
    average and maximum thickness, MadWT, SLR, LV myocardium volume, mass and mass index, LV volumes, sphericity) the mean ± SD
    and median [IQR] per group, the difference with 95% CI, Cohen's d and Welch and Mann-Whitney p-values (Holm-adjusted),
    overall and per sex, saved as `group_comparison.csv/.png` in `df/cfa/CGPS10_ef/groups/`. The mean segment wall thickness of the
    groups as bullseyes (women and men with normal and low EF, and the relative difference 100 * (low - normal) / normal in % per sex) is plotted with `uv run cfa/low_ef_bullseye.py` (`--statistic median_thickness`,
    `mean_thickness` or `max_thickness`; reads the dataset's `statistics_thickness_per_segment.csv`), saved as
    `low_ef_bullseye_<statistic>.png/_difference.png/.csv` in the same folder. Whether removing the low-EF subjects
    changes the demographics of the cohort is checked with `uv run demographics/low_ef_demographics.py` (after
    `apply_ef_calibration.py`; before or after `clean_links.py`, as the cohort is the links table plus
    `df/CGPS1_CGPS10_links_low_ef.csv`): sex, age, weight and height at CGPS10 from the metadata file
    (`CGPS10_META_DATA_FILE`) and translation table, before removal, after removal and of the removed
    subjects, overall and per sex (the plot shows no p-values); missing
    height and weight are counted per cohort and left out of the statistics.
    The change is the standardised mean difference (after - before), and the removed subjects are tested against
    the kept ones (Welch, Mann-Whitney, Fisher for sex and for missingness). Saved as `cohort.csv`,
    `descriptives.csv`, `comparison.csv`, `table1.csv` and `demographics.png` in `df/demographics/low_ef/`. Histograms of the CFA-2 EF distribution of the true EF, the
    uncorrected proxy, the paper's conversion and `volumes_plus` (cross-validated; one panel per estimate over the
    true EF in grey, mean ± SD of both in each legend; the Wasserstein distance to the true EF only in the CSV) are made with `uv run cfa/ef_distributions.py` (after
    `ef_calibration.py`), saved as `ef_distributions.png/.pdf/.csv` in `df/cfa/ef_calibration_own/`, together with
    `ef_agreement.png/.pdf`: the estimated vs true EF per patient for each method with the identity line, bias and
    95% limits of agreement (one ES step drawn per patient with the calibration weights, `--seed`).
* The project uses `pre-commit` for managing pre-commit hooks. To run all hooks on all files, use
    `uv run pre-commit run --all-files`. For more information, refer to the `.pre-commit-config.yaml` file.

# Code style

* Follow existing code style.
* Keep line length within 120 characters.
* Use f-strings for formatting.
* Use type hints
* Do not add inline comments unless absolutely necessary.

# Plot style

Every figure in the repo follows one style, defined in `src/spatio_temporal_myocardinal_changes_ct/plot_style.py`
(`demographics/low_ef_demographics.py` and the scripts in `cfa/` are examples):

* Call `apply_style()` once after the imports (scripts outside `src` first add `<repo>/src` to `sys.path`). Do not
    override its background, font, font sizes, colours or crop in the script.
* The background is always white, in the figure and in the saved file (no transparent or dark backgrounds).
* No titles (`set_title`, `suptitle`): every figure gets a figure caption in the report. Say what a panel shows with
    its axis labels and legend instead. No panel letters (A, B, C) either: they come from the subfigures in LaTeX.
* Put comparable plots in one figure as subplots instead of saving plot after plot. Keep at most three or four panels
    per row so the figure is not shrunk too much on the page.
* Crop tightly: the style saves with `bbox_inches="tight"` and a small pad, and the panels are laid out with
    `layout="constrained"` or `fig.tight_layout()`, so no space is wasted and the text stays large on the page.
* The font is Helvetica (the style falls back to Arial, Liberation Sans or another sans-serif font where it is not
    installed). Axis labels, tick labels and legends must be large enough to read: use the style's sizes
    (`LABEL_SIZE`, `TICK_SIZE`, `LEGEND_SIZE`) and at least `FONT_SIZE` for other text such as value labels and
    annotations. When a figure gets wider, make the fonts larger rather than smaller. Judge text at the size the
    figure has on the page: a figure is shrunk to the page width (`PAGE_WIDTH_INCHES`, 6.3 in) in the report, so make
    it about that wide (e.g. a 2 x 2 grid instead of four panels in a row) or scale the fonts with
    `plt.rc_context(scaled_fonts(width))`; look at the PNG at page width before using it.
* Label everything: both axes of every panel, with the unit (with shared axes, the outer panels), also a categorical
    axis (e.g. "Sex") and every colour bar.
* Say in a legend what every line, marker, band and fill means (groups, identity line, bias, limits of agreement,
    means, thresholds). Legends have no frame; put them outside the panels when they would cover data
    (`plt.subplots(..., layout="constrained")` with `fig.legend(..., loc="outside lower center")`; with square
    panels (`ax.set_box_aspect(1)`) use `fig.tight_layout()` and then
    `fig.legend(..., loc="upper center", bbox_to_anchor=(0.5, 0))`).
* Use meaningful tick values: round numbers (multiples of 1, 2, 5 or 10), and multiples of 7 for days so weeks are
    easy to see; set them (e.g. `ax.xaxis.set_major_locator(MultipleLocator(7))`) when matplotlib picks values such
    as 8, 16, 24.
* Choose a sensible axis range: matplotlib zooms in on small variation, so start at the natural bounds of the
    quantity (e.g. 0-1 or 0-100%, or 0 for counts) unless the small differences are what matters.
* Comparable subplots share their axis ranges (`sharex`/`sharey`, or `ax.sharey(other)`), so panels with counts of
    1-5 and of 100 do not look alike.
* Maximise the data-ink ratio (Tufte): no shadows, backgrounds, frames, top and right spines, 3D effects or colours
    without a meaning; grid lines only light (the style's `GRID_COLOR`) and where they help reading values.

## Colours

The colours are what makes the figures of the thesis look like one set, so every colour comes from `plot_style.py`:
never a hex value, a named colour (`"red"`, `"tab:blue"`, `"k"`) or a matplotlib colour map in a script.

* Groups take `PALETTE`: the six hues of `HUES` (blue, vermilion, ochre, teal, plum, green) in that order, without
    skipping or reordering one. With up to three groups, or in a scatter plot, use only the first three. More than six
    groups do not fit: combine the small ones into "Other" or split the figure into panels.
* A colour means the same thing in every figure:
    * `NORMAL_COLOR` (blue): the group a figure compares with: normal EF, no LVH, kept scans, the cohort after removal.
    * `FLAGGED_COLOR` (vermilion): the group it singles out: low EF, LVH, excluded scans, removed subjects.
    * `ALL_COLOR` (grey): the whole cohort before it is split.
    * Other families of groups define their colours once and the other scripts import them (low EF `LOW_COLOR` and
        normal EF `EF_COLOR` of `cfa/apply_ef_calibration.py`, the EF models `COLORS` of `cfa/ef_calibration.py`,
        where our `volumes_plus` model is blue and the paper's formula vermilion).
* Use as few colours as a figure needs: a single series is blue (`PALETTE[0]`), not one colour per bar; groups that
    are split into panels need no colours of their own; ordered groups (e.g. ES steps, FWHM values) are shades of one
    hue, `SEQUENTIAL_CMAP(np.linspace(0.4, 0.95, n))`, not different hues.
* Fill boxes, bars and areas with `light(color)` and outline them in the full colour; lines and points are drawn in
    the full colour. Text stays in `TEXT_COLOR`, not in the group's colour.
* References (identity and zero lines, the true value, a threshold that is not a group) are grey (`MUTED_COLOR`), and
    cells or segments without data are `MISSING_COLOR`.
* Continuous values use the style's colour maps, made from the same blue and vermilion: signed changes and differences
    `DIVERGING_CMAP` (blue below zero, vermilion above, limits symmetric around zero, `Normalize(-vmax, vmax)`), and
    magnitudes such as thickness, distances or shares `SEQUENTIAL_CMAP` (white to blue). No rainbow maps (`jet`,
    `viridis`) and no `Blues`, `Reds` or `RdBu_r`. CT images stay `gray`.
* Figures made in R `source()` `src/spatio_temporal_myocardinal_changes_ct/plot_style.R`, which has the same hex values
    and font sizes as `plot_style.py` (`tests/test_plot_style.py` checks that they agree, so change both files), a
    `light()` and `style_par()` for base graphics (call it after opening the device); use
    `colorRampPalette(DIVERGING_COLORS)` or `colorRampPalette(SEQUENTIAL_COLORS)` for the maps
    (`repeated_measures/LMM.R` and `correlation_matrix.R` are examples).
* When a colour is added or changed, check it for colour-blind readers before using it (adjacent pairs of `PALETTE`
    and all pairs of `PALETTE[:3]`, e.g. with the `validate_palette` script of the dataviz skill) and update the
    numbers in the docstring of `plot_style.py`.

# Documentation

* If the project has a `docs/` folder, update documentation there as needed.
* In this case the project will be using `mkdocs` for documentation. To build the docs locally, use
    `uv run mkdocs serve`
* Use existing docstring style.
* Ensure all functions and classes have docstrings.
* Use Google style for docstrings.
* Update this `AGENTS.md` file if any new tools or commands are added to the project.
