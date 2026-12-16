# Table 1: external comparison

These are provenance scripts for the authors' multi-dataset workspace.
The separate resources and historical intermediate results are **not**
in the PCS deposit. Do not run the scripts against unrelated editions of the
datasets and expect the same numbers. For the PCS fixation count alone use
the main reproduce.py command.

Run order, using the historical paper and dataset roots specified by each
script's --help:

1. describe_original_resources.py uses annotations and native measurements
   from PCS, People, Interiors and Unrestricted, and the original comparison
   layout. It reads the historical PCS behavioural and fixation tables.
   Use the output directory analysis/review_2026-11-27/original_resources
   under the supplied paper root.
2. intervals.py DIRECTORY computes target-area intervals there from
   target_relative_size.csv. It resamples source groups for PCS. Anonymous
   source-group labels in ../scene_groups.csv preserve group ordering.
3. recover_resource_records.py adds HSEM (memory set size one) from UBAUON
   records. Its interim COCO train/validation row is superseded. Write outputs
   to analysis/review_2026-12-01/resource_recovery under the paper root.
4. characterise_coco_test.py replaces that row with the COCO-Search18 TP
   test partition (6,118 records, 612 search tasks, 586 source images). It
   checks the source against the public Gazeformer copy. The X/Y pairs are
   preprocessed and the duration arrays are not used.
5. finalise.py UPDATED_TABLE ORIGINAL_TP_TRIAL_SUMMARIES PCS_INDEX DESTINATION
   takes resource_comparison.csv from step 4, original_TP_trial_summaries.csv
   from step 1 and pcs_analysis_trials.tsv from the retained PCS deposit.
   It applies the final cohort check to the PCS row.

These summaries describe the available data, not identical acquisition or
termination protocols. Respect each resource's original terms.
