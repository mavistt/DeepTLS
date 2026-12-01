# Pathology review panels

The generated PNG panels remain on the HPC diagnostic directory and are not
committed to the public repository because some panels contain SVS tissue
pixels. `index.csv` records the panel paths, review category, and whether a
genuine WSI crop was available. Re-run
`work/gt_candidate_patch_audit_20261202.py` on the HPC to regenerate them.
