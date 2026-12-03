amazon-book: data files

raw/ contains the pinned public benchmark inputs. Source repositories, commits
and checksums are recorded in source_manifest.json; original source terms apply.
processed/ contains the prepared positive interactions, ID mappings and newly
generated deterministic train/validation/test splits (seed 2026). These are
reconstructed partitions, not recovered original manuscript experiment partitions.

processed/*.txt are tab-separated plain-text tables with headers, readable with
a text editor or streaming table reader. They are byte-identical to the matching
TSV files. The TSV and NPZ files are retained for the existing training workflow.
train.txt, validation.txt, test.txt and interactions.txt: user_id, item_id.
user_mapping.txt: user_id, source_user_id.
item_mapping.txt: item_id, source_item_id.
Mapped IDs are zero-based. Each interaction row represents one observed positive;
no unobserved interactions are stored as explicit negatives.

Preprocessing: Douban-Book ratings >=4 are retained; the other benchmarks are
already binarized and their upstream train/test inputs are combined. Interactions
are deduplicated and iteratively filtered to a 5-core. For each user, NumPy
default_rng(2026) shuffles the pairs; max(1,floor(0.1*n)) go to validation,
max(1,floor(0.2*n)) go to test, and the remainder go to training. Held-out pairs
whose item does not occur in training are excluded. Any such excluded pairs are
listed in processed/excluded_heldout_interactions.txt. The full interactions file
is the positive 5-core before splitting, so it may exceed the split union.

Statistics and file hashes: processed/statistics.json.
NPZ/text equality and split checks: verification_report.json.
No new sampling, partitioning, training or estimated result values were introduced
when these existing files were packaged.
