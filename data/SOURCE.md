# Where these files come from

Every annotation file used by this audit is taken unchanged from the official
NExT-GQA release, and is **not** redistributed here. Fetch it from the source:

    git clone https://github.com/doc-doc/NExT-GQA
    cp NExT-GQA/dataset/nextgqa/* data/

The files `analysis.py` reads are:

| file | used for |
| --- | --- |
| `val.csv`, `test.csv` | QA items and question types |
| `gsub_val.json`, `gsub_test.json` | temporal evidence segments and video durations |

No video is ever decoded, so the NExT-QA videos are not needed.

`README.md` in this directory is the upstream description of the format, kept
for convenience; the authoritative copy lives in the NExT-GQA repository.
