# IMDB Large Movie Review Dataset (v1.0)

## Overview & Domain
This dataset consists of **movie reviews** collected exclusively from the Internet Movie Database (IMDb) for binary sentiment classification (positive / negative). 

> **Important Domain Constraint**: This dataset and all associated models are trained strictly on **movie reviews**. They do not represent e-commerce, consumer product, service, or customer support reviews. The lexicon, stylistic conventions (e.g., plot exposition, cinematic critique, sarcasm, pacing remarks), and rating distributions reflect film criticism.

## Data Source & Citation
- **Original Authors**: Andrew L. Maas, Raymond E. Daly, Peter T. Pham, Dan Huang, Andrew Y. Ng, and Christopher Potts (2011).
- **Paper**: *"Learning Word Vectors for Sentiment Analysis"*, Proceedings of the 49th Annual Meeting of the Association for Computational Linguistics (ACL 2011), pp. 142–150.
- **Official Source**: [Stanford AI Lab aclImdb_v1.tar.gz](https://ai.stanford.edu/~amaas/data/sentiment/)
- **Hugging Face Mirror**: [stanfordnlp/imdb](https://huggingface.co/datasets/stanfordnlp/imdb)

## Structure & Split Specifications
- **Total Labeled Reviews**: 50,000 reviews
  - **Train Set**: 25,000 reviews (12,500 positive, 12,500 negative)
    - Stratified Validation Split: 15% (3,750 reviews) carved out strictly from the training split.
    - Final Training Split: 21,250 reviews (50% positive, 50% negative).
  - **Test Set**: 25,000 reviews (12,500 positive, 12,500 negative). Touched strictly once during final evaluation.
  - **Unlabeled Reviews**: 50,000 reviews in `aclImdb/train/unsup` (strictly excluded from supervised training and evaluation per professional standards).

## Local Storage & Cache
- Raw extracted directory: `data/raw/aclImdb/` (gitignored).
- High-speed cached Parquet files: `data/raw/imdb_train.parquet` and `data/raw/imdb_test.parquet` (gitignored).
- Sample CSV for testing batch inference: `data/sample_test_reviews.csv` (tracked).

## Ethical & Licensing Disclosures
- The IMDB dataset is licensed for non-commercial academic and research use.
- No personally identifiable information (PII) beyond public review author pseudonyms is retained.
- Label ratings: Reviews with IMDb score $\le 4$ out of 10 are labeled negative ($0$), and reviews with score $\ge 7$ are labeled positive ($1$). Neutral reviews ($5-6/10$) were excluded by the original dataset authors.
