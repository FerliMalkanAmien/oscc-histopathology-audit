# Auditing Label Conflicts, Evaluation Protocols, and Data Splitting in Deep Learning for Oral Cancer Histopathology — data and code

This repository holds the supporting data and code for the article:

> F. M. Amien, C. Fatichah, and A. Yuniarti, "Auditing Label Conflicts, Evaluation Protocols, and Data Splitting in Deep Learning for Oral Cancer Histopathology," *Indonesian Journal of Electrical Engineering and Informatics (IJEEI)*, submitted, 2026.

The images come from the public oral histopathology dataset of Rahman et al. (Mendeley Data, DOI [10.17632/ftmp4cvtmb.2](https://doi.org/10.17632/ftmp4cvtmb.2)): 1,224 images (100x: 89 Normal, 439 OSCC; 400x: 201 Normal, 495 OSCC). **The images are not redistributed here**; download them from the original source.

## Contents

| Path | Description |
|---|---|
| `data/S1_test_results_108.csv` | Test results for 12 baseline models × 3 domains (100x, 400x, Combined) × 3 schemes (70:15:15, 80:10:10, 5-fold CV) = 108 rows: accuracy, macro F1, AUC-ROC, Cohen's kappa, per-class recall, and confusion-matrix counts (TN, FP, FN, TP; OSCC = positive). Rank is by macro F1, with ties broken by AUC. |
| `data/S2_literature_audit.csv` | Audit of 31 published studies on the same dataset: reference number in the article, DOI, outcome (comparable / not comparable), the first criterion that decided the outcome, and an evidence note taken from the full text. |
| `data/S3_duplicate_pairs.csv` | 16 exact duplicate pairs (identical MD5): 14 with conflicting labels (Normal vs OSCC) and 2 with the same label. |
| `data/Supplementary_Material.xlsx` | The three tables above in one workbook. |
| `code/analysis.py` | Reproduces every statistic in the article from S1: Friedman and Wilcoxon tests with Holm correction, ranking agreement (Spearman ρ, top-3 overlap), Wilson 95% CIs, and the best-of-12 null simulation. |
| `code/md5_duplicates.py` | Finds exact duplicate images in the dataset folder and flags conflicting labels. |

## Literature audit criteria

A study is counted as comparable only if it passes all five criteria, checked in this order:

- **C1:** The full text shows that the Rahman et al. dataset was used.
- **C2:** The split ratio, or the cross-validation protocol, is reported.
- **C3:** No augmentation, oversampling or cropping happens before the split, or a result without it is reported separately.
- **C4:** No model or threshold is selected on the test set.
- **C5:** The magnification matches the domain being compared.

Candidates were found with a Google Scholar search on 21 September 2026. Of 34 candidates, 31 met the inclusion conditions. The outcome is 13 comparable and 18 not comparable. The first criterion that failed in the non-comparable studies was C3 (7 studies), C2 (5), C4 (2), C1 with inconsistent dataset counts (2), and C1 unverifiable (1). One further study used a leave-one-domain-out (LODO) protocol.

## Usage

```bash
pip install -r requirements.txt
python code/analysis.py                                         # statistics in the article
python code/md5_duplicates.py /path/to/rahman_dataset --out duplicates.csv
```

Expected key output of `analysis.py`:

- Friedman χ² = 9.10, p = 0.011, W = 0.126.
- 80:10:10 vs CV: +2.81 pt, p_Holm = 0.020.
- 70:15:15 vs CV: +1.98 pt, p_Holm = 0.183.

**Null simulation note.** For each hold-out scenario, the expected best-of-12 accuracy under identical models is the expected maximum of 12 binomial draws, Binomial(n, p). Here n is the size of the test set and p is the median 5-fold CV accuracy of that domain. The script reports a Monte-Carlo estimate (20,000 replicates, seed 42) and the exact value from the binomial CDF. The largest exact excess is 6.25 pt (400x, 80:10:10).

## Training protocol (summary)

The 12 baseline models were ImageNet-pretrained CNNs and vision transformers, fine-tuned with the same settings for every model and scheme. Details are in the article.

- Hold-out schemes: one stratified split.
- 5-fold CV: results are pooled over the out-of-fold predictions, so every image is tested once.

## License

- Data (`data/`): [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).
- Code (`code/`): MIT (see `LICENSE`).

## Contact

Chastine Fatichah, Department of Informatics, Institut Teknologi Sepuluh Nopember — chastine@its.ac.id
