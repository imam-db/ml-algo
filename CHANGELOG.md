# Changelog

All notable changes to **ml-algo**, newest first. Each pull request that changes the repository adds a line here
(maintainers fill it in when merging a contribution, so contributors don't have to).

The project has no tagged releases yet; changes are grouped by the date they reached `main`.

| Date | PR | Change |
| --- | --- | --- |
| 2026-12-15 | [#47](https://github.com/imam-db/ml-algo/pull/47) | This changelog, written from the git and pull request history |
| 2026-12-15 | [#46](https://github.com/imam-db/ml-algo/pull/46) | "Open in Colab" badges for the supervised-learning exercises (by @Ani-Sephora) |
| 2026-12-15 | [#45](https://github.com/imam-db/ml-algo/pull/45) | Smoke tests for every `sklearn_example.py`, two Random Forest fixes (by @xryanlee) |
| 2026-11-02 | [#44](https://github.com/imam-db/ml-algo/pull/44) | CI: quote the Tests step name so the workflow YAML parses |
| 2026-11-02 | [#43](https://github.com/imam-db/ml-algo/pull/43) | CI: faster PR checks with `slow` markers and `pytest-xdist`, Python 3.11–3.15 |
| 2026-11-02 | [#42](https://github.com/imam-db/ml-algo/pull/42) | CI: pin `setup-uv` to v10.3.3 |
| 2026-11-02 | [#41](https://github.com/imam-db/ml-algo/pull/41) | Ruff lint fixes in Random Forest (by @1415-kunal) |
| 2026-10-31 | [#39](https://github.com/imam-db/ml-algo/pull/39) | Type hints for the DBSCAN implementation (by @1415-kunal) |
| 2026-10-31 | [#38](https://github.com/imam-db/ml-algo/pull/38) | Tests for the playground data generators (by @nicoo111) |
| 2026-10-23 | [#37](https://github.com/imam-db/ml-algo/pull/37) | Optimizers module: SGD to AdamW, learning-rate schedules |
| 2026-10-23 | [#36](https://github.com/imam-db/ml-algo/pull/36) | CI: deploy the docs site to GitHub Pages, bump action versions |
| 2026-10-23 | [#35](https://github.com/imam-db/ml-algo/pull/35) | MkDocs Material documentation site (EN/ID) |
| 2026-10-22 | [#34](https://github.com/imam-db/ml-algo/pull/34) | Object detection module: IoU, NMS, mini YOLO-v1, mAP@0.5 in NumPy |
| 2026-10-22 | [#33](https://github.com/imam-db/ml-algo/pull/33) | Full from-scratch CNN module with a shelf-product dataset and a YOLO bridge |
| 2026-10-22 | [#32](https://github.com/imam-db/ml-algo/pull/32) | Every README is single-language (EN or ID) |
| 2026-10-22 | [#31](https://github.com/imam-db/ml-algo/pull/31) | One shared copy of the SPG outlet CSVs used by K-Means and PCA |
| 2026-10-22 | [#30](https://github.com/imam-db/ml-algo/pull/30) | Fix undefined `_qlearning_dir` in SARSA |
| 2026-10-22 | [#19](https://github.com/imam-db/ml-algo/pull/19) | Full Indonesian translation of 13 `README.id.md` files |
| 2026-10-22 | [#18](https://github.com/imam-db/ml-algo/pull/18) | Contributor docs: templates, CONTRIBUTING, Code of Conduct, Ruff |
| 2026-10-22 | [#17](https://github.com/imam-db/ml-algo/pull/17) | Fix 65 broken links and stale status counts |
| 2026-10-22 | [#16](https://github.com/imam-db/ml-algo/pull/16) | Setup and tooling fixes, decision-tree example and notebook, XGBoost tests |
| 2026-10-22 | [#15](https://github.com/imam-db/ml-algo/pull/15) | t-SNE module |
| 2026-10-22 | [#14](https://github.com/imam-db/ml-algo/pull/14) | Association Rules module |
| 2026-10-22 | [#13](https://github.com/imam-db/ml-algo/pull/13) | Sync the root README module index (EN/ID) |
| 2026-10-22 | [#12](https://github.com/imam-db/ml-algo/pull/12) | Time Series Forecasting module |
| 2026-10-22 | [#11](https://github.com/imam-db/ml-algo/pull/11) | SVM module |
| 2026-10-22 | [#10](https://github.com/imam-db/ml-algo/pull/10) | Gradient Boosting from scratch |
| 2026-10-22 | [#9](https://github.com/imam-db/ml-algo/pull/9) | Neural Networks and CNN computer vision |
| 2026-10-22 | [#8](https://github.com/imam-db/ml-algo/pull/8) | Consolidate the Stage 5 modules, complete bilingual docs |
| 2026-10-22 | [#7](https://github.com/imam-db/ml-algo/pull/7) | Bilingual documentation (English/Indonesian) |
| 2026-10-22 | [#6](https://github.com/imam-db/ml-algo/pull/6) | DBSCAN, Hierarchical Clustering and SARSA |
| 2026-10-22 | [#5](https://github.com/imam-db/ml-algo/pull/5) | Exercise notebooks and complete module documentation |
| 2026-10-22 | [#4](https://github.com/imam-db/ml-algo/pull/4) | KNN, Naive Bayes, Model Evaluation, repository cleanup |
| 2026-10-22 | [#3](https://github.com/imam-db/ml-algo/pull/3) | Q-Learning module, open-source readiness |
| 2026-10-21 | [#2](https://github.com/imam-db/ml-algo/pull/2) | K-Means and PCA modules |
| 2026-10-21 | [#1](https://github.com/imam-db/ml-algo/pull/1) | Fix 9 confirmed bugs, add comprehensive tests |
| 2025-09-17 | — | Logistic Regression, Decision Trees, Random Forest, visualization cheat sheets |
| 2025-09-12 | — | First version: structure, glossary, algorithm comparison, progress tracker, cheat sheets, playground |

## 2026-12-15

### Added
- `CHANGELOG.md` (this file), rebuilt from the git history and the merged pull requests (#47).
- "Open in Colab" badges in the 9 supervised-learning exercise notebooks and in both READMEs of each module; closes #20 (#46, @Ani-Sephora).
- `tests/test_sklearn_examples.py`: runs every `*/*/sklearn_example.py` in its own subprocess with `MPLBACKEND=Agg`; the four longest scripts are marked `slow` (#45, @xryanlee).

### Fixed
- Random Forest example: `max_features='auto'` (removed in scikit-learn 1.3) is now `1.0`, and the invalid `indent=4` argument to `classification_report` is gone (#45).

### Changed
- Random Forest regression example falls back to the bundled diabetes dataset when the California housing download is unavailable (#45).

## 2026-11-02

### Changed
- PR checks skip `slow` tests and run in parallel with `pytest-xdist`; the test matrix covers Python 3.11–3.15 (#43).
- `setup-uv` pinned to v10.3.3 (#42).

### Fixed
- Tests step name quoted so the workflow YAML parses (#44).
- Ruff lint warnings in Random Forest (#41, @1415-kunal).

## 2026-10-31

### Added
- Tests for the playground data generators (#38, @nicoo111).
- Type hints for the DBSCAN implementation (#39, @1415-kunal).

## 2026-10-23

### Added
- Optimizers module, from SGD to AdamW, with learning-rate schedules (#37).
- MkDocs Material documentation site in English and Indonesian (#35), deployed to GitHub Pages at https://imam-db.github.io/ml-algo/ (#36).

## 2026-10-22

### Added
- Modules: Q-Learning (#3); KNN, Naive Bayes and Model Evaluation (#4); DBSCAN, Hierarchical Clustering and SARSA (#6); Neural Networks and CNN computer vision (#9); Gradient Boosting (#10); SVM (#11); Time Series Forecasting (#12); Association Rules (#14); t-SNE (#15); a full from-scratch CNN with a shelf-product dataset (#33); object detection with IoU, NMS, mini YOLO-v1 and mAP@0.5 (#34).
- Exercise notebooks and complete module documentation (#5); decision-tree example and notebook, XGBoost tests (#16).
- Bilingual documentation (#7, #8), full Indonesian translation of 13 READMEs (#19).
- Contributor templates, CONTRIBUTING, Code of Conduct and Ruff setup (#18).

### Changed
- Every README is single-language, with a language switcher (#32).
- Root README module index synced in both languages (#13).
- K-Means and PCA share one copy of the SPG outlet CSVs (#31).

### Fixed
- Undefined `_qlearning_dir` in SARSA (#30).
- 65 broken links and stale status counts (#17); setup and tooling fixes (#16).

## 2026-10-21

### Added
- K-Means and PCA modules with an Indonesian FMCG dataset (#2).
- Comprehensive test suite (#1).
- GitHub Actions CI with `setup-uv` and a Python matrix (committed directly to `main`).
- "Kenapa harus scaling?" (why scale?) teaching sections.

### Fixed
- Nine confirmed bugs from the first review (#1).

## 2025-09-17

### Added
- Logistic Regression and Decision Trees, Random Forest, and the visualization cheat sheets with an interactive generator.

## 2025-09-12

### Added
- First version: repository structure and examples, ML glossary, algorithm comparison and recommender, progress tracker, cheat sheets and interactive playground tools.
