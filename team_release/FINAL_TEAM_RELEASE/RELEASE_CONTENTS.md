# Release contents

| Section | Contents |
|---|---|
| [Start here](01_START_HERE/README.md) | Pipeline walkthrough, executive summary, key findings and remaining decisions |
| [Methods](02_METHODS/README.md) | Cleaning, input tensors, training chronology, event exposure and masking, residual learning and statistics |
| [Results](03_RESULTS/COMPLETE_RESULTS.md) | Full report, score tables, contrasts, fold histories, venue/phase summaries and limitations |
| [Figures](04_FIGURES/FIGURE_GUIDE.md) | Nine presentation and diagnostic PNGs |
| [Implementation](05_IMPLEMENTATION/ARTIFACT_MANIFEST.md) | Reproducibility, model and dependency inventories, storage record and configuration |
| [Presentation](06_TEAM_PRESENTATION/SIX_MINUTE_PRESENTATION_OUTLINE.md) | Four-speaker timing, slide content, questions and the reserved unseen-data slot |
| [Final evaluation](07_FINAL_EVALUATION/HELDOUT_EVALUATION_PROTOCOL_DRAFT.md) | Proposed freeze, candidate hashes and held-out status |
| [Reference](08_REFERENCE/PROJECT_SOURCE_MAP.md) | [Editable notebook with saved outputs](08_REFERENCE/nyc_final.ipynb), [synchronized offline HTML](08_REFERENCE/COURSE_REPORT.html), selected Python files, schedule catalog and compact evidence |

The release includes the [model artifact manifest](MODEL_ARTIFACT_REFERENCES.md) as path and checksum references. The editable notebook preserves the executable cells and saved outputs. The HTML is its read-only browser rendering. Raw trips, weights, large training/prediction artifacts and earlier notebook versions remain in the original project. [Retrieval instructions](RELEASE_DEPENDENCIES.md)

Use [MANIFEST.sha256](MANIFEST.sha256) to check the payload. The manifest lists every file except itself. [Release verification](RELEASE_VERIFICATION.json) documents validation on an independently extracted copy.
