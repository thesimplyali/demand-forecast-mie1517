# Verification and optional reproduction

From the extracted release root, verify the shared files and all included links. This check uses Python 3.11 or newer, with no model, data or training invocation.

```bash
python3 08_REFERENCE/verify_release.py .
```

Alternatively, `sha256sum -c MANIFEST.sha256` checks the listed payload on systems with SHA-256 utilities. The manifest covers all release files except its own bytes. The copied historical workstation manifests identify original artifacts and retain their original path roots.

The [source map](../08_REFERENCE/PROJECT_SOURCE_MAP.md) links the exact Stage 1 and Stage 2 scripts. Running their original commands requires the project snapshot and separately provided inputs in [release dependencies](../RELEASE_DEPENDENCIES.md). The [verification record](../RELEASE_VERIFICATION.json) covers this extracted package. The [original scientific verification](../08_REFERENCE/project/outputs/nyc_stage1/event_masked_pipeline_002/verification.json) covers model replay, validation support and the paired analysis.
