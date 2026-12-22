# HIE Agricultural Knowledge Package

Foundation for Nigeria-first, English/Hausa, general agricultural advisory.

- `manifest.json`: package identity and modules.
- `schema/advisory-record.schema.json`: canonical bilingual advisory record.
- `schema/taxonomy.json`: controlled subject and geographic vocabulary.
- `sources/references.json`: evidence source registry.
- `localization/languages.json`: language readiness and review requirements.
- `knowledge/`: future reviewed knowledge records.

Trust rules: draft/reviewed content is not confirmed expert guidance. Verified requires identifiable evidence and appropriate human review. Location-specific advice must state its geographic scope. Empty modules mean not yet populated, not unsupported.

Migration: retain v21 `advice.json` during foundation work. A later adapter will map legacy disease entries without silently upgrading verification status.


## 17-class vision migration

`knowledge/crop_protection/vision/` contains one bilingual record for each of the 17 ConvNeXt labels. English and Hausa overview text is copied verbatim from legacy `advice.json`; this is a data migration, not an agronomic review. Every record remains `draft`, requires professional review, and cites `legacy_v21_advice` for migration provenance only (not scientific evidence).

Run `python3 tools/validate_agriculture.py` from the repository root. The fixed vision scope does not include cassava CBB or CMD.


## 17-class offline crop RAG

`rag/crop_17.json` is a small bilingual retrieval corpus with one document for each
supported ConvNeXt class. `CropRag.kt` loads it from Android assets and performs
lightweight lexical matching on-device; the top three matching documents are
inserted into the text-model prompt. Photo classification retrieves the exact
predicted class. Text-only questions retrieve relevant crop records without
running the image classifier. This is intentionally a small, class-scoped RAG,
not a general agricultural knowledge base or embedding/vector database.

The 17 class records and RAG text are draft content. Hausa wording and agronomic
recommendations require review by a qualified local extension/agronomy reviewer.
The classifier cannot diagnose cassava root symptoms from a leaf image, and the
tomato blight/curl label combines symptom patterns rather than one diagnosis.

Run `python3 tools/validate_agriculture.py` from the repository root.
