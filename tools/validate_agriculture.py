#!/usr/bin/env python3
"""Validate HIE's bilingual 17-class crop knowledge and offline retrieval corpus."""
import json
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
A=ROOT/"android-app/app/src/main/assets"
EXPECTED={"banana__black_sigatoka","banana__healthy","cassava__cbsd","cassava__cgm","cassava__healthy","maize__fall_armyworm","maize__healthy","maize__leaf_blight","maize__leaf_spot","maize__mln","maize__msv","rice__blast","rice__blb","rice__healthy","tomato__blight_curl","tomato__healthy","tomato__tuta"}
legacy=json.loads((A/"advice.json").read_text(encoding="utf-8"))
assert {k for k in legacy if not k.startswith("_")}==EXPECTED
folder=A/"agriculture/knowledge/crop_protection/vision"
records={p.stem:json.loads(p.read_text(encoding="utf-8")) for p in folder.glob("*.json")}
assert set(records)==EXPECTED and len(records)==17
for label,r in records.items():
    assert r["domain"]=="crop_protection" and r["status"]=="draft"
    assert r["language"]==["en","ha"] and r["geography"]["country_codes"]==["NG"]
    assert r["content"]["en"]["overview"]==legacy[label]["en"]
    assert r["content"]["ha"]["overview"]==legacy[label]["ha"]
    assert r["content"]["en"]["recognition"] and r["content"]["ha"]["recognition"]
    assert r["content"]["en"]["recommended_actions"] and r["content"]["ha"]["recommended_actions"]
    assert r["safety"]["requires_professional_review"] is True
rag=json.loads((A/"rag/crop_17.json").read_text(encoding="utf-8"))
docs=rag["documents"]
assert len(docs)==17 and {d["label"] for d in docs}==EXPECTED
for d in docs:
    for field in ("title_en","title_ha","keywords_en","keywords_ha","text_en","text_ha"):
        assert d[field].strip(), (d["label"],field)
assert rag["language"]==["en","ha"]
print("PASS: 17/17 class records; bilingual legacy text preserved; bilingual guidance and RAG documents present; Nigeria scope and draft safety status checked.")
