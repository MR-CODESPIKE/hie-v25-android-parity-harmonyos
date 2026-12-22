import json, pathlib, re
root = pathlib.Path(__file__).resolve().parents[2]
android = root / 'android-app/app/src/main/assets/rag/crop_17.json'
harmony = pathlib.Path(__file__).resolve().parents[1] / 'entry/src/main/ets/services/CropKnowledge.ets'
data = json.loads(android.read_text(encoding='utf-8'))['documents']
source = harmony.read_text(encoding='utf-8')
labels = re.findall(r'"label":\s*"([^"]+)"', source)
assert len(data) == 17, f'Android corpus expected 17 docs, got {len(data)}'
assert len(labels) == 17, f'Harmony corpus expected 17 docs, got {len(labels)}'
assert labels == [d['label'] for d in data], 'Harmony class order/labels differ from Android source'
for d in data:
    for field in ('title_en','title_ha','text_en','text_ha'):
        assert d[field] in source, f'Missing {field} for {d["label"]}'
print('PASS: HarmonyOS RAG corpus matches all 17 Android v22 bilingual documents.')
