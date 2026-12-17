"""Shared code: loading, BIO -> JSON, prompt, output parsing. Imported by every script."""
import glob, json, os, re, unicodedata, zipfile

TAGS = ["O", "B-PER", "I-PER", "B-ORG", "I-ORG", "B-LOC", "I-LOC"]  # order from naamapadam.py
TYPES = ["PER", "ORG", "LOC"]
MODEL_ID = "google/gemma-3-1b-it"
SPLITS = {"train": "train", "validation": "val", "test": "test"}


def load_raw(lang="hi", zip_path=None):
    """The repo uses a loading script (unsupported by datasets>=3), so read the zip directly."""
    if zip_path is None:
        from huggingface_hub import hf_hub_download
        zip_path = hf_hub_download("ai4bharat/naamapadam", f"data/{lang}_IndicNER_v1.0.zip",
                                   repo_type="dataset")
    out = f"raw_{lang}"
    zipfile.ZipFile(zip_path).extractall(out)
    data = {}
    for split, short in SPLITS.items():
        path = glob.glob(f"{out}/**/{lang}_{short}.json", recursive=True)[0]
        with open(path, encoding="utf-8") as f:
            data[split] = [json.loads(line) for line in f if line.strip()]
    for rows in data.values():
        for r in rows:
            r["ner"] = [tag_id(t) for t in r["ner"]]
    return data  # rows: {"words": [...], "ner": [...]}


def tag_id(t):
    if isinstance(t, str):
        t = t.strip()
        return int(t) if t.isdigit() else TAGS.index(t) if t in TAGS else -1
    return t


def norm(text):
    text = unicodedata.normalize("NFC", text).replace("\u200c", "").replace("\u200d", "")
    return " ".join(text.split())


def dedup_key(words):
    """Ignore spacing and punctuation so near-identical sentences collide."""
    return "".join(c for c in norm(" ".join(words)) if unicodedata.category(c)[0] in "LMN").lower()


def spans(tags):
    """BIO ids -> [start, end, type]. An orphan I- tag starts a new span."""
    out, cur = [], None
    for i, t in enumerate(tags):
        name = TAGS[t]
        if name == "O":
            cur = None
        elif name.startswith("B-") or cur is None or cur[2] != name[2:]:
            cur = [i, i + 1, name[2:]]
            out.append(cur)
        else:
            cur[1] = i + 1
    return out


def to_entities(words, sp):
    return [{"text": " ".join(words[s:e]), "type": t} for s, e, t in sp]


def to_json(entities):
    return json.dumps({"entities": entities}, ensure_ascii=False)


INSTRUCTION = (
    "Extract named entities from the Hindi sentence. Types: PER (person), ORG (organisation), "
    "LOC (location). Copy each entity exactly as written in the sentence. "
    'Reply with only JSON: {"entities": [{"text": "...", "type": "PER"}]}. '
    'If there are none, reply {"entities": []}.'
)

# Hand-written examples (not from any dataset split), used only for the baseline.
FEW_SHOT = [
    ("राहुल शर्मा कल जयपुर गए थे ।",
     [{"text": "राहुल शर्मा", "type": "PER"}, {"text": "जयपुर", "type": "LOC"}]),
    ("भारतीय रिज़र्व बैंक ने नई नीति जारी की ।",
     [{"text": "भारतीय रिज़र्व बैंक", "type": "ORG"}]),
    ("आज मौसम बहुत अच्छा है ।", []),
]


def messages(sentence, few_shot=False):
    msgs = []
    if few_shot:
        for i, (s, ents) in enumerate(FEW_SHOT):
            head = INSTRUCTION + "\n\n" if i == 0 else ""
            msgs += [{"role": "user", "content": f"{head}Sentence: {s}"},
                     {"role": "assistant", "content": to_json(ents)}]
        msgs.append({"role": "user", "content": f"Sentence: {sentence}"})
    else:
        msgs.append({"role": "user", "content": f"{INSTRUCTION}\n\nSentence: {sentence}"})
    return msgs


def parse_output(raw, lenient=False):
    """Return (entities, valid). Strict: the whole output must be exactly the required JSON.
    Lenient: first {...} block, to show how much of a failure is only formatting."""
    text = raw.strip()
    if lenient:
        m = re.search(r"\{.*\}", text, re.S)
        text = m.group(0) if m else ""
    try:
        obj = json.loads(text)
        assert set(obj) == {"entities"} and isinstance(obj["entities"], list)
        for e in obj["entities"]:
            assert set(e) == {"text", "type"} and isinstance(e["text"], str) and e["type"] in TYPES
        return obj["entities"], True
    except (ValueError, AssertionError, TypeError):
        return [], False


def read_jsonl(path):
    with open(path, encoding="utf-8") as f:
        return [json.loads(x) for x in f]


def write_jsonl(path, rows):
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
