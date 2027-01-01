"""Voice Arena Entity Benchmark: Entity Accuracy and WER of a results manifest.

Scores the raw transcripts against the entity maps (voice_arena_entity_maps/), on CPU and offline. For each annotated
entity of a clip, the transcript is aligned to the reference sentence; the words aligned with the entity are searched
for a listed rendering, and if none is there, the whole transcript is searched. A match must fit its context: it may
not stop inside a longer number or be glued to more code characters.

  strict    the renderings of entity_map_strict.json (the entity written correctly, in any accepted form)
  relaxed   name-like entities (names, brands, places, addresses, technical terms, emails/URLs) may also match a
            sound-alike spelling of entity_map_relaxed.json ("patty peterkin" for Patti Peterkin)

WER: each strictly correct rendering is replaced by the entity as written in the reference, then the leaderboard's
English normalizer is applied (map_normalize).

    python -m normalizer.voice_arena_entity --manifest results/MODEL_..._DATASET_VoiceArena-Entity_ASR_Dataset__test.jsonl

writes <manifest>.entity.json next to the manifest.
"""

import argparse
import json
import re
import unicodedata
from collections import defaultdict
from functools import lru_cache
from pathlib import Path

from rapidfuzz.distance import Levenshtein

MAPS_DIR = Path(__file__).resolve().parent / "voice_arena_entity_maps"
# Dataset id (as in result file names) -> folder of its maps. The private maps are not in the repository.
DATASET_MAPS = {"Entity_ASR_Private_Dataset": MAPS_DIR / "private", "Entity_ASR_Dataset": MAPS_DIR}
ACCENTS = ["us", "indian", "nigerian", "filipino", "east_african", "mexican", "portuguese"]
RELAXED_FORMS = {"person_name", "email_url", "address", "org_brand", "place", "technical_term"}

EDGE = ".,;:!?\"'()[]{}"  # sentence punctuation, trimmed from the ends of a rendering
GLUE = "-/—–,."  # may join a rendering to its neighbour ("xjxw-24545")
FILLERS = {"at", "the", "on", "of", "and", "in", "a", "to", "is", "for", "by", "or"}
WORD = re.compile(r"\S+")
ARTIFACT_RE = re.compile(
    r"<\|[^|]*\|>|\[[^\]]{0,40}\]|[⁇�。、，「」《》]"
    r"|[\U0001F000-\U0001FAFF☀-➿️]"
)
NUMBER_WORDS = {
    "zero", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine",
    "ten", "eleven", "twelve", "thirteen", "fourteen", "fifteen", "sixteen", "seventeen", "eighteen", "nineteen",
    "twenty", "thirty", "forty", "fourty", "fifty", "sixty", "seventy", "eighty", "ninety",
    "hundred", "thousand", "lakh", "lakhs", "lac", "lacs", "million", "crore", "crores", "billion",
    "first", "second", "third", "fourth", "fifth", "sixth", "seventh", "eighth", "ninth",
    "tenth", "eleventh", "twelfth", "thirteenth", "fourteenth", "fifteenth", "sixteenth", "seventeenth",
    "eighteenth", "nineteenth", "twentieth", "thirtieth", "fortieth", "fiftieth", "sixtieth", "seventieth",
    "eightieth", "ninetieth",
}  # fmt: skip


def dataset_maps(dataset_id):
    """Maps folder of a Voice Arena Entity result (file name or dataset id), else None."""
    return next((folder for name, folder in DATASET_MAPS.items() if name in str(dataset_id)), None)


# ── Keys ─────────────────────────────────────────────────────────────────────


def strict_key(s):
    return re.sub(r"\s+", " ", str(s).lower()).strip().strip(EDGE).strip()


def variant_key(s):
    return re.sub(r"[^a-z0-9@._/\-]", "", unicodedata.normalize("NFKD", str(s).lower()))


def clean(text):
    text = ARTIFACT_RE.sub(" ", text if isinstance(text, str) else "")
    return re.sub(r"\s+", " ", text).strip()


# ── Maps ─────────────────────────────────────────────────────────────────────


def _pattern(variants):
    """Any listed rendering, for the whole-transcript search."""
    alternatives = "|".join(re.escape(v) for v in sorted(variants, key=len, reverse=True))
    return re.compile(rf"(?<![\w@.])(?:{alternatives})(?![\w@])") if alternatives else None


@lru_cache(maxsize=4)
def load_maps(folder):
    """{sentence_id: [entity, ...]} from the strict and relaxed maps in `folder`."""
    folder = Path(folder)
    files = [folder / "entity_map_strict.json", folder / "entity_map_relaxed.json"]
    missing = [f.name for f in files if not f.is_file()]
    if missing:
        raise FileNotFoundError(f"Missing {', '.join(missing)} in {folder}. The private maps are sent by Voice Arena.")
    strict, relaxed = (json.loads(f.read_text(encoding="utf-8")) for f in files)
    entities = defaultdict(list)
    for entity_id, item in strict.items():
        variants = list(item["variants"])
        extra = list(relaxed.get(entity_id, {}).get("variants", [])) if item["form"] in RELAXED_FORMS else []
        entities[item["sentence_id"]].append({
            "entity_id": entity_id,
            "entity": item["entity"],
            "form": item["form"],
            "strict": {strict_key(v) for v in variants},
            "relaxed": {variant_key(v) for v in extra},
            "strict_search": _pattern(variants),
            "relaxed_search": _pattern(variants + extra),
            "longest": max((len(v) for v in variants + extra), default=0),
        })  # fmt: skip
    return dict(entities)


# ── Alignment ────────────────────────────────────────────────────────────────


def words(text):
    return [(m.start(), m.end(), re.sub(r"[^\w]", "", m.group()).lower()) for m in WORD.finditer(text)]


def _find_word(text, entity, pos=0):
    m = re.compile(r"(?<!\w)" + re.escape(entity) + r"(?!\w)").search(text, pos)
    return m.start() if m else -1


def entity_ranges(ref, entities):
    """(first, last) word index of each entity in the reference, found as whole words; None if absent."""
    ref_words, out, pos = words(ref), [], 0
    for entity in entities:
        i = _find_word(ref, entity, pos)
        i = _find_word(ref, entity) if i < 0 else i
        if i < 0:
            out.append(None)
            continue
        j = i + len(entity)
        inside = [k for k, (s, t, _) in enumerate(ref_words) if s < j and t > i]
        out.append((inside[0], inside[-1]))
        pos = j
    return out


def spans_for(ref, hyp, ranges):
    """(start, end) of the transcript text between the nearest words matching the reference around each entity."""
    ref_words, hyp_words = words(ref), words(hyp)
    matched = {}
    for tag, i1, i2, j1, _ in Levenshtein.opcodes([w[2] for w in ref_words], [w[2] for w in hyp_words]):
        if tag == "equal":
            for k in range(i2 - i1):
                matched[i1 + k] = j1 + k
    out = []
    for word_range in ranges:
        if not word_range:
            out.append(None)
            continue
        a, b = word_range
        left = next((matched[k] for k in range(a - 1, -1, -1) if k in matched), -1)
        right = next((matched[k] for k in range(b + 1, len(ref_words)) if k in matched), len(hyp_words))
        out.append((hyp_words[left + 1][0], hyp_words[right - 1][1]) if right > left + 1 else None)
    return out


# ── Context checks ───────────────────────────────────────────────────────────

_NUMBER_ALT = "|".join(sorted(NUMBER_WORDS | {"oh"}, key=len, reverse=True))
NUM_TOKEN = re.compile(rf"^(?:[\s,\-]|\.(?!\s))*(\d|(?:{_NUMBER_ALT})\b)")  # a full stop then a space ends a number
NUM_TAIL = re.compile(rf"(\d|\b(?:{_NUMBER_ALT}))[\s,\-]*$")
NUM_HEAD = re.compile(r"\s*(\d|(?:%s)\b)" % "|".join(sorted(NUMBER_WORDS, key=len, reverse=True)))


def _number_continues(text, i, j, entity):
    """The rendering stops inside a longer number."""
    if re.search(r"\d$", entity.strip()) and NUM_TAIL.search(text[i:j].rstrip(EDGE + " ")) and NUM_TOKEN.match(text[j:]):
        return True
    previous = text[:i].rstrip(" ,-")[-1:] or " "
    return bool(
        re.match(r"\d", entity.strip()) and NUM_TAIL.search(text[:i]) and NUM_HEAD.match(text[i:])
        and not re.search(r"[a-z]\s*$", previous)
    )


def _neighbour_ok(text, i, j, form, entity):
    seg = text[i:j]
    j = i + len(seg.rstrip(EDGE + GLUE + " "))
    i = i + (len(seg) - len(seg.lstrip(EDGE + GLUE + " ")))
    after, before = text[j : j + 1], text[i - 1 : i] if i else ""
    if _number_continues(text, i, j, entity):
        return False
    if form == "number_amount" and after == "/" and "$" not in entity:
        return False  # "0.29 mcg/kg" is a rate, not the quantity
    if form in ("alnum_code", "digit_sequence"):  # a glued word of 3+ letters is not part of the code
        for char, word in ((after, re.match(r"\w+", text[j + 1 :])), (before, re.search(r"\w+$", text[: max(0, i - 1)]))):
            if char and char in GLUE and word and not (word.group().isalpha() and len(word.group()) >= 3):
                return False
    return True


# ── Matching ─────────────────────────────────────────────────────────────────


def _boundaries(text):
    pos = {0, len(text)}
    for m in re.finditer(r"\s+", text):
        pos |= {m.start(), m.end()}
    for i, char in enumerate(text):
        if char in GLUE and 0 < i < len(text) - 1:
            pos |= {i, i + 1}
    return sorted(pos)


def _is_filler(piece):
    w = piece.strip().strip(EDGE + GLUE)
    return w in FILLERS or bool(piece.strip() and piece.strip()[0] in GLUE and w.isalpha() and len(w) > 1)


def best_rendering(text, entity, possessive, accepts):
    """The shortest accepted rendering in `text`, grown while it stays accepted: (rendering, offset) or ("", -1)."""
    if not text:
        return "", -1
    edges = _boundaries(text)
    max_chars = max(4 * len(entity["entity"]) + 30, entity["longest"] + 10)

    def candidate(i, j):
        c = text[i:j].strip().strip(EDGE + "-/—–").strip()
        return re.sub(r"'s$", "", c) if possessive else c

    def ok(i, j):
        c = candidate(i, j)
        return bool(c) and accepts(c) and _neighbour_ok(text, i, j, entity["form"], entity["entity"])

    pairs = []
    for x, i in enumerate(edges):
        for j in edges[x + 1 :]:
            if j - i > max_chars:
                break
            pairs.append((i, j))
    for i, j in sorted(pairs, key=lambda p: (p[1] - p[0], p[0])):
        if not ok(i, j):
            continue
        a, b = edges.index(i), edges.index(j)
        while True:
            if a > 0 and ok(edges[a - 1], edges[b]) and not _is_filler(text[edges[a - 1] : edges[a]]):
                a -= 1
            elif b < len(edges) - 1 and ok(edges[a], edges[b + 1]) and not _is_filler(text[edges[b] : edges[b + 1]]):
                b += 1
            else:
                break
        c = candidate(edges[a], edges[b])
        return c, text.find(c, edges[a])
    return "", -1


def _window_start(text, pos, n=6):
    """Start of the n-th word before pos, or 0 when there are fewer."""
    starts = [m.start() for m in WORD.finditer(text[:pos])]
    return starts[-n] if len(starts) >= n else 0


def find_entity(entity, span, hyp, possessive, accepts, search):
    """(rendering, "aligned" | "search", start in hyp), or ("", "", -1) when not found."""
    if span:
        rendering, offset = best_rendering(hyp[span[0] : span[1]], entity, possessive, accepts)
        if rendering:
            return rendering, "aligned", span[0] + offset
    for m in search.finditer(hyp) if search else ():  # every listed rendering, until one fits its context
        start = _window_start(hyp, m.start())
        window = hyp[start : m.end() + 4 * len(entity["entity"]) + 30]
        rendering, offset = best_rendering(window, entity, possessive, accepts)
        if rendering:
            return rendering, "search", start + offset
    return "", "", -1


# ── Scoring ──────────────────────────────────────────────────────────────────


def score_clip(reference, prediction, entities):
    """(verdicts, map-normalized transcript): one verdict per entity, strict and relaxed."""
    hyp = clean(prediction).lower()
    position = {e["entity_id"]: _find_word(reference, e["entity"]) for e in entities}
    entities = sorted(entities, key=lambda e: (position[e["entity_id"]] < 0, position[e["entity_id"]]))  # reading order
    spans = spans_for(reference, hyp, entity_ranges(reference, [e["entity"] for e in entities])) if hyp else []
    verdicts, replacements = [], []
    for entity, span in zip(entities, spans or [None] * len(entities)):
        possessive = bool(re.search(re.escape(entity["entity"]) + r"['’]s\b", reference))

        def strict(c, keys=entity["strict"]):
            return strict_key(c) in keys

        def relaxed(c, keys=entity["strict"], extra=entity["relaxed"]):
            return strict_key(c) in keys or variant_key(c) in extra

        rendering, found_by, start = find_entity(entity, span, hyp, possessive, strict, entity["strict_search"])
        relaxed_rendering, relaxed_found_by = rendering, found_by
        if not rendering and entity["relaxed"]:
            relaxed_rendering, relaxed_found_by, _ = find_entity(
                entity, span, hyp, possessive, relaxed, entity["relaxed_search"]
            )
        if rendering:
            replacements.append((start, start + len(rendering), entity["entity"].lower()))
        verdicts.append({
            "entity_id": entity["entity_id"],
            "entity": entity["entity"],
            "type": entity["form"],
            "correct": bool(rendering),
            "found_by": found_by,
            "rendering": rendering,
            "correct_relaxed": bool(relaxed_rendering),
            "found_by_relaxed": relaxed_found_by,
            "rendering_relaxed": relaxed_rendering,
        })  # fmt: skip
    normalized, last = hyp, len(hyp) + 1
    for a, b, written in sorted(replacements, reverse=True):
        if b <= last:  # renderings never overlap; a later one inside an earlier one is skipped
            normalized = normalized[:a] + written + normalized[b:]
            last = a
    return verdicts, normalized


def clip_of(row):
    """(clip id, sentence id, accent) of a manifest row; the runner writes the dataset's id as audio_filepath."""
    clip_id = Path(str(row.get("audio_filepath") or "")).stem
    sentence_id, _, accent = clip_id.partition("_")
    if not sentence_id or not accent:
        raise ValueError(f"No clip id in audio_filepath {row.get('audio_filepath')!r}: the runner must write the "
                         "dataset's id (e.g. S0013_us).")  # fmt: skip
    return clip_id, sentence_id, accent


def map_normalize(manifest, maps_folder):
    """Copy of the manifest rows with every strictly correct entity rendering replaced by the entity as written in
    the reference, so that the WER counts recognition errors, not the formatting of entities."""
    entities = load_maps(maps_folder)
    return [
        {**row, "pred_text": score_clip(row["text"], row.get("pred_text") or "", entities[clip_of(row)[1]])[1]}
        for row in manifest
    ]


def _summary(clips):
    verdicts = [v for clip in clips for v in clip["entities"]]
    pct = lambda n, d: round(100 * n / d, 2) if d else None  # noqa: E731
    correct = sum(v["correct"] for v in verdicts)
    return {
        "entity_accuracy": pct(correct, len(verdicts)),
        "entity_accuracy_relaxed": pct(sum(v["correct_relaxed"] for v in verdicts), len(verdicts)),
        # Recordings with every entity recovered (%), as VoiceCodeBench reports it.
        "task_success_rate": pct(sum(all(v["correct"] for v in c["entities"]) for c in clips), len(clips)),
        "task_success_rate_relaxed": pct(
            sum(all(v["correct_relaxed"] for v in c["entities"]) for c in clips), len(clips)
        ),
        "correct_entities": correct,
        "total_entities": len(verdicts),
        "clip_count": len(clips),
    }


def score_manifest(manifest, maps_folder, num_workers=None):
    """Entity Accuracy, task success rate and map-normalized WER, overall, per accent and per entity type."""
    from .eval_utils import score_manifests

    entities = load_maps(maps_folder)
    clips, normalized_rows, seen = [], [], set()
    for row in manifest:
        clip_id, sentence_id, accent = clip_of(row)
        if clip_id in seen:
            raise ValueError(f"Duplicate clip {clip_id} in the manifest.")
        if sentence_id not in entities:
            raise ValueError(f"The entity map has no sentence {sentence_id} (clip {clip_id}).")
        seen.add(clip_id)
        verdicts, normalized = score_clip(row["text"], row.get("pred_text") or "", entities[sentence_id])
        clips.append({"id": clip_id, "sentence_id": sentence_id, "accent": accent, "entities": verdicts})
        normalized_rows.append({**row, "pred_text": normalized})
    if not clips:
        raise ValueError("The manifest has no rows.")

    accents = [a for a in ACCENTS if any(c["accent"] == a for c in clips)]
    accents += sorted({c["accent"] for c in clips} - set(accents))
    by_accent_rows = [[r for r, c in zip(normalized_rows, clips) if c["accent"] == a] for a in accents]
    scores = score_manifests([normalized_rows] + by_accent_rows, num_workers=num_workers)

    by_type = defaultdict(list)
    for v in (v for c in clips for v in c["entities"]):
        by_type[v["type"]].append(v)
    return {
        # Every sentence of the map read in every accent.
        "complete_test_split": seen == {f"{sid}_{accent}" for sid in entities for accent in ACCENTS},
        **_summary(clips),
        "wer": scores[0]["wer"],
        "rtfx": scores[0]["rtfx"],
        "by_accent": {
            a: {**_summary([c for c in clips if c["accent"] == a]), "wer": score["wer"]} for a, score in zip(accents, scores[1:])
        },
        "by_type": {
            t: {
                "entity_accuracy": round(100 * sum(v["correct"] for v in vs) / len(vs), 2),
                "entity_accuracy_relaxed": round(100 * sum(v["correct_relaxed"] for v in vs) / len(vs), 2),
                "total_entities": len(vs),
            }
            for t, vs in sorted(by_type.items())
        },
        "clips": clips,
    }


def main():
    parser = argparse.ArgumentParser(description="Score a Voice Arena Entity results manifest.")
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--maps", type=Path, help="folder with the entity maps (default: from the manifest name)")
    parser.add_argument("--output", type=Path, help="default: <manifest>.entity.json")
    args = parser.parse_args()

    from .eval_utils import read_manifest

    maps_folder = args.maps or dataset_maps(args.manifest.name)
    if maps_folder is None:
        raise SystemExit(f"Not a Voice Arena Entity result: {args.manifest.name} (pass --maps).")
    report = score_manifest(read_manifest(args.manifest), maps_folder)
    report["manifest"] = str(args.manifest)
    output = args.output or args.manifest.with_suffix(".entity.json")
    output.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    print(f"{'':<14} {'entity acc.':>11} {'relaxed':>8} {'all correct':>11} {'WER':>7}")
    for name, s in [("all", report), *report["by_accent"].items()]:
        print(f"{name:<14} {s['entity_accuracy']:10.2f}% {s['entity_accuracy_relaxed']:7.2f}% "
              f"{s['task_success_rate']:10.2f}% {s['wer']:6.2f}%")  # fmt: skip
    if not report["complete_test_split"]:
        print("PARTIAL: not every sentence was scored in every accent.")
    print(f"Saved to {output}")


if __name__ == "__main__":
    main()
