"""Direct google/fleurs configs shared by job launchers and scoring."""

# Filipino is "tl" here (ISO 639-1 has no code for it): the launchers read two-letter codes, and num2words takes
# an unknown "fil" for "fi" and writes Finnish numbers.
FLEURS_CONFIGS = {"ur": "ur_pk", "ko": "ko_kr", "ne": "ne_np", "pl": "pl_pl", "tr": "tr_tr", "tl": "fil_ph"}


def manifest_key(dataset, language, pattern="{prefix}_{language}_test"):
    if dataset == "fleurs" and language in FLEURS_CONFIGS:
        return f"{FLEURS_CONFIGS[language]}_test"
    return pattern.format(prefix=dataset, language=language)


def reference_column(dataset, config):
    # Preserve the original casing, punctuation and numbers for prenormalization.
    if dataset == "google/fleurs":
        return "raw_transcription" if config in {"fil_ph", "ko_kr", "ne_np", "pl_pl", "tr_tr"} else "transcription"
    return "text"


if __name__ == "__main__":
    import sys

    print(FLEURS_CONFIGS.get(sys.argv[1], ""))
