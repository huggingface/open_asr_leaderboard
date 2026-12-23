"""Direct google/fleurs configs shared by job launchers and scoring."""

FLEURS_CONFIGS = {"ur": "ur_pk", "tr": "tr_tr"}


def manifest_key(dataset, language, pattern="{prefix}_{language}_test"):
    if dataset == "fleurs" and language in FLEURS_CONFIGS:
        return f"{FLEURS_CONFIGS[language]}_test"
    return pattern.format(prefix=dataset, language=language)


def reference_column(dataset, config):
    # Preserve the original casing, punctuation and numbers for prenormalization.
    if dataset == "google/fleurs":
        return "raw_transcription" if config == "tr_tr" else "transcription"
    return "text"


if __name__ == "__main__":
    import sys

    print(FLEURS_CONFIGS.get(sys.argv[1], ""))
