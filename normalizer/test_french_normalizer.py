"""French rules of MultilingualNormalizer and the chunked-config lookup.

Run with: python -m pytest normalizer/test_french_normalizer.py
"""

import argparse

import num2words
import pytest

from normalizer import data_utils

normalize = data_utils.ml_normalizer


@pytest.mark.parametrize(
    "written, spoken",
    [
        # Hesitations; "mm" is a word (messieurs, millimètres).
        ("euh ben oui hein", "oui"),
        ("oh là là", "là là"),
        ("mmm bon", "bon"),
        ("12 mm", "douze mm"),
        # Numbers in digits read like the spelled-out form.
        ("97", "quatre vingt dix sept"),
        ("quatre-vingt-dix-sept", "quatre vingt dix sept"),
        # Clock times.
        ("14h30", "quatorze heures trente"),
        ("14H30", "quatorze heures trente"),
        ("14 h 30", "quatorze heures trente"),
        ("1h", "une heure"),
        ("21h", "vingt et une heures"),
        # Elision: kept before a vowel, an h or a number, expanded before a consonant.
        ("l'11 mai", "l onze mai"),
        ("l'onze mai", "l onze mai"),
        ("j'suis là", "je suis là"),
        ("j’suis là", "je suis là"),
        ("j'ai", "j ai"),
        ("l’œuvre", "l œuvre"),
        # Ordinals, percent, titles, compounds.
        ("le 1er mai", "le premier mai"),
        ("le 2e étage", "le deuxième étage"),
        ("10 %", "dix pour cent"),
        ("dix pourcent", "dix pour cent"),
        ("M. Dupont", "m dupont"),
        ("Monsieur Dupont", "m dupont"),
        ("MM. Dupont", "mm dupont"),
        ("Mme Durand", "mme durand"),
        ("madame Durand", "mme durand"),
        ("week-end", "weekend"),
    ],
)
def test_french(written, spoken):
    assert normalize(written, lang="fr") == spoken


@pytest.mark.parametrize("lang, number", [("en", 97), ("ca", 21), ("hu", 2001)])
def test_number_hyphens_kept_outside_french(lang, number):
    spelled = num2words.num2words(number, lang=lang)
    assert "-" in spelled
    assert normalize(str(number), lang=lang) == spelled


def test_chunked_config_is_read_from_the_requested_config():
    eslo = "BrunoHays/eslo-telephony-fr"
    assert not data_utils.is_chunked_dataset(eslo)
    assert not data_utils.is_chunked_dataset(eslo, "default")
    assert data_utils.is_chunked_dataset(eslo, "chunked")
    assert data_utils.is_chunked_dataset("ArtificialAnalysis/Earnings22-Cleaned-AA-chunked")
    # --config_name wins over --dataset (run_eval_ml.py names the repo --dataset).
    args = argparse.Namespace(dataset_path=eslo, dataset=eslo, config_name="chunked")
    assert data_utils.requested_config(args) == "chunked"
    args = argparse.Namespace(dataset_path=eslo, dataset="chunked")
    assert data_utils.requested_config(args) == "chunked"
