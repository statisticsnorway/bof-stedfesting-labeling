import re
from spacy.util import registry
import spacy.tokenizer
from spacy.symbols import ORTH, NORM

def customize_tokenizer(nlp):
    prefix_re = re.compile(r"""^[\("“‘«‹']""")
    # Splitter av bokstav ved slutten av token, hvis tall forann, slik at husnummer og husbostav blir separte token
    # f.eks 5B -> "5", "B"
    suffix_re = re.compile(
        r"""[\.,;:!?\)"»›”’'`´\\\/]$|(?<=\d)[ABCDEFGHIJKLMNOPQRSTUVWXYZÆØÅabcdefghijklmnopqrstuvwxyzæøå]$"""
    )
    infix_re = re.compile(
        r"""[\\\/‐-—-&]|(?<=[ABCDEFGHIJKLMNOPQRSTUVWXYZÆØÅ])\.(?=[ABCDEFGHIJKLMNOPQRSTUVWXYZÆØÅ][abcdefghijklmnopqrstuvwxyzæøå])"""
    )

    feilstavleser = {a: [{ORTH: a, NORM: "c/o"}] for a in (
        "c.o.", "co/", "c\\o", "C/O", "C\\O", "CO/"
    )}

    # Beholder vanlige forkortelser som ett token.
    abr = [
        "p.b.",
        "ved.",
        "c/o",
        "att.",
        "att:",
        "v/",
        "v\\",
        "v.",
        "vn.",
        "g.",
        "gt.",
        "e.",
        "rv.",
        "pl.",
        "t.",
        "s.t.",
        "st.",
        "dr.",
        "adv.",
        "ing.",
        "gml.",
    ]

    rules = {a: [{ORTH: a}] for a in abr} | feilstavleser

    # remove a suffix
    tokenizer = spacy.tokenizer.Tokenizer(
        vocab=nlp.vocab,
        rules=rules,
        prefix_search=prefix_re.search,
        suffix_search=suffix_re.search,
        infix_finditer=infix_re.finditer,
    )

    nlp.tokenizer = tokenizer


@registry.callbacks("customize_tokenizer")
def _make_customize_tokenizer():
    return customize_tokenizer
