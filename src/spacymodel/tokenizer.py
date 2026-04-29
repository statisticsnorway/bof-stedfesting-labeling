import re
from spacy.util import registry
import spacy.tokenizer


def customize_tokenizer(nlp):
    prefix_re = re.compile(r"""^[\("“‘«‹']""")
    # Splitter av bokstav ved slutten av token, hvis tall forann, slik at husnummer og husbostav blir separte token
    # f.eks 5B -> "5", "B"
    suffix_re = re.compile(
        r"""[\.,;:!?\)"»›”’'`´\\\/]$|(?<=\d)[ABCDEFGHIJKLMNOPQRSTUVWXYZÆØÅabcdefghijklmnopqrstuvwxyzæøå]$"""
    )
    infix_re = re.compile(r"""[\\\/‐-—-&]|(?<=[ABCDEFGHIJKLMNOPQRSTUVWXYZÆØÅ])\.(?=[ABCDEFGHIJKLMNOPQRSTUVWXYZÆØÅ][abcdefghijklmnopqrstuvwxyzæøå])""")
    # Beholder vanlige forkortelser som ett token.
    abr = [
        "p.b.",
        "c.o.",
        "c/o",
        "c\\o",
        "C/O",
        "C\\O",
        "ved.",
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

    rules = {a: [{"ORTH": a}] for a in abr}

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
