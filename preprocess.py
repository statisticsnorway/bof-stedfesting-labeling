import re
import spacy
import duckdb
from spacy.tokens import DocBin


query = r"""
WITH 
    uttrekk as (
        SELECT 
            concat_ws(e'\n', situttakk.f_adr1, situttakk.f_adr2, situttakk.f_adr3) as "oppgitt adresse", 
            stedfestet.gatenavn as "funnet gatenavn", 
            stedfestet.kobling[0:1] as kobling,
            situttakk."sn2025_1"[0:4] "næringsgruppe n3",
            regexp_matches("oppgitt adresse", '^(?:c[\/\\.]?o|℅|ved|att)\b|^v[\/\\.]') as "innholder motager",
        FROM
            '/buckets/shared/vof/situttak/vof-situasjonsuttak_data/klargjorte-data/parquet/vof-situasjonsuttak_p2026-01_v1.parquet' 
            AS situttakk
        JOIN
            '/buckets/shared/vof/stedfesting/klargjorte-data/parquet/stedfesting-situasjonsuttak_p2026-01_v1.parquet'
            AS stedfestet
            ON situttakk.orgnrbed=stedfestet.orgnrbed
        WHERE
            situttakk.status = 'B' and situttakk.rectype = '2' 
    ), ranked as(
        SELECT *,
                ROW_NUMBER() OVER (
                PARTITION BY ("kobling", "næringsgruppe n3", "innholder motager")
                ORDER BY random(123)
            ) AS rank
    )
SELECT * FROM ranked WHERE rank <= 5
"""

result = duckdb.query(query)

nlp = spacy.blank("nb")

# the DocBin will store the example documents
db = DocBin()
for rows in result.fetchall():
    orgnrbed = rows[0]
    oppgitt_adresse = rows[0]
    funnet_gatenavn = rows[0]
    doc = nlp.make_doc(oppgitt_adresse)
    doc._.orgnrbed = orgnrbed

    match = re.search(funnet_gatenavn, oppgitt_adresse)
    if match:
        span = doc.char_span(match.start(), match.end(), label="gatenavn")
        ents = []
        doc.ents = ents
    db.add(doc)
db.to_disk("/buckets/inndata/train.spacy")
