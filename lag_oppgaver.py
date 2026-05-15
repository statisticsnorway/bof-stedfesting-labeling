import json
from pathlib import Path
import re
import duckdb
from spacymodel.typehints import Task, Prediction

N_SAMPLE = 5
SEED = 0.5

query = r"""
WITH 
    uttrek as (
        SELECT 
            situttak.orgnrbed,
            concat_ws(' ', situttak.navn, situttak.karakt) as "bedriftsnavn",
            concat_ws(e'\n', situttak.f_adr1, situttak.f_adr2, situttak.f_adr3) as "oppgitt adresse", 
            stedfestet.gatenavn as "funnet gatenavn", 
            stedfestet.kobling[0:1] as kobling,
            situttak."sn2025_1"[0:4] "næringsgruppe n3",
            regexp_matches("oppgitt adresse", '^(?:c[\/\\.]?o|℅|ved|att)\b|^v[\/\\.]') as "innholder motager",
        FROM
            '/buckets/shared/vof/situttak/vof-situasjonsuttak_data/klargjorte-data/parquet/vof-situasjonsuttak_p2026-01_v1.parquet' 
            AS situttak
        JOIN
            '/buckets/shared/vof/stedfesting/klargjorte-data/parquet/stedfesting-situasjonsuttak_p2026-01_v1.parquet'
            AS stedfestet
            ON situttak.orgnrbed=stedfestet.orgnrbed
        WHERE
            situttak.status = 'B' and situttak.rectype = '2' and (situttak.f_adr1 != '' or situttak.f_adr1 not Null)
    ), ranked as(
        SELECT *,
                ROW_NUMBER() OVER (
                PARTITION BY ("kobling", "næringsgruppe n3", "innholder motager")
                ORDER BY random()
            ) AS rank
        FROM uttrek
    )
SELECT orgnrbed, "oppgitt adresse", "funnet gatenavn", "bedriftsnavn" FROM ranked WHERE rank <= ?
"""

duckdb.execute("SELECT SETSEED(?)", parameters=[SEED])
result = duckdb.execute(query, parameters=[N_SAMPLE])

ls_tasks: list[Task] = []

for rows in result.fetchall():
    orgnrbed = rows[0]
    oppgitt_adresse = rows[1]
    funnet_gatenavn = rows[2]
    bedriftsnavn = rows[3]

    predictions: list[Prediction] = []

    match = funnet_gatenavn and re.search(re.escape(funnet_gatenavn), oppgitt_adresse)
    if match:
        predictions.append(
            {
                "result": [
                    {
                        "type": "labels",
                        "value": {
                            "start": match.start(),
                            "end": match.end(),
                            "labels": ["gatenavn"],
                        },
                        "from_name": "label",
                        "to_name": "text",
                    }
                ],
                "model_version": "pre-annotated"
            }
        )

    ls_tasks.append(
        {
            "data": {
                "text": oppgitt_adresse,
                "ref_id": int(orgnrbed),
                "meta_info": {"bedriftsnavn": bedriftsnavn},
            },
            "predictions": predictions,
        }
    )

print(f"Antall oppgaver er {len(ls_tasks)}")

filpath = Path("/buckets/produkt/inndata/labelstudio-tasks/train.json")
filpath.parent.mkdir(parents=True, exist_ok=True)

with Path(filpath).open("w") as file:
    json.dump(ls_tasks, file, ensure_ascii=False)
