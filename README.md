# Stedfesting labeling

Dette kodelagret brukes i arbeidet med å trene en maskin læringsmodell til å gjenkjenne og skille mellom ulik informasjon i fritekstadressene fra enhetsregisteret, slik som gatenavnet, husnummeret og bolignummeret. Adressene skal være en besøksadresse og ikke en postadresse men likevel innholder den ofte informasjon om hvilken person eller bedrift et brev skal adresseres til, informasjon vi ønsker å sortere ut.

Labelstudio brukes for å lage treningsdataene, og Spacy bruke som maskinlærings-backend.

## Starte dapla tjenste
Før du kan starte opp en Dapla-tjenenste behøver du tilgang til [tjenestekatalogen "Postgresql PoC"][^1], i tillegg må du ha rollen "developer" i Dapla gruppa bof-stedfesting.

I tjenestekatalogen "Postgresql PoC" kan du start en ny "Vscode-python-cloudsql" tjeneste. Før oppstart må dun endre følgende innstillinger:

![Daplalab tjenste innstillinger for "Vscode-python-cloudsql"](screenshot/daplalab_config.png)

* Tilgangsgruppa må settes til "bof-stedfesting-developer".
* Cloud SQL Proxy må aktiveres og settes til bof-stedfesting-sql-p-0u:europe-north1:bof-stedfesting
* Dette Github repoet må klones inn, og prosjektet må bygges med SSB-project
* Det bør tildeles 32 GB RAM. [16GB RAM er anbefalt for Labelstudio][2]. Det finnes ingen anbefalinger for Spacy, men Spacy kan kjøre fortere med mer resurser tilgjengelig.
* Oppstartskriptet "bof-stedfesting/oppstart" sørger for riktige miljøvariabler for LabelStudio.
* Skal du lage nye oppgaver til Labelstudio, kan du aktivere bøttemontering(nederst på innstillingssiden), og legge til bøttene vof/stedfesting og vof/situttak (øverst på innstillingssiden). LabelStudio kan lese oppgavene fra GCS-bøtte, uten bøttemontering. Slik at hvis oppgavene er ferdig laget, vil tjenesten starte raskere uten.

[^1]: Per april 2026 er databasetilgang forsatt "Prof of concept", men det kan endre seg i fremtiden.

[2]: https://labelstud.io/guide/install_requirements#Server-requirements "LabelStudio server requirements"

## Starte opp Labelstudio
Det har foreløpig ikke lyktes å starte opp Labelsstudio og Spacy-backend fra oppstartsskript. Det må gjøres manuelt etter oppstart av Dapla-tjenesten. For å øke stabiliteten til Labelsstudio når den kjøres oppe på Vscode-tjenesten anbefales det å bruke Tmux.
Åpne terminalvinduet (ctrl+ø), og start en ny Tmux økt.
![alt text](screenshot/tmux.png)

Kjør kommandoen: 
```shell
poetry run poetry run label-studio start Adresser
```

Innlogging er spesielt tungvint.

Gå så til siden "{dapla-tjeneste}.dapla.ssb.no/proxy/9090/user/login" for å logge inn. Bytt ut {dapla-tjeneste} med urlen til din Dapla-tjeneste. Brukernavnet er din SSB e-postadresse, og passordet er "labelstudio".

![alt text](screenshot/labelstudio_login.png)

Etter innloging blir du redirigert til feil side🫤.
Åpne {dapla-tjeneste}.dapla.ssb.no/proxy/9090/ igjen.

Tilbake i VScode er det på tide å starte opp Spacy. Åpne en ny Tmux økt og kjør kommanoden:
```shell
poetry run label-studio-ml start src/my_ml_backend --port 9091
```

## Lage og laste oppgavedata
Labelstudio forventer oppgavene på eget json-format, så første steg er å lage oppgaver til Labelstudio. Python skripet lag_oppgaver leser situasjonsuttaket, tar et utvalg av aktive bedrifter med en for foretningsadresse, og lagrer det på det formatet Labelstudio forventer.
Utvalget er skjevfordelt, slik at flest mulig næringsgrupper er representert, og adresser med adressat er overrepresentert[^3] .  

Oppgavene lagre i fila inndata/labelstudio-tasks/train.json. Neste steg er å lese inn denne fila inn i Labelstudio prosjektet.

Gå til innstillinger til prosjektet "Adresser"
![Skjermbilde](screenshot/labelstudio_load_tasks_1.png)
Trykk på "Add source storage"
![Skjermbilde](screenshot/labelstudio_load_tasks_2.png)
Velg "Google cloud storage"
![Skjermbilde](screenshot/labelstudio_load_tasks_3.png)
Gi kilden et navn ("Adressetekst") og skriv inn navnet på produktbøtta.
![Skjermbilde](screenshot/labelstudio_load_tasks_4.png)
Velg hvilken mappe du vil lese filer fra.
Viktig: buckets prefikset må ikke starte med en slash. ("inndata/" og ikke "/inndata/")
![Skjermbilde](screenshot/labelstudio_load_tasks_5.png)
![Skjermbilde](screenshot/labelstudio_load_tasks_6.png)
Hvis du trykket "save" og ikke "save and sync" i forrige vindu, kan du trykke "sync storage" nå.
![Skjermbilde](screenshot/labelstudio_load_tasks_7.png)


[^3]: For eksempel adresser som innholder tegnene "℅", "v/" eller "att:" Se [Postens sider om adressering](https://www.posten.no/sende/adressering). 
