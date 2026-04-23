
cat <<- EOF >> ~/.bashrc

export DJANGO_DB="default"
export POSTGRE_NAME="bof-stedfesting"
export POSTGRE_USER="bof-stedfesting-developers@dapla-group-sa-p-ye.iam"
export POSTGRE_PASSWORD=
export POSTGRE_PORT=5432
export POSTGRE_HOST="localhost"

export LABEL_STUDIO_PORT=9090
export LABEL_STUDIO_HOST="${VSCODE_PROXY_URI/\{\{port\}\}\//${LABEL_STUDIO_PORT}}"
export LABEL_STUDIO_USERNAME="${DAPLA_USER}"
export LABEL_STUDIO_PASSWORD="labelstudio"
export LABEL_STUDIO_DATABASE="postgresql"
export LABEL_STUDIO_USER_TOKEN="OjjD49xqA0XeV9U"
export LABEL_STUDIO_ENABLE_LEGACY_API_TOKEN=True
export CSRF_TRUSTED_ORIGINS="${VSCODE_PROXY_URI/\/proxy\/\{\{port\}\}\//}"
export SSRF_PROTECTION_ENABLED="true"
export EXPERIMENTAL_FEATURES=1
EOF

source ~/.bashrc

tmux -c "poetry run label-studio start Adresser" &
tmux -c "poetry run label-studio-ml start my_ml_backend -p 9091" &
