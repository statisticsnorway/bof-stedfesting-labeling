export LABEL_STUDIO_HOST="${VSCODE_PROXY_URI/\{\{port\}\}\//$LABEL_STUDIO_PORT}"
export LABEL_STUDIO_USERNAME="${DAPLA_USER}"
export LABEL_STUDIO_PASSWORD="labelstudio"
export LABEL_STUDIO_USER_TOKEN="OjjD49xqA0XeV9U"
export LABEL_STUDIO_ENABLE_LEGACY_API_TOKEN=True
export CSRF_TRUSTED_ORIGINS="${VSCODE_PROXY_URI/\/proxy\/\{\{port\}\}\//}"
export SSRF_PROTECTION_ENABLED="true"
export EXPERIMENTAL_FEATURES=1

poetry run label-studio init Adresser --label-config ./label.xml
poetry run label-studio start Adresser
poetry run label-studio-ml start my_ml_backend -p 9091 
