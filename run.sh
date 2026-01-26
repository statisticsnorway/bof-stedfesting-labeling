cp ./.env /home/onyxia/.local/share/label-studio/.env
poetry run label-studio start -p 8081
poetry run label-studio-ml init my_ml_backend
poetry run label-studio-ml start my_ml_backend -p 9091 
