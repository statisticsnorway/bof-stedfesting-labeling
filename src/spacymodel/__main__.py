import datetime
from importlib.resources import files

from spacy.cli.train import train
import shutil

from spacymodel.model import MODEL_DIR

def retrain() -> None:
    config_path = files(__package__) / "config.cfg"

    checkpoint_name = datetime.datetime.now().strftime("%Y%m%d%H%M%S")

    latest_data = (MODEL_DIR / "latest-model").readlink().parent
    checkpoint_dir = MODEL_DIR / "checkpoints" / checkpoint_name
    checkpoint_dir.mkdir(parents=True, exist_ok=True)

    train_data_path = latest_data / "train.spacy"
    dev_data_path = latest_data / "dev.spacy"

    shutil.copy(train_data_path, checkpoint_dir / train_data_path.name)
    shutil.copy(dev_data_path, checkpoint_dir / dev_data_path.name)

    model_path = checkpoint_dir / "model-best"
    latest_path = MODEL_DIR / "latest-model"
    latest_path_tmp = MODEL_DIR / "latest-model-tmp"

    checkpoint_dir.mkdir(parents=True, exist_ok=True)

    train(
        config_path,
        checkpoint_dir,
        overrides={
            "paths.train": train_data_path.__fspath__(),
            "paths.dev": dev_data_path.__fspath__(),
        },
    )

    latest_path_tmp.symlink_to(model_path)
    latest_path_tmp.replace(latest_path)



if __name__ == "__main__":
    retrain()

