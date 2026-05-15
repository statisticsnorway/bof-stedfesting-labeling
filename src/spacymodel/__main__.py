import datetime
from importlib.resources import files
import msgspec
from pathlib import Path
from label_studio_sdk._extensions.label_studio_tools.core.label_config import (
    parse_config,
)

from spacy.cli.train import train

from spacymodel.model import (
    EVAL_SPLIT,
    LABEL_CONFIG,
    MODEL_DIR,
    annotations_to_docbin,
    label_dict_from_config,
    split_tasks,
)
from spacymodel.typehints import Task

ANNOTAION_DIR = Path("/buckets/produkt/inndata/labelstudio-annotation")
LABEL_CONFIG_PATH = Path(__file__, "..", "..", "..", "label.xml").resolve()


def read_results(data_path: Path):
    tasks: list[Task] = []
    for filsti in data_path.iterdir():
        annotation = msgspec.json.decode(filsti.read_bytes())
        task = annotation["task"]
        del annotation["task"]
        task["annotations"] = [annotation]
        tasks.append(task)

    return tasks


def retrain() -> None:
    config_path = files(__package__) / "config.cfg"

    checkpoint_name = datetime.datetime.now().strftime("%Y%m%d%H%M%S")
    checkpoint_dir = MODEL_DIR / "checkpoints" / checkpoint_name

    tasks = read_results(ANNOTAION_DIR)
    train_data, dev_data = split_tasks(tasks, EVAL_SPLIT)

    train_data_path = checkpoint_dir / "train.spacy"
    dev_data_path = checkpoint_dir / "dev.spacy"

    labelconfig = parse_config(LABEL_CONFIG_PATH.read_text())

    ner_labels = label_dict_from_config(labelconfig, LABEL_CONFIG["ner"])
    spancat_labels = label_dict_from_config(labelconfig, LABEL_CONFIG["spancat"])
    textcat_labels = label_dict_from_config(labelconfig, LABEL_CONFIG["textcat"])

    checkpoint_dir.mkdir(parents=True, exist_ok=True)

    annotations_to_docbin(
        train_data,
        ner_labels=ner_labels,
        spancat_labels=spancat_labels,
        textcat_labels=textcat_labels,
    ).to_disk(train_data_path)

    annotations_to_docbin(
        dev_data,
        ner_labels=ner_labels,
        spancat_labels=spancat_labels,
        textcat_labels=textcat_labels,
    ).to_disk(dev_data_path)

    model_path = checkpoint_dir / "model-best"
    latest_path = MODEL_DIR / "latest-model"
    latest_path_tmp = MODEL_DIR / "latest-model-tmp"

    train(
        config_path,
        checkpoint_dir,
        overrides={
            "paths.train": train_data_path.__fspath__(),
            "paths.dev": dev_data_path.__fspath__(),
        },
    )

    # latest_path_tmp.symlink_to(model_path)
    # latest_path_tmp.replace(latest_path)


if __name__ == "__main__":
    retrain()
