from __future__ import annotations

import logging
import os
import random
from datetime import datetime
from pathlib import Path
from typing import ClassVar, Iterable, NotRequired, Self, TypeAlias, TypedDict

from label_studio_sdk import ActionsEnum, Client, LastActionEnum
import spacy
from label_studio_ml.model import LabelStudioMLBase
from spacy.cli.train import train
from spacy.tokens import DocBin, Doc
from tokenizer import customize_tokenizer

# Constants

# GPU ID's to use. -1 means use the CPU
TRAIN_GPU_ID = -1
PREDICTION_GPU_ID = -1

# Fraction of data to use for evaluation
EVAL_SPLIT = 0.15

# Batch size for predictions
PREDICTION_BATCH_SIZE = 16

# Score threshold for a category to be accepted
TEXTCAT_SCORE_THRESHOLD = 0.5

# Multiple categories per doc?
TEXTCAT_MULTI = False

# Assign annotation groups to spacy components
LABEL_CONFIG: dict[str, list[str]] = {"ner": [], "spancat": ["label"], "textcat": []}

# SpanGroup key to use for the spancat spans
SPANCAT_KEY = "sc"

# END constants

logger = logging.getLogger(__name__)
logger.setLevel(logging.DEBUG)


JsonDict: TypeAlias = """dict[
    str, JsonDict | None | int | str | bool | list[JsonDict | None | int | str | bool]
]"""


class Annotation(TypedDict):
    id: NotRequired[int]
    result: list[JsonDict]
    created_username: NotRequired[str]
    created_ago: NotRequired[str]
    completed_by: NotRequired[JsonDict]
    task: NotRequired[JsonDict]
    was_cancelled: NotRequired[bool]
    ground_truth: NotRequired[bool]
    created_at: NotRequired[str]
    updated_at: NotRequired[str]
    draft_created_at: NotRequired[str]
    lead_time: NotRequired[float]
    import_id: NotRequired[int | None]
    last_action: NotRequired[LastActionEnum | None]
    bulk_created: NotRequired[bool]
    project: NotRequired[int]
    updated_by: NotRequired[int]
    parent_annotation: NotRequired[int | None]
    parent_prediction: NotRequired[int | None]
    last_created_by: NotRequired[int | None]


class Task(TypedDict):
    id: NotRequired[int]
    data: JsonDict
    annotations: NotRequired[list[Annotation]]
    predictions: NotRequired[list[Annotation]]


class SpacyModel(LabelStudioMLBase):
    TRAIN_EVENTS: ClassVar[list[ActionsEnum]] = ["START_TRAINING"]
    LABEL_STUDIO_HOST: ClassVar[str] = (
        f"http://localhost:{os.environ['LABEL_STUDIO_PORT']}"
    )
    LABEL_STUDIO_TOKEN = os.environ["LABEL_STUDIO_USER_TOKEN"]

    def __init__(self: Self, **kwargs):
        super(SpacyModel, self).__init__(**kwargs)

        self.model = self.load()
        self.model_version = (
            self.train_output["checkpoint"]
            if "checkpoint" in self.train_output
            else "fallback"
        )

        logger.info("MODEL CHECKPOINT: %s", self.model_version)

    def misc_labels(self: Self) -> dict[str, dict[str, str]]:
        map: dict[str, dict[str, str]] = {}
        from_names: list[str] = [
            name for names in LABEL_CONFIG.values() for name in names
        ]
        for from_name, schema in self.parsed_label_config.items():
            if from_name in from_names:
                continue

            for label in schema["labels"]:
                map[label] = {
                    "from_name": from_name,
                    "to_name": schema["to_name"][0],
                }
        return map

    def ner_labels(self: Self) -> dict[str, dict[str, str]]:
        return self.misc_labels() | label_dict_from_config(
            self.parsed_label_config, LABEL_CONFIG["ner"]
        )

    def spancat_labels(self: Self) -> dict[str, dict[str, str]]:
        return self.misc_labels() | label_dict_from_config(
            self.parsed_label_config, LABEL_CONFIG["spancat"]
        )

    def textcat_labels(self: Self) -> dict[str, dict[str, str]]:
        return self.misc_labels() | label_dict_from_config(
            self.parsed_label_config, LABEL_CONFIG["textcat"]
        )

    def load(self):
        model_dir = Path(__file__).resolve().parent
        fallback_dir = model_dir / "model-best"

        if PREDICTION_GPU_ID > -1:
            spacy.prefer_gpu(gpu_id=PREDICTION_GPU_ID)

        if (
            "model_path" in self.train_output
            and Path(self.train_output["model_path"]).is_dir()
        ):
            return spacy.load(self.train_output["model_path"])
        elif fallback_dir.is_dir():
            return spacy.load(fallback_dir)

        return None

    def predict(self, tasks, **kwargs):
        """This is where inference happens: model returns
        the list of predictions based on input list of tasks
        """
        if not self.model:
            logger.error("model has not been trained yet")
            return {}

        ner_labels = self.ner_labels()
        spancat_labels = self.spancat_labels()
        textcat_labels = self.textcat_labels()
        predictions = []

        docs = self.model.pipe(
            [t["data"]["text"] for t in tasks], batch_size=PREDICTION_BATCH_SIZE
        )
        for doc in docs:
            results = []

            for e in doc.ents:
                config = ner_labels[e.label_]
                results.append(
                    {
                        "from_name": config["from_name"],
                        "to_name": config["to_name"],
                        "type": "labels",
                        "value": {
                            "start": e.start_char,
                            "end": e.end_char,
                            "text": e.text,
                            "labels": [e.label_],
                        },
                    }
                )

            for spancat_key in doc.spans:
                for span in doc.spans[spancat_key]:
                    config = spancat_labels[span.label_]
                    results.append(
                        {
                            "from_name": config["from_name"],
                            "to_name": config["to_name"],
                            "type": "labels",
                            "value": {
                                "start": span.start_char,
                                "end": span.end_char,
                                "text": span.text,
                                "labels": [span.label_],
                            },
                        }
                    )

            choices = [
                choice
                for choice, score in doc.cats.items()
                if score >= TEXTCAT_SCORE_THRESHOLD
            ]
            if len(choices) > 0:
                config = textcat_labels[choices[0]]
                results.append(
                    {
                        "from_name": config["from_name"],
                        "to_name": config["to_name"],
                        "type": "choices",
                        "value": {"choices": choices},
                    }
                )

            predictions.append({"model_version": self.model_version, "result": results})

        return predictions

    def _get_tasks(self: Self, project_id: str) -> list[Task]:
        # download annotated tasks from Label Studio
        client = Client(url=self.LABEL_STUDIO_HOST, api_key=self.LABEL_STUDIO_TOKEN)
        project = client.get_project(project_id)
        tasks = project.get_labeled_tasks()
        return tasks

    def fit(self: Self, _, *, data, **kwargs):
        """This is where training happens: train your model given list of annotations,
        then returns dict with created links and resources
        """
        model_dir = Path(__file__).resolve().parent
        checkpoint_name = datetime.now().strftime("%Y%m%d%H%M%S")
        checkpoint_dir = model_dir / "checkpoints" / checkpoint_name
        config_path = model_dir / "config.cfg"

        train_data_path = checkpoint_dir / "train.spacy"
        dev_data_path = checkpoint_dir / "dev.spacy"
        model_path = checkpoint_dir / "model-best"
        latest_path = model_dir / "latest-model"
        latest_path_tmp = model_dir / "latest-model-tmp"

        checkpoint_dir.mkdir(parents=True, exist_ok=True)

        project_id = data["project"]["id"]
        tasks = self._get_tasks(project_id)
        logger.debug(tasks)

        train_data, dev_data = split_tasks(tasks, EVAL_SPLIT)

        annotations_to_docbin(
            train_data,
            ner_labels=self.ner_labels(),
            spancat_labels=self.spancat_labels(),
            textcat_labels=self.textcat_labels(),
        ).to_disk(train_data_path)

        annotations_to_docbin(
            dev_data,
            ner_labels=self.ner_labels(),
            spancat_labels=self.spancat_labels(),
            textcat_labels=self.textcat_labels(),
        ).to_disk(dev_data_path)

        # try and free GPU memory for training
        if TRAIN_GPU_ID > -1:
            try:
                import gc
                import torch

                self.model = None
                gc.collect()
                torch.cuda.empty_cache()
            except ImportError:
                pass

        train(
            config_path,
            checkpoint_dir,
            use_gpu=TRAIN_GPU_ID,
            overrides={
                "paths.train": train_data_path.__fspath__(),
                "paths.dev": dev_data_path.__fspath__(),
            },
        )

        latest_path_tmp.symlink_to(model_path)
        latest_path_tmp.replace(latest_path)

        return {"model_path": model_path.__fspath__(), "checkpoint": checkpoint_name}


# Helper functions


def label_dict_from_config(config, from_names: list[str]) -> dict[str, dict[str, str]]:
    map: dict[str, dict[str, str]] = {}

    for from_name in from_names:
        schema = config[from_name]
        to_name = schema["to_name"][0]
        labels = schema["labels"]

        for label in labels:
            map[label] = {"from_name": from_name, "to_name": to_name}

    return map


def item_not_cancelled(item) -> bool:
    return item["annotations"][0]["was_cancelled"] != True


def split_tasks(tasks: list[Task], split: float) -> tuple[list[Task], list[Task]]:
    random.shuffle(tasks)

    dev_len = round(len(tasks) * split)
    train_data = tasks[dev_len:]
    dev_data = tasks[:dev_len]

    return train_data, dev_data


def annotations_to_docbin(
    tasks: Iterable[Task], ner_labels, spancat_labels, textcat_labels
):
    nlp = spacy.blank("nb")
    customize_tokenizer(nlp)
    db = DocBin()
    has_textcat = False

    docs = []
    logging.debug(msg=tasks)
    for item in tasks:
        if not item["data"]["text"]:
            continue

        doc = nlp.make_doc(item["data"]["text"])
        annotation = item["annotations"][0]

        for a in annotation["result"]:
            if a["type"] == "labels":
                add_span_to_doc(
                    doc,
                    annotation=a,
                    ner_labels=ner_labels,
                    spancat_labels=spancat_labels,
                )
            elif a["type"] == "choices":
                has_textcat = True
                add_cat_to_doc(doc, a, textcat_labels)

        logger.debug(", ".join(t.text for t in doc))
        docs.append(doc)

    for doc in docs:
        if has_textcat == False or TEXTCAT_MULTI == True or doc_has_one_cat(doc):
            db.add(doc)

    return db


def add_span_to_doc(doc: Doc, annotation, ner_labels, spancat_labels):
    val = annotation["value"]
    label = val["labels"][0]

    if label not in ner_labels and label not in spancat_labels:
        return

    span = doc.char_span(val["start"], val["end"], label=label)

    if span and label in ner_labels:
        doc.ents = tuple(doc.ents) + (span,)

    elif span and label in spancat_labels:
        if SPANCAT_KEY in doc.spans:
            doc.spans[SPANCAT_KEY].append(span)
        else:
            doc.spans[SPANCAT_KEY] = [span]


def add_cat_to_doc(doc: Doc, annotation, label_dict):
    val = annotation["value"]
    selected = val["choices"]

    for choice in label_dict.keys():
        doc.cats[choice] = choice in selected


def doc_has_one_cat(doc: Doc):
    positive_cats = [cat for cat, val in doc.cats.items() if val == True]
    return len(positive_cats) == 1
