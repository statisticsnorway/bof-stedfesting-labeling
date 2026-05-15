from __future__ import annotations

import logging
import os
import random
from datetime import datetime
from pathlib import Path
from typing import ClassVar, Final, Self, cast
from collections.abc import Iterable

from label_studio_sdk import ActionsEnum, Client
from label_studio_sdk.label_interface.objects import PredictionValue
import spacy
from label_studio_ml.model import LabelStudioMLBase
from spacy.cli.train import train
from spacy.tokens import DocBin, Doc, SpanGroup
from spacy.language import Language

from label_studio_ml.response import ModelResponse, SingleTaskPredictions
from .tokenizer import customize_tokenizer
from .typehints import Task
from importlib.resources import files

# Constants

# GPU ID's to use. -1 means use the CPU
TRAIN_GPU_ID: Final[int] = -1
PREDICTION_GPU_ID: Final[int] = -1

# Fraction of data to use for evaluation
EVAL_SPLIT: Final[float] = 0.15

# Batch size for predictions
PREDICTION_BATCH_SIZE: Final[int] = 16

# Score threshold for a category to be accepted
TEXTCAT_SCORE_THRESHOLD: Final[float] = 0.5

# Multiple categories per doc?
TEXTCAT_MULTI: Final[float] = False

# Assign annotation groups to spacy components
LABEL_CONFIG: Final[dict[str, list[str]]] = {"ner": [], "spancat": ["label"], "textcat": []}

# SpanGroup key to use for the spancat spans
SPANCAT_KEY: Final[str] = "sc"

MODEL_DIR: Final[Path] = Path("/buckets/produkt/ml_model/")

# END constants

logger = logging.getLogger(__name__)
logger.setLevel(logging.DEBUG)


class SpacyModel(LabelStudioMLBase):
    TRAIN_EVENTS: ClassVar[list[ActionsEnum]] = ["START_TRAINING"]
    LABEL_STUDIO_HOST: ClassVar[str] = (
        f"http://localhost:{os.environ['LABEL_STUDIO_PORT']}"
    )
    LABEL_STUDIO_TOKEN = os.environ["LABEL_STUDIO_USER_TOKEN"]

    npl_model: Language | None = None

    def setup(self: Self):
        if type(self).npl_model is None:
            self.npl_model = type(self).npl_model = self.load()
        else:
            self.npl_model = type(self).npl_model

        logger.info("MODEL CHECKPOINT: %s", self.model_version)

    def load(self, checkpoint_name: str | None = None) -> Language:
        fallback_dir = (MODEL_DIR / "latest-model").readlink()

        if PREDICTION_GPU_ID > -1:
            spacy.prefer_gpu(gpu_id=PREDICTION_GPU_ID)

        if (
            checkpoint_name is not None
            and (
                model_dir := MODEL_DIR / "checkpoints" / checkpoint_name / "model-best"
            ).is_dir()
        ):
            self.set("model_version", f"{self.__class__.__name__}:{checkpoint_name}")
            return spacy.load(model_dir)

        if fallback_dir.is_dir():
            self.set(
                "model_version", f"{self.__class__.__name__}:{fallback_dir.parent.name}"
            )
            return spacy.load(fallback_dir)

        raise RuntimeError("Model have not been trained yet")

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

    def predict(self, tasks, **kwargs):
        """This is where inference happens: model returns
        the list of predictions based on input list of tasks
        """
        ner_labels = self.ner_labels()
        spancat_labels = self.spancat_labels()
        textcat_labels = self.textcat_labels()
        predictions: list[SingleTaskPredictions] = []

        docs = self.npl_model.pipe(
            [t["data"]["text"] for t in tasks], batch_size=PREDICTION_BATCH_SIZE
        )

        for doc in docs:
            task_predictions: list[PredictionValue] = []
            logger.debug(",".join(token.text for token in doc))

            if doc.ents:
                results= []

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

                task_predictions.append(PredictionValue(result=results, model_version=self.model_version))

            for spancat_key in doc.spans:
                
                spangroup = cast(SpanGroup, doc.spans[spancat_key])
                results= []

                if not len(spangroup):
                    continue

                for span in spangroup:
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

                score = spangroup.attrs["scores"].mean()
                task_predictions.append(PredictionValue(result=results, score=score, model_version=self.model_version))

            choices = [
                (choice, score)
                for choice, score in doc.cats.items()
                if score >= TEXTCAT_SCORE_THRESHOLD
            ]
            if len(choices) > 0:
                choice, score = choices[0]
                config = textcat_labels[choice]
                results = [
                    {
                        "from_name": config["from_name"],
                        "to_name": config["to_name"],
                        "type": "choices",
                        "value": {"choices": choices},
                    }
                ]

                task_predictions.append(
                    PredictionValue(result=results, score=score, model_version=self.model_version)
                )

            predictions.append(task_predictions)

        return ModelResponse(predictions=predictions, model_version=self.model_version)

    def _get_tasks(self: Self, project_id: str) -> list[Task]:
        # download annotated tasks from Label Studio
        client = Client(url=self.LABEL_STUDIO_HOST, api_key=self.LABEL_STUDIO_TOKEN)
        project = client.get_project(project_id)
        tasks = project.get_labeled_tasks()
        return tasks

    def fit(self: Self, event, context, **kwargs):
        """This is where training happens: train your model given list of annotations,
        then returns dict with created links and resources
        """
        if event not in self.TRAIN_EVENTS:
            return

        checkpoint_name = datetime.now().strftime("%Y%m%d%H%M%S")
        checkpoint_dir = MODEL_DIR / "checkpoints" / checkpoint_name
        config_path = files(__package__) / "config.cfg"

        train_data_path = checkpoint_dir / "train.spacy"
        dev_data_path = checkpoint_dir / "dev.spacy"
        model_path = checkpoint_dir / "model-best"
        latest_path = MODEL_DIR / "latest-model"
        latest_path_tmp = MODEL_DIR / "latest-model-tmp"

        checkpoint_dir.mkdir(parents=True, exist_ok=True)

        project_id = context["project"]["id"]
        tasks = self._get_tasks(project_id)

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

        self.npl_model = type(self).npl_model = self.load()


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
