
from typing import NotRequired, TypeAlias, TypedDict
from label_studio_sdk import LastActionEnum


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


class Prediction(TypedDict):
    result: list[JsonDict]
    model_version: str

class Task(TypedDict):
    id: NotRequired[int]
    data: JsonDict
    annotations: NotRequired[list[Annotation]]
    predictions: NotRequired[list[Prediction]]

