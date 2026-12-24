"""Output from the pipeline engine's training step."""

import pandas as pd

from autoxgb.pipelines.engine import PipelineEngine
from autoxgb.pipelines.models import Pipeline, PipelineStatus, PipelineStep, StepType


def test_train_step_reports_snapshot_of_best_params(tmp_path):
    data = pd.DataFrame({"x": range(120), "y": [0] * 60 + [1] * 60})
    pipeline = Pipeline(
        name="one-trial classification",
        steps=[
            PipelineStep(id="load", name="load", step_type=StepType.LOAD_DATA),
            PipelineStep(
                id="split",
                name="split",
                step_type=StepType.SPLIT_DATA,
                config={"target_column": "y"},
                depends_on=["load"],
            ),
            PipelineStep(
                id="train",
                name="train",
                step_type=StepType.TRAIN_MODEL,
                config={"n_trials": 1},
                depends_on=["split"],
            ),
            PipelineStep(
                id="evaluate", name="evaluate", step_type=StepType.EVALUATE, depends_on=["train"]
            ),
        ],
    )

    run = PipelineEngine(output_dir=str(tmp_path)).run(pipeline, {"data": data})

    assert run.status == PipelineStatus.COMPLETED, run.error
    params = run.step_results["train"].output["best_params"]
    trainer_params = run.context["trainer"].best_params
    assert isinstance(params, dict) and params
    assert params == trainer_params
    assert params is not trainer_params
