import runpy
from pathlib import Path

import automl.data_loader as data_loader_module
import automl.trainer as trainer_module
import pytest


def test_normal_application_entrypoint_uses_proposed_mode(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    captured: dict[str, object] = {}

    class FakeLoader:
        def __init__(self, path: str) -> None:
            self.path = path

        def load_data(self) -> object:
            return object()

    class FakeTrainer:
        def __init__(self, data: object, **kwargs: object) -> None:
            captured["algorithm_mode"] = kwargs["algorithm_mode"]

        def run(self) -> dict[str, str]:
            return {"status": "stubbed"}

    monkeypatch.setattr(data_loader_module, "DataLoader", FakeLoader)
    monkeypatch.setattr(trainer_module, "AutoMLTrainer", FakeTrainer)

    app_path = Path(__file__).resolve().parents[1] / "app.py"
    runpy.run_path(str(app_path), run_name="__main__")

    assert captured["algorithm_mode"] == "proposed"
