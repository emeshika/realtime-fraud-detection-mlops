from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest
from mlflow.exceptions import MlflowException
from mlflow.protos.databricks_pb2 import RESOURCE_DOES_NOT_EXIST

from src import train


@pytest.mark.parametrize("candidate, baseline, champion, margin, expected", [
    (0.8, 0.1, 0.7, 0.0, True),
    (0.6, 0.1, 0.7, 0.0, False),
    (0.7, 0.1, 0.7, 0.0, False),
    (0.75, 0.1, 0.625, 0.125, False),
    (0.76, 0.1, 0.625, 0.125, True),
    (0.1, 0.1, None, 0.0, False),
    (0.09, 0.1, None, 0.0, False),
    (0.11, 0.1, None, 0.2, True),
    (0.7, 0.1, np.nan, 0.0, False),
    (0.7, 0.1, 0.7, -0.1, False),
])
def test_promotion_rule(candidate, baseline, champion, margin, expected):
    assert train.decide_registration(candidate, baseline, champion, margin)[0] is expected


@pytest.fixture
def promotion(monkeypatch):
    client = Mock()
    client.get_registered_model.return_value = SimpleNamespace(aliases={"champion": 4})
    champion = Mock()
    champion.predict_proba.return_value = np.array([[0.1, 0.9], [0.9, 0.1]])
    load = Mock(return_value=champion)
    register = Mock(return_value=SimpleNamespace(version="5"))
    log_metric = Mock()
    monkeypatch.setattr(train.mlflow.sklearn, "load_model", load)
    monkeypatch.setattr(train.mlflow, "register_model", register)
    monkeypatch.setattr(train.mlflow, "log_metric", log_metric)
    monkeypatch.setattr(train.mlflow, "set_tag", Mock())
    x_val = object()

    def attempt(candidate=0.8, baseline=0.5):
        cfg = dict(registered_model_name="detector", champion_alias="champion", min_improvement=0)
        return train.promote_candidate(client, cfg, "candidate-uri", x_val, [0, 1],
                                       candidate, baseline, {"decision_threshold": "0.4"})

    return SimpleNamespace(client=client, champion=champion, load=load, register=register,
                           log_metric=log_metric, x_val=x_val, attempt=attempt)


def test_promotion_rescores_champion_on_current_validation(promotion):
    assert promotion.attempt()[0] == "promoted"
    promotion.load.assert_called_once_with("models:/detector/4")
    promotion.champion.predict_proba.assert_called_once_with(promotion.x_val)
    promotion.log_metric.assert_called_once_with("champion_val_pr_auc", 0.5)
    promotion.client.get_run.assert_not_called()
    promotion.register.assert_called_once_with(
        "candidate-uri", "detector", tags={"decision_threshold": "0.4"},
    )
    promotion.client.set_registered_model_alias.assert_called_once_with("detector", "champion", "5")


def test_champion_alias_lookup_preserves_registry_case(promotion):
    promotion.client.get_registered_model.return_value = SimpleNamespace(aliases={"Champion": 4})
    assert train.get_champion_version(promotion.client, "detector", "Champion") == "4"


@pytest.mark.parametrize("registered_model_missing", [False, True])
def test_first_run_still_requires_baseline_win(promotion, registered_model_missing):
    registry = promotion.client.get_registered_model
    registry.return_value = SimpleNamespace(aliases={"other": 4})
    if registered_model_missing:
        registry.side_effect = [
            MlflowException("model absent", error_code=RESOURCE_DOES_NOT_EXIST),
            MlflowException("model absent", error_code=RESOURCE_DOES_NOT_EXIST),
            registry.return_value,
        ]
    assert promotion.attempt(candidate=0.5)[0] == "skipped"
    promotion.client.set_registered_model_alias.assert_not_called()
    assert promotion.attempt()[0] == "promoted"
    promotion.load.assert_not_called()


@pytest.mark.parametrize("failure", ["registry", "load", "score", "registration"])
def test_promotion_fails_closed(promotion, failure):
    if failure == "registry":
        promotion.client.get_registered_model.side_effect = MlflowException("unavailable")
    elif failure == "load":
        promotion.load.side_effect = OSError("unavailable")
    elif failure == "score":
        promotion.champion.predict_proba.side_effect = ValueError("unavailable")
    else:
        promotion.register.side_effect = MlflowException("unavailable")
    decision, reason = promotion.attempt()
    assert decision == "error"
    assert reason
    assert "unavailable" in reason
    promotion.client.set_registered_model_alias.assert_not_called()


def test_promotion_leaves_changed_alias_alone(promotion):
    promotion.client.get_registered_model.side_effect = [
        SimpleNamespace(aliases={"champion": 4}), SimpleNamespace(aliases={"champion": 6}),
    ]
    assert promotion.attempt() == ("skipped", "champion alias changed during promotion")
    promotion.client.set_registered_model_alias.assert_not_called()


def test_threshold_maximizes_f1_across_score_groups():
    assert train.select_threshold([0, 1, 1, 0], [0.95, 0.75, 0.75, 0.1]) == 0.75


def test_threshold_tie_chooses_highest_score():
    assert train.select_threshold([1, 0, 0, 1], [0.9, 0.8, 0.7, 0.6]) == 0.9


def test_bootstrap_is_seeded_and_skips_undefined_samples():
    y, p = [1, 0, 0], [0.6, 0.8, 0.1]
    result = train.bootstrap_test_intervals(y, p, threshold=0.7, seed=42, n_resamples=100)
    assert result == train.bootstrap_test_intervals(y, p, threshold=0.7, seed=42, n_resamples=100)
    assert result["test_fraud_count"] == 1
    assert 0 < result["test_pr_auc_bootstrap_valid"] < result["test_recall_bootstrap_valid"] < 100
    assert 0 <= result["test_pr_auc_ci_low"] < result["test_pr_auc_ci_high"] <= 1
    assert result["test_recall_ci_low"] == result["test_recall_ci_high"] == 0


def test_bootstrap_can_report_no_defined_intervals():
    assert train.bootstrap_test_intervals([0, 0], [0.7, 0.1], 0.5, seed=42) == {
        "test_fraud_count": 0, "test_pr_auc_bootstrap_valid": 0, "test_recall_bootstrap_valid": 0,
    }
