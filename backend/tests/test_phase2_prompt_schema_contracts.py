from pathlib import Path

import pytest
from pydantic import ValidationError

from app.agents.gtm_strategy.schemas import GTMStrategyLLMOutput
from app.agents.mvp_recommendation.schemas import MVPRecommendationLLMOutput
from app.agents.swot_risk._phase2_schemas import SWOTRiskLLMOutput

ROOT = Path(__file__).resolve().parents[1]


def _prompt(name: str) -> str:
    return (ROOT / "app" / "prompts" / name).read_text(encoding="utf-8")


def test_valid_swot_and_nested_evidence_refs():
    output = SWOTRiskLLMOutput.model_validate({
        "strengths": [{"finding_id": "s1", "title": "Evidence", "statement": "Observed",
                       "epistemic_type": "evidence_backed",
                       "evidence_refs": {"canonical_source_ids": ["csrc_a"],
                                         "claim_ids": [], "original_source_ids": []}}]
    })
    assert output.strengths[0].evidence_refs.canonical_source_ids == ["csrc_a"]
    assert "nested `evidence_refs`" in _prompt("swot_risk_v1.txt")
    assert "`canonical_source_ids`, `claim_ids`, `original_source_ids`" in _prompt(
        "swot_risk_v1.txt"
    )


def test_valid_mvp_required_nested_fields_and_prompt_contract():
    value = {
        "problem_solution": {
            "problem_statement": "Need",
            "target_user_segment": "Users",
            "proposed_solution": "Tool",
            "solution_rationale": "Test",
            "evidence_refs": {
                "canonical_source_ids": [],
                "claim_ids": [],
                "original_source_ids": [],
            },
        },
        "early_adopter_profile": {
            "segment_name": "Early users",
            "unmet_need": "Need",
            "why_target_first": "Accessible",
        },
        "validation_experiments": [
            {
                "experiment_id": "e1",
                "name": "Test",
                "experiment_type": "other",
                "hypothesis_tested": "H",
                "what_is_tested": "W",
                "method": "M",
                "success_criteria": "S",
                "failure_criteria": "F",
                "primary_metric_name": "M",
            }
        ],
    }
    output = MVPRecommendationLLMOutput.model_validate(value)
    assert output.early_adopter_profile.segment_name == "Early users"
    prompt = _prompt("mvp_recommendation_v1.txt")
    for field in (
        "problem_statement",
        "target_user_segment",
        "proposed_solution",
        "solution_rationale",
        "segment_name",
        "unmet_need",
        "why_target_first",
        "what_is_tested",
    ):
        assert f"`{field}`" in prompt


def test_valid_gtm_launch_has_phase_and_stage():
    output = GTMStrategyLLMOutput.model_validate(
        {
            "launch_strategy": [
                {
                    "phase_id": "p1",
                    "phase": "Prepare pilot",
                    "stage": "pre_launch",
                    "objective": "Learn",
                    "evidence_refs": {
                        "canonical_source_ids": [],
                        "claim_ids": [],
                        "original_source_ids": [],
                    },
                }
            ]
        }
    )
    assert output.launch_strategy[0].phase == "Prepare pilot"
    assert output.launch_strategy[0].stage == "pre_launch"
    prompt = _prompt("gtm_strategy_v1.txt")
    assert "`phase_id`, `phase`, `stage`, and `objective`" in prompt
    assert "`recommended_initial_market`" in prompt


@pytest.mark.parametrize(
    "model,payload",
    [
        (
            SWOTRiskLLMOutput,
            {
                "strengths": [
                    {"title": "x", "statement": "y", "epistemic_type": "evidence_backed"}
                ]
            },
        ),
        (
            MVPRecommendationLLMOutput,
            {"early_adopter_profile": {"segment_name": "x", "unmet_need": "y"}},
        ),
        (
            GTMStrategyLLMOutput,
            {"launch_strategy": [{"phase_id": "p", "stage": "pre_launch", "objective": "o"}]},
        ),
    ],
)
def test_missing_required_nested_fields_rejected(model, payload):
    with pytest.raises(ValidationError):
        model.model_validate(payload)


@pytest.mark.parametrize(
    "model,payload",
    [
        (
            MVPRecommendationLLMOutput,
            {
                "core_features": [
                    {
                        "feature_id": "f",
                        "name": "n",
                        "description": "d",
                        "user_problem_addressed": "p",
                        "priority": "impossible",
                        "rationale": "r",
                    }
                ]
            },
        ),
        (
            GTMStrategyLLMOutput,
            {
                "launch_strategy": [
                    {"phase_id": "p", "phase": "x", "stage": "soon", "objective": "o"}
                ]
            },
        ),
    ],
)
def test_unsupported_enum_values_rejected(model, payload):
    with pytest.raises(ValidationError):
        model.model_validate(payload)
