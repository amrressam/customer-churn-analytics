import numpy as np
import pytest

from src.explainability import FEATURE_LABELS, ChurnExplainer


@pytest.fixture(scope="module")
def explainer(artifact):
    return ChurnExplainer(artifact)


@pytest.mark.parametrize("customer", ["valid_customer", "high_risk_customer", "low_risk_customer"])
def test_explanation_adds_up_to_the_model_prediction(explainer, artifact, to_df, request, customer):
    df = to_df(request.getfixturevalue(customer))
    result = explainer.explain(df)
    model_probability = artifact["model"].predict_proba(df)[0, 1]
    assert result["probability"] == pytest.approx(model_probability, abs=1e-9)
    total = result["base_value"] + result["contributions"]["contribution"].sum()
    assert total == pytest.approx(np.log(model_probability / (1 - model_probability)), abs=1e-9)


def test_one_row_per_original_feature_with_readable_names(explainer, feature_columns, to_df,
                                                          valid_customer):
    table = explainer.explain(to_df(valid_customer))["contributions"]
    assert sorted(table["feature"]) == sorted(feature_columns)
    assert len(table) == 19
    assert set(table["label"]) == {FEATURE_LABELS[f] for f in feature_columns}
    # No encoded names such as "categorical__Contract_One year" leak into the output.
    assert not table["label"].str.contains("__").any()


def test_customer_values_are_displayed_as_entered(explainer, to_df, high_risk_customer):
    table = explainer.explain(to_df(high_risk_customer))["contributions"].set_index("feature")
    assert table.loc["Contract", "value"] == "Month-to-month"
    assert table.loc["SeniorCitizen", "value"] == "Yes"
    assert table.loc["MonthlyCharges", "value"] == "$95.00"


def test_contributions_sorted_and_directions_match_sign(explainer, to_df, high_risk_customer):
    table = explainer.explain(to_df(high_risk_customer))["contributions"]
    impacts = table["contribution"].abs().to_numpy()
    assert (impacts[:-1] >= impacts[1:]).all()
    increases = table["contribution"] >= 0
    assert (table.loc[increases, "direction"] == "Increases churn risk").all()
    assert (table.loc[~increases, "direction"] == "Decreases churn risk").all()


def test_high_risk_drivers_are_sensible(explainer, to_df, high_risk_customer):
    table = explainer.explain(to_df(high_risk_customer))["contributions"].set_index("feature")
    assert table.loc["Contract", "contribution"] > 0      # month-to-month raises risk
    assert table.loc["tenure", "contribution"] > 0        # 1 month tenure raises risk


def test_explaining_multiple_rows_is_rejected(explainer, to_df, valid_customer):
    import pandas as pd
    df = pd.concat([to_df(valid_customer)] * 2)
    with pytest.raises(ValueError):
        explainer.explain(df)
