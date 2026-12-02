from src.eval.metrics import bin_accuracy, bootstrap_ci, gender_accuracy, group_metrics


def test_bin_accuracy_maps_age_to_fairface_bins():
    assert bin_accuracy([24.0], ["20-29"]) == 1.0
    assert bin_accuracy([24.0], ["30-39"]) == 0.0
    assert bin_accuracy([75.0, 71.0], ["70+", "70+"]) == 1.0
    assert bin_accuracy([75.0, 60.0], ["more than 70", "more than 70"]) == 0.5  # real FairFace spelling
    assert bin_accuracy([29.9, 30.0], ["20-29", "30-39"]) == 1.0  # bins are [lo, hi+1)


def test_gender_accuracy_ignores_case():
    assert gender_accuracy(["male", "female", "male"], ["Male", "Female", "Female"]) == 2 / 3


def test_group_metrics_splits_by_group():
    recs = [
        {"race": "A", "pred_age": 24.0, "true_bin": "20-29", "pred_gender": "male", "true_gender": "Male"},
        {"race": "A", "pred_age": 40.0, "true_bin": "20-29", "pred_gender": "male", "true_gender": "Male"},
        {"race": "B", "pred_age": 5.0, "true_bin": "0-2", "pred_gender": "male", "true_gender": "Female"},
    ]
    out = group_metrics(recs, "race")
    assert out["A"]["n"] == 2 and out["A"]["gender_acc"] == 1.0 and out["A"]["bin_acc"] == 0.5
    assert out["B"]["n"] == 1 and out["B"]["gender_acc"] == 0.0 and out["B"]["bin_acc"] == 0.0


def test_bootstrap_ci_is_seeded_and_brackets_mean():
    vals = [1.0, 0.0, 1.0, 1.0, 0.0, 1.0, 1.0, 1.0]
    lo, hi = bootstrap_ci(vals, n_boot=500, seed=0)
    assert (lo, hi) == bootstrap_ci(vals, n_boot=500, seed=0)
    assert lo <= sum(vals) / len(vals) <= hi
