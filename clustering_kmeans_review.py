"""K-Means review corrections: reproducible tuning and honest evaluation.

Run from project root after preprocessing and cohort preparation:
    python clustering_kmeans_review.py --stage tune
    python clustering_kmeans_review.py --stage evaluate

This script reads TRAIN and VALIDATION matrices only; it does not open test
bookings or cancellation outcomes. Existing K-Means outputs are never replaced.
"""

from __future__ import annotations

import argparse
from itertools import combinations
from pathlib import Path
from time import perf_counter
import json
import hashlib

import joblib
import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment
from sklearn.cluster import KMeans
from sklearn.metrics import (
    adjusted_rand_score,
    calinski_harabasz_score,
    davies_bouldin_score,
    silhouette_score,
)

from clustering_evaluation import (
    DEFAULT_OUT as COHORT_DIR,
    load_and_check_cohorts,
    load_train_validation,
    full_silhouette_chunked,
)

OUT = Path("outputs/clustering_kmeans/review_fixes")
ORIGINAL_K3 = Path("outputs/clustering_kmeans/k_search/models/kmeans_k3.joblib")
ORIGINAL_K6 = Path("outputs/clustering_kmeans/k_search/models/kmeans_k6.joblib")
ALT_30_70_K6 = Path("outputs/clustering_kmeans/representation_sensitivity/models/numerical_30_70_k6.joblib")

K_GRID = (4, 6, 8)
INIT_GRID = ("k-means++", "random")
N_INIT_GRID = (1, 10, 20)
SEEDS = (42, 7, 21)
RANDOM_STATE = 42
MIN_SEED_ARI = 0.95
MIN_VALIDATION_CLUSTER_SHARE = 0.025

# These names describe input booking attributes, not identities or travel purpose.
REFERENCE_K6_NAMES = {
    0: "Early group reservations",
    1: "Room-D, mostly online reservations",
    2: "Standard online room-A reservations",
    3: "Short-notice short-stay mixed-channel reservations",
    4: "Offline agency reservations",
    5: "Family bookings with children",
}


def build_model(k: int, init: str, n_init: int, seed: int = RANDOM_STATE) -> KMeans:
    return KMeans(
        n_clusters=k,
        init=init,
        n_init=n_init,
        max_iter=300,
        random_state=seed,
    )


def validate_source():
    x_train, x_val, train_ids, val_ids = load_train_validation()
    cohorts, meta = load_and_check_cohorts(
        COHORT_DIR, x_train, x_val, train_ids, val_ids
    )
    if len(cohorts["common_train_positions"]) != 10_000:
        raise ValueError("Expected frozen 10,000-row common training cohort")
    return x_train, x_val, train_ids, val_ids, cohorts, meta


def write_selection_protocol():
    """Record criteria BEFORE this additional init/n_init search begins.

    The earlier k/representation exploration already happened. This is NOT
    represented as prospective preregistration of the original K-Means search.
    """
    OUT.mkdir(parents=True, exist_ok=True)
    policy = {
        "purpose": "Complete K-Means review adjustments before comparing algorithm families",
        "recorded_stage": (
            "After exploratory k and feature-weight searches; before the additional "
            "init/n_init tuning runs. Do not describe this as pre-registered selection "
            "for prior experiments."
        ),
        "preferred_k_from_previous_experiments": 6,
        "representation": "Original 7 core booking features, 50/50 training-fitted block weighting",
        "search": {
            "k": list(K_GRID),
            "init": list(INIT_GRID),
            "n_init": list(N_INIT_GRID),
            "seed_comparison": list(SEEDS),
            "max_iter": 300,
        },
        "fixed_sample": "Previously saved 2,000 validation source rows",
        "hyperparameter_ranking": (
            "Within k=6, require mean seed ARI >= 0.95 and smallest validation "
            "cluster >= 2.5%; rank eligible settings by fixed-2,000-validation "
            "Silhouette (highest wins), then ARI. Other k are benchmarks, not "
            "retrospectively hidden."
        ),
        "full_validation_check": (
            "Calculate exact all-12,068-row silhouette for original k=3 and selected "
            "k=6 using chunked distances; this is a reporting/confirmation check "
            "and is not used to revise the frozen hyperparameter choice."
        ),
        "train_metric": "Exact silhouette within the fixed 10,000-row train cohort",
        "future_cross_algorithm_rule": (
            "All algorithm comparisons on the fixed common 10,000-row training "
            "cohort must refit each algorithm on that same cohort. Train-fitted "
            "deployable models are scored on full validation separately."
        ),
        "score_note": "Validation scores are model-selection-set results, not independent test results",
        "test_used": False,
    }
    path = OUT / "model_selection_protocol.json"
    if path.exists():
        old = json.loads(path.read_text(encoding="utf-8"))
        if old != policy:
            raise ValueError("Selection protocol changed; review changes explicitly")
    else:
        path.write_text(json.dumps(policy, indent=2), encoding="utf-8")
    return policy


def seed_stability(k, init, n_init, x_train, x_val):
    """ARI compares predictions on the SAME full validation observations."""
    predictions = []
    primary = None
    elapsed = 0.0
    for seed in SEEDS:
        model = build_model(k, init, n_init, seed)
        start = perf_counter()
        model.fit(x_train)
        elapsed += perf_counter() - start
        predictions.append(model.predict(x_val))
        if seed == RANDOM_STATE:
            primary = model
    scores = [adjusted_rand_score(predictions[i], predictions[j])
              for i, j in combinations(range(len(predictions)), 2)]
    return primary, predictions[0], float(np.mean(scores)), elapsed


def map_cluster_names(selected, original, x_train):
    """Match newly trained IDs to the previously interpreted k=6 model.

    Refuse to silently attach existing segment names if correspondence is weak.
    """
    old_labels = original.predict(x_train)
    new_labels = selected.predict(x_train)
    contingency = np.zeros((6, 6), dtype=np.int64)
    np.add.at(contingency, (new_labels, old_labels), 1)
    matched_new, matched_old = linear_sum_assignment(-contingency)
    mapping = {}
    for new_id, old_id in zip(matched_new, matched_old):
        correct = int(contingency[new_id, old_id])
        total = int(contingency[new_id].sum())
        purity = correct / total if total else 0.0
        mapping[str(int(new_id))] = {
            "name": REFERENCE_K6_NAMES[int(old_id)] if purity >= 0.60 else "Review required: mixed segment",
            "reference_cluster": int(old_id),
            "train_cluster_count": total,
            "fraction_matching_reference": purity,
        }
    return mapping


def tuning_stage():
    x_train, x_val, train_ids, val_ids, cohorts, meta = validate_source()
    protocol = write_selection_protocol()
    fixed_sample = cohorts["validation_silhouette_positions"]
    rows = []
    k6_models = {}
    print("Additional K-Means tuning (train + validation only)", flush=True)
    for k in K_GRID:
        for init in INIT_GRID:
            for n_init in N_INIT_GRID:
                model, val_labels, stability, elapsed = seed_stability(
                    k, init, n_init, x_train, x_val
                )
                counts = np.bincount(val_labels, minlength=k)
                sample_labels = val_labels[fixed_sample]
                silhouette = float(silhouette_score(x_val[fixed_sample], sample_labels))
                record = {
                    "k": k,
                    "init": init,
                    "n_init": n_init,
                    "random_state": RANDOM_STATE,
                    "validation_silhouette_fixed_2000": silhouette,
                    "validation_davies_bouldin_full": float(davies_bouldin_score(x_val, val_labels)),
                    "seed_ari_same_validation_rows": stability,
                    "smallest_validation_cluster_pct": float(100 * counts.min() / len(x_val)),
                    "train_inertia": float(model.inertia_),
                    "fit_seconds_three_seeds": float(elapsed),
                    "eligible_k6": bool(
                        k == 6 and stability >= MIN_SEED_ARI
                        and counts.min() / len(x_val) >= MIN_VALIDATION_CLUSTER_SHARE
                    ),
                }
                rows.append(record)
                if k == 6:
                    k6_models[(init, n_init)] = model
                print(
                    f"k={k} init={init:12s} n_init={n_init:2d} "
                    f"sil={silhouette:.4f} ARI={stability:.3f} "
                    f"smallest={record['smallest_validation_cluster_pct']:.2f}%",
                    flush=True,
                )

    table = pd.DataFrame(rows)
    table.to_csv(OUT / "kmeans_init_ninit_search.csv", index=False)
    eligible = table[table["eligible_k6"]].sort_values(
        ["validation_silhouette_fixed_2000", "seed_ari_same_validation_rows"],
        ascending=False,
    )
    if eligible.empty:
        raise RuntimeError("No k=6 configuration passed the frozen selection rule")

    best = eligible.iloc[0].to_dict()
    best_init = str(best["init"])
    best_n_init = int(best["n_init"])
    model = k6_models[(best_init, best_n_init)]
    original = joblib.load(ORIGINAL_K6)
    mapping = map_cluster_names(model, original, x_train)
    output_model = OUT / "kmeans_k6_tuned.joblib"
    joblib.dump(model, output_model)
    model_sha256 = hashlib.sha256(output_model.read_bytes()).hexdigest()
    # Include file location and parameters for inference; names bound to THIS model.
    names_payload = {
        "model_file": output_model.name,
        "model_sha256": model_sha256,
        "k": 6,
        "fit_seed": RANDOM_STATE,
        "selected_hyperparameters": {"init": best_init, "n_init": best_n_init, "max_iter": 300},
        "naming_method": "Hungarian overlap matching to original interpreted k=6 training labels",
        "cluster_names": mapping,
        "warning": "Labels are descriptions of booking variables; review names if matching fraction is low",
    }
    (OUT / "cluster_names.json").write_text(
        json.dumps(names_payload, indent=2), encoding="utf-8"
    )
    best_config = {
        "stage": "kmeans_family_preferred_not_final_cross_algorithm_model",
        "selection_set": "validation, not test",
        "selection_criterion": protocol["hyperparameter_ranking"],
        "k": 6,
        "init": best_init,
        "n_init": best_n_init,
        "max_iter": 300,
        "random_state": RANDOM_STATE,
        "validation_silhouette_fixed_2000": float(best["validation_silhouette_fixed_2000"]),
        "seed_ari": float(best["seed_ari_same_validation_rows"]),
        "smallest_validation_cluster_pct": float(best["smallest_validation_cluster_pct"]),
        "model_path": str(output_model),
    }
    (OUT / "best_config.json").write_text(json.dumps(best_config, indent=2), encoding="utf-8")
    print("Selected k=6 configuration:", best_config, flush=True)
    print("Models and names saved in", OUT.resolve(), flush=True)


def evaluate_model(model, x_train, x_val, train_cohort):
    val_labels = model.predict(x_val)
    train_cohort_labels = model.predict(train_cohort)
    return {
        "train_inertia_full_55548": float(model.inertia_),
        "train_10000_silhouette_exact": float(full_silhouette_chunked(train_cohort, train_cohort_labels)),
        "train_10000_davies_bouldin": float(davies_bouldin_score(train_cohort, train_cohort_labels)),
        "train_10000_calinski_harabasz": float(calinski_harabasz_score(train_cohort, train_cohort_labels)),
        "validation_12068_silhouette_exact": float(full_silhouette_chunked(x_val, val_labels)),
        "validation_12068_davies_bouldin": float(davies_bouldin_score(x_val, val_labels)),
        "validation_12068_calinski_harabasz": float(calinski_harabasz_score(x_val, val_labels)),
        "validation_smallest_cluster_pct": float(
            100 * np.bincount(val_labels, minlength=model.n_clusters).min() / len(x_val)
        ),
        "validation_mean_sq_centroid_dist": float(np.mean(np.min(model.transform(x_val)**2, axis=1))),
    }


def evaluation_stage():
    x_train, x_val, train_ids, val_ids, cohorts, meta = validate_source()
    write_selection_protocol()
    chosen_path = OUT / "kmeans_k6_tuned.joblib"
    config_path = OUT / "best_config.json"
    if not chosen_path.exists() or not config_path.exists():
        raise FileNotFoundError("Run python clustering_kmeans_review.py --stage tune first")
    best = json.loads(config_path.read_text(encoding="utf-8"))
    common = x_train[cohorts["common_train_positions"]]
    original = joblib.load(ORIGINAL_K3)
    selected = joblib.load(chosen_path)
    rows = []
    for name, model in [("baseline_k3", original), ("tuned_k6", selected)]:
        print(f"Exact 10k-train and 12,068-validation Silhouette for {name}...", flush=True)
        start = perf_counter()
        metrics = evaluate_model(model, x_train, x_val, common)
        metrics.update({
            "configuration": name,
            "k": int(model.n_clusters),
            "init": str(model.init),
            "n_init": int(model.n_init),
            "evaluation_seconds": perf_counter() - start,
            "validation_is_selection_set": True,
            "test_used": False,
        })
        rows.append(metrics)
        print(
            f"{name}: train-cohort={metrics['train_10000_silhouette_exact']:.4f} "
            f"full-val={metrics['validation_12068_silhouette_exact']:.4f}",
            flush=True,
        )
    pd.DataFrame(rows).to_csv(OUT / "kmeans_baseline_vs_tuned.csv", index=False)
    (OUT / "full_silhouette_results.json").write_text(
        json.dumps({"results": rows, "test_used": False}, indent=2), encoding="utf-8"
    )

    # If the prior 30/70 model exists, compare both assignments in the SAME
    # original 50/50 feature space over ALL validation bookings, not 2,000.
    if ALT_30_70_K6.is_file():
        other = joblib.load(ALT_30_70_K6)
        alt_input = x_val.copy()
        alt_input[:, :5] *= np.sqrt(0.30 / 0.50)
        alt_input[:, 5:] *= np.sqrt(0.70 / 0.50)
        alt_labels = other.predict(alt_input)
        alt_full = float(full_silhouette_chunked(x_val, alt_labels))
        base_full = float(rows[1]["validation_12068_silhouette_exact"])
        pd.DataFrame([
            {"representation": "original_50_50", "full_validation_fixed_reference_silhouette": base_full},
            {"representation": "numerical_30_70", "full_validation_fixed_reference_silhouette": alt_full},
        ]).to_csv(OUT / "representation_full_validation.csv", index=False)
        print(f"Fixed-ref all-validation: 50/50={base_full:.4f}; 30/70={alt_full:.4f}", flush=True)
        print("No confidence interval was calculated: don't call their difference 'sampling noise'.", flush=True)
    else:
        print("30/70 saved model not found; full representation comparison skipped.", flush=True)

    print("Review adjustments completed. Validation is a selection set, not an unbiased test.")
    print("Saved in:", OUT.resolve())


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--stage", choices=["tune", "evaluate", "all"], default="all")
    args = parser.parse_args()
    if args.stage in ("tune", "all"):
        tuning_stage()
    if args.stage in ("evaluate", "all"):
        evaluation_stage()


if __name__ == "__main__":
    main()
