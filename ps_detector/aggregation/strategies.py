# ps_detector/aggregation/strategies.py
import numpy as np


def strategy_log_odds(patch_probs, decision_threshold, prior_log_odds, weighting_scheme):
    """Aggregates patch probabilities using the log-odds method."""
    if patch_probs.size == 0: return 0, 0.5

    epsilon = 1e-9
    clipped_probs = np.clip(patch_probs, epsilon, 1.0 - epsilon)
    log_odds = np.log(clipped_probs / (1.0 - clipped_probs))

    if weighting_scheme == 'average':
        aggregated_log_odds = np.mean(log_odds)
    elif weighting_scheme == 'p_weighted':
        weights = clipped_probs
        aggregated_log_odds = np.sum(weights * log_odds) / (np.sum(weights) + epsilon)
    elif weighting_scheme == 'sum':
        aggregated_log_odds = np.sum(log_odds)
    else:
        raise ValueError(f"Unknown weighting scheme: {weighting_scheme}")

    final_log_odds = aggregated_log_odds + prior_log_odds
    final_prob = 1.0 / (1.0 + np.exp(-final_log_odds))

    prediction = 1 if final_prob > decision_threshold else 0
    return prediction, float(final_prob)


def strategy_geom_mean(patch_probs, decision_threshold):
    """Aggregates by calculating the joint probability assuming independence, using geometric mean."""
    if patch_probs.size == 0: return 0, 0.0

    epsilon = 1e-9
    # Probability of all patches being REAL
    prob_all_real = np.exp(np.mean(np.log(1.0 - np.clip(patch_probs, 0.0, 1.0 - epsilon))))
    # Probability of at least one patch being FAKE
    final_prob = 1.0 - prob_all_real

    prediction = 1 if final_prob > decision_threshold else 0
    return prediction, float(final_prob)


def strategy_abnormal_focus(patch_probs, high_confidence_threshold, mid_confidence_threshold_low,
                            min_mid_confidence_patches):
    """Focuses on highly confident or clusters of moderately confident patches."""
    if patch_probs.size == 0: return 0, 0.0

    max_prob = np.max(patch_probs)

    # Rule 1: A single, very confident patch triggers detection.
    if max_prob > high_confidence_threshold:
        return 1, float(max_prob)

    # Rule 2: A cluster of moderately confident patches triggers detection.
    mid_confidence_patches = patch_probs[patch_probs >= mid_confidence_threshold_low]
    if len(mid_confidence_patches) >= min_mid_confidence_patches:
        return 1, float(np.mean(mid_confidence_patches))

    # Otherwise, no detection. Report the max probability for informational purposes.
    return 0, float(max_prob)


def strategy_ensemble(patch_probs, all_strategies_predictions, recall_strategy_name, precision_strategy_name,
                      f1_strategy_name, voting_threshold, ensemble_decision_threshold, precision_weight):
    """Ensemble strategy based on voting and weighted probability fusion."""

    pred_recall, prob_recall = all_strategies_predictions.get(recall_strategy_name, (0, 0.0))
    pred_precision, prob_precision = all_strategies_predictions.get(precision_strategy_name, (0, 0.0))
    pred_f1, prob_f1 = all_strategies_predictions.get(f1_strategy_name, (0, 0.0))

    votes_for_ps = int(pred_recall == 1) + int(pred_precision == 1) + int(pred_f1 == 1)

    final_prediction = 1 if votes_for_ps >= voting_threshold else 0

    # Fuse probabilities for reporting
    # A simple weighted average of the precision and recall strategies
    final_reported_prob = (prob_precision * precision_weight) + (prob_recall * (1.0 - precision_weight))

    # The prediction can also be based on this fused probability
    # final_prediction = 1 if final_reported_prob > ensemble_decision_threshold else 0

    return final_prediction, float(np.clip(final_reported_prob, 0.0, 1.0))

