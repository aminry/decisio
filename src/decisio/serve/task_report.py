# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the decisio project
"""Confusion counts and label metrics for a registered task."""

from collections import Counter, defaultdict

TOP_CONFUSIONS = 5
EXAMPLES_PER_CONFUSION = 5
MIN_LABEL_COUNT = 20


def _rate(correct, n):
    return {"value": correct / n if n else None, "n": n, "too_few": n < MIN_LABEL_COUNT}


def summarize(rows, options=()):
    """Summarize (label, prediction, reference) triples without retaining the input rows."""
    counts = Counter()
    actual = Counter()
    predicted = Counter()
    examples = defaultdict(list)
    for label, prediction, ref in rows:
        pair = label, prediction
        counts[pair] += 1
        actual[label] += 1
        predicted[prediction] += 1
        if label != prediction and len(examples[pair]) < EXAMPLES_PER_CONFUSION:
            examples[pair].append(ref)

    ranked = sorted(counts, key=lambda pair: (-counts[pair], *pair))
    top = [pair for pair in ranked if pair[0] != pair[1]][:TOP_CONFUSIONS]

    def cell(pair):
        label, prediction = pair
        return {"label": label, "predicted": prediction, "count": counts[pair]}

    return {
        "n": actual.total(),
        "confusion_counts": [cell(pair) for pair in sorted(counts)],
        "per_label": [
            {
                "label": label,
                "precision": _rate(counts[label, label], predicted[label]),
                "recall": _rate(counts[label, label], actual[label]),
            }
            for label in sorted(set(options) | actual.keys() | predicted.keys())
        ],
        "top_confusions": [{**cell(pair), "examples": examples[pair]} for pair in top],
    }


def registration_summary(options, labels, predictions, positions):
    """Summarize already-read registration examples by position in the original request."""
    rows = (
        (options[label], options[predicted], position)
        for label, predicted, position in zip(labels, predictions, positions, strict=True)
    )
    return summarize(rows, options)
