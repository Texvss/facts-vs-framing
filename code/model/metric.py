from study.core import macro_f1


def accuracy(truth, predicted):
    if len(truth) != len(predicted):
        raise ValueError('Reference and prediction lengths differ')
    return sum(a == b for a, b in zip(truth, predicted)) / len(truth) if truth else None


def changed_label_rate(triplets):
    if any(len(x) != 3 for x in triplets):
        raise ValueError('Exactly three framed labels per story are required')
    return sum(len(set(x)) > 1 for x in triplets) / len(triplets) if triplets else None
