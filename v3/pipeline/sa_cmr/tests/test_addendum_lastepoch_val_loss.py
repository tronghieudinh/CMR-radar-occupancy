"""Known-answer tests of the validation loss recomputed for the last-epoch comparison."""
import numpy as np

import addendum_lastepoch_val_loss as V


def test_bce_of_zero_logits_is_log_two():
    y = np.array([[1.0, 0.0, 1.0, 0.0]])
    assert abs(V.bce_with_logits(np.zeros((1, 4)), y) - np.log(2)) < 1e-12


def test_unet_loss_adds_weighted_dice_term():
    z, y = np.zeros((1, 4)), np.array([[1.0, 1.0, 0.0, 0.0]])
    # p = 0.5 everywhere: sum(p y) = 1, sum p = 2, sum y = 2 -> dice loss = 1 - 3 / 5 = 0.4
    assert abs(V.val_loss(z, y, 0.6) - (np.log(2) + 0.6 * 0.4)) < 1e-12
    assert abs(V.val_loss(z, y, 0.0) - np.log(2)) < 1e-12


def test_confident_correct_logits_give_a_smaller_loss():
    y = np.array([[1.0, 0.0, 1.0, 0.0]])
    good, bad = np.where(y > 0, 8.0, -8.0), np.where(y > 0, -8.0, 8.0)
    assert V.val_loss(good, y, 0.6) < 0.01 < V.val_loss(bad, y, 0.6)
