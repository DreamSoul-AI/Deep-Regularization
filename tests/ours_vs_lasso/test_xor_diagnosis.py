import torch

from experiments.ours_vs_lasso.diagnose_xor_checkpoints import sign_response


def test_sign_panel_distinguishes_xor_from_a_perfect_training_shortcut():
    # The middle column copies the original label. Only the outer pair defines XOR.
    x = torch.tensor([[1., -1., 2.], [-1., 1., 2.], [-1., -1., -2.], [1., 1., -2.]])
    truth = [0, 2]
    labels = x[:, 1] > 0
    xor = sign_response(lambda v: -v[:, 0] * v[:, 2], x, labels, truth)
    shortcut = sign_response(lambda v: v[:, 1], x, labels, truth)
    assert xor['original_correct'] == shortcut['original_correct'] == 1
    assert xor['four_signs_correct'] == xor['all_four_correct'] == xor['flip_one_correct'] == 1
    assert xor['mean_xor_logit_contrast'] == 4
    assert shortcut['four_signs_correct'] == 0.5
    assert shortcut['all_four_correct'] == shortcut['flip_one_correct'] == shortcut['mean_xor_logit_contrast'] == 0
