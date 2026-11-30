"""Neural selectors and neural attribution methods in the frozen benchmark."""
import json


# Keys match result filenames. Values match the original DAG table labels.
NEURAL_METHODS = {
    'lassonet': 'LassoNet', 'cae': 'Concrete Autoencoder', 'fsnet': 'FSNet',
    'deeppink': 'DeepPINK', 'canceloutsigmoid': 'CancelOut (sigmoid)',
    'canceloutsoftmax': 'CancelOut (softmax)', 'Saliency': 'Saliency maps',
    'IG_noMul': 'Integrated gradient', 'DeepLift': 'DeepLift', 'InputXGradient': 'Input × Gradient',
    'SmoothGrad': 'SmoothGrad', 'GuidedBackprop': 'Guided backpropagation',
    'Deconvolution': 'Deconvolution', 'FeatureAblation': 'Feature ablation',
    'FeaturePermutation': 'Feature permutation', 'ShapleyValueSampling': 'Shapley value sampling',
}


REFERENCE_METHODS = {
    'rf': 'Random Forest', 'treeshap': 'TreeSHAP', 'mrmr': 'mRMR',
    'mi': 'Mutual information', 'relief': 'Relief',
}
SYNTHETIC_TASKS = {'xor': ('XOR', 2), 'ring': ('RING', 2), 'ring+xor': ('XOR+RING', 4),
                   'ring+xor+sum': ('XOR+RING+SUM', 6)}


def local_flex_points(root):
    values = {}
    for dim, folder in [(128, root/'docs/研究记录 Research Record/20261128-baseline-repairs/128'),
                        (512, root/'docs/ranking-dashboard/512')]:
        summary = json.loads((folder/'summary.json').read_bytes())
        tasks = summary['lassoflexnet_reimpl_sequential_feasible']['tasks']
        for task, cell in tasks.items():
            assert cell['n'] == 6
            values[task, 'flex', dim] = cell['recall_at_k']
    assert len(values) == 8
    return values
