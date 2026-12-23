"""Label-only SSL helpers. No true Y input to the Flow confidence interface."""
import torch
from torch.nn import functional as F


@torch.no_grad()
def flow_class_probabilities(model, x, *, steps=32, batch_size=256):
    """Exact marginal of the existing finite Euler categorical sampler.

    Enumerate source states, rather than treating a noisy-label posterior as
    p(Y|X). This is exact for this step-discretized sampler, not a claim about
    the continuous-time flow or probability calibration.
    """
    if x.ndim != 2 or steps < 1 or batch_size < 1 or model.classes < 2:
        raise ValueError('Expected 2-D X, positive steps/batch and at least two classes')
    if not torch.isfinite(x).all():raise ValueError('X must be finite')
    classes=model.classes
    result=x.new_empty((len(x),classes))
    training=model.training;model.eval()
    try:
        for start in range(0,len(x),batch_size):
            block=x[start:start+batch_size];n=len(block)
            state=torch.arange(classes,device=x.device).repeat(n)
            repeated=block.repeat_interleave(classes,dim=0)
            mass=x.new_full((n,classes),1/classes)
            for k in range(steps):
                t=x.new_full((n*classes,1),k/steps)
                posterior=model(repeated,state,t).softmax(-1).reshape(n,classes,classes)
                # K = (1-a) I + a Q; all mass transfers are nonnegative.
                fraction=1/(steps-k)
                mass=(1-fraction)*mass+fraction*torch.bmm(mass[:,None,:],posterior)[:,0,:]
            if not torch.isfinite(mass).all():raise FloatingPointError('Non-finite class probabilities')
            torch.testing.assert_close(mass.sum(-1),torch.ones_like(mass[:,0]),rtol=1e-5,atol=1e-6)
            result[start:start+n]=mass
    finally:
        model.train(training)
    return result


@torch.no_grad()
def confidence_targets(probabilities, threshold=.95, *, validate=True):
    if probabilities.ndim != 2 or probabilities.shape[1] < 2 or not 0<=threshold<=1:
        raise ValueError('Expected class probabilities and threshold in [0,1]')
    if validate:
        if not torch.isfinite(probabilities).all() or (probabilities<0).any():
            raise ValueError('Invalid class probabilities')
        torch.testing.assert_close(probabilities.sum(-1),torch.ones_like(probabilities[:,0]),rtol=1e-5,atol=1e-6)
    confidence,labels=probabilities.detach().max(-1)
    return labels,(confidence>=threshold).to(probabilities.dtype)


def masked_pseudo_ce(logits, labels, mask):
    """Official-style full-unlabeled-batch mean; all rejected gives zero gradient."""
    if logits.ndim!=2 or labels.shape!=(len(logits),) or mask.shape!=labels.shape or not len(logits):
        raise ValueError('Expected nonempty paired logits, labels and mask')
    return (F.cross_entropy(logits,labels,reduction='none')*mask.detach()).mean()


def strong_view(x, feature_std, noise, *, scale=.02):
    if noise.shape!=x.shape or feature_std.shape!=(x.shape[1],) or scale<0:
        raise ValueError('Mismatched X/std/noise or negative view scale')
    return x+scale*feature_std*noise
