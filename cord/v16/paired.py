"""Prospective paired estimator. In-memory arrays only, no IO or model calls."""
import numpy as np

SEEDS = (20261206, 20261207, 20261208)
DRAWS = 10000
RNG_SEED = 20261215

def compare(base, method, clusters):
    """Inputs are complete n_receipts x 3 zero/one matrices in SEEDS order.
    Only reference-eligible receipts enter. Preserve every model failure as zero.
    Clusters come from decoded RGB content, ordered by first eligible occurrence.
    """
    a, b = np.asarray(base), np.asarray(method)
    if (a.ndim != 2 or a.shape != b.shape or a.shape != (len(clusters),3)
        or len(a)==0 or any(x.dtype.kind not in 'biuf' or not np.isin(x,[0,1]).all() for x in (a,b))):
        raise ValueError('paired, complete binary outcomes required')
    ix = {}
    for c in clusters:
        if not isinstance(c, str) or not c.strip():
            raise ValueError('missing cluster')
        ix.setdefault(c,len(ix))
    membership = np.array([ix[c] for c in clusters])
    count = np.bincount(membership)
    g = len(count)
    if g < 2:
        raise ValueError('insufficient independent clusters')
    a, b = a.astype(np.int64), b.astype(np.int64)
    diff = b-a
    # Every receipt contributes three paired differences. No resampling of fits.
    grouped = np.zeros((g,3),dtype=np.int64)
    np.add.at(grouped,membership,diff)
    rng = np.random.Generator(np.random.PCG64(RNG_SEED))
    ids = rng.integers(0,g,size=(DRAWS,g))
    totals = grouped[ids].sum(axis=1)
    den = count[ids].sum(axis=1)
    def ci(x):
        return np.quantile(x,[.025,.975],method='linear').tolist()
    by_seed = []
    for i,seed in enumerate(SEEDS):
        by_seed.append(dict(seed=seed,base_correct=int(a[:,i].sum()),
            method_correct=int(b[:,i].sum()),wins=int((diff[:,i]==1).sum()),
            losses=int((diff[:,i]==-1).sum()),both=int((a[:,i]*b[:,i]).sum()),
            neither=int(((1-a[:,i])*(1-b[:,i])).sum()),delta_pp=float(100*diff[:,i].mean()),
            ci95_pp=ci(100*totals[:,i]/den)))
    return dict(receipts=len(a),images=g,seed_results=by_seed,
                base_pct=float(100*a.mean()),method_pct=float(100*b.mean()),
                delta_pp=float(100*diff.mean(axis=1).mean()),
                ci95_pp=ci(100*totals.sum(axis=1)/(3*den)),draws=DRAWS,rng_seed=RNG_SEED)
