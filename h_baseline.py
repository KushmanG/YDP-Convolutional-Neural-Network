'''
Classical (non-CNN) baselines that infer (gamma, kappa) from a single snapshot.

WHY THESE EXIST
    A CNN "working" means nothing on its own. The honest question is: does it beat
    the standard physics answer? For a 2D Yukawa liquid that standard answer is the
    radial distribution function g(r) - the structural fingerprint of the state.
    If the CNN can't beat g(r), the CNN isn't earning its complexity.

THE PHYSICS: g(r) and the 2D annulus normalization
    g(r) = (observed density of neighbours at distance r) / (density if uniform).
    Count every pair distance into radial bins, then divide by what an ideal gas
    would put in that bin:  n * (area of the annulus) * N * n_snapshots.
    In 2D the annulus area is pi*(r_out^2 - r_in^2)  -- NOT 4*pi*r^2*dr, that's 3D.
    Get this wrong and g(r) does not tend to 1 at large r.
    r_max = l/2 because of the minimum-image convention: beyond half the box a
    "distance" is ambiguous under periodic boundaries.

WHY WE SKIP THE FIRST FEW BINS
    Two reasons. (1) Statistics: an annulus near r=0 has almost no area, so it
    collects a handful of pairs and its g value is dominated by shot noise -
    dividing a tiny count by a tiny area amplifies that noise. (2) Physics: the
    screened-Coulomb core means g(r) ~ 0 there for every (gamma, kappa), so those
    bins carry no discriminating signal - only noise. Keeping them would let noise
    drive the nearest-template match.

TWO BASELINES, TWO PHILOSOPHIES
    1. Nearest template (Ott & Bonitz 2011 style): store every training g(r) with
       its known label, and answer with the label of the closest stored curve.
       + no training, no assumptions, exactly reproduces a real physical state
       - its output is QUANTIZED to the training grid: it can never predict a value
         between two training cells, so on a DISJOINT split (our case) it is
         structurally incapable of being right, only close. Also O(n_train) per query.
    2. g(r) -> regressor (RandomForest): treat the g(r) curve as a 75-dim feature
       vector and fit a supervised regressor to it.
       + interpolates between training cells, O(1)-ish per query after fitting
       - can extrapolate nonsense, and trees can't extrapolate BEYOND the training
         range at all (they output a constant past the edge)

WHY THE REGRESSOR'S TARGETS ARE ENCODED (log10 gamma)
    Same reason the CNN trains in encoded space. Gamma spans 2 -> 1200 log-spaced.
    A regressor minimizing squared error on RAW gamma would spend essentially all
    its capacity on the few huge-gamma cells (an error of 100 at gamma=1200 is
    trivial; the same 100 at gamma=2 is catastrophic) and treat the whole low-gamma
    half as noise. Fitting log10(gamma) makes the error metric RELATIVE, which is
    the physically meaningful one, and matches how the data was generated.

UNIFORM INTERFACE
    Every baseline is an object with .name and .predict(positions) -> (gamma, kappa)
    in PHYSICAL units, so f_eval.py can loop over them without special-casing.
'''

from a_imports import *
from c_dataset import encode, decode

bins = 80
skip = 5

# Copy pasted from Simulator/sim.py
def radial_distribution_function(snapshots, N, n_bins):

    l = np.sqrt(N * np.pi)
    r_max = l / 2.0
    edges = np.linspace(0.0, r_max, n_bins + 1)
    counts = np.zeros(n_bins)
    off_diag = ~np.eye(N, dtype=bool)

    for x in snapshots:
        disp = x[:, None, :] - x[None, :, :]
        disp -= l * np.round(disp / l)
        dist = np.sqrt(np.sum(disp * disp, axis=-1))
        r = dist[off_diag]
        counts += np.histogram(r[r < r_max], bins=edges)[0]

    n = N / (l * l)
    annulus = np.pi * (edges[1:]**2 - edges[:-1]**2)
    g = counts / (len(snapshots) * N * n * annulus)
    centers = 0.5 * (edges[1:] + edges[:-1])
    return centers, g


# ---------------------------------------------------------------------------
# shared feature extraction
# ---------------------------------------------------------------------------

def gr_features(positions):
    """One snapshot -> the g(r) feature vector both baselines consume.
    Slicing off the first `skip` bins here (in ONE place) guarantees the template
    matcher and the regressor see exactly the same representation."""
    _, g = radial_distribution_function([positions], len(positions), bins)
    return g[skip:]


def load_positions(data_dir, sample_id):
    return np.load(os.path.join(data_dir, f"sample_{sample_id:04d}", "positions.npy"))


def build_feature_table(rows, data_dir):
    """TRAIN-ONLY featurization. Returns (X [n, n_features], Y_encoded [n, 2],
    Y_physical [n, 2]). Y is encoded because that is the space the regressor fits."""
    X, Y_enc, Y_phys = [], [], []
    for row in rows:
        X.append(gr_features(load_positions(data_dir, row["sample_id"])))
        Y_enc.append(encode(row["gamma"], row["kappa"]))
        Y_phys.append([row["gamma"], row["kappa"]])
    return np.array(X), np.array(Y_enc), np.array(Y_phys)


# ---------------------------------------------------------------------------
# baseline 1: nearest template in g(r) space   (the original, kept intact)
# ---------------------------------------------------------------------------

'''
The classical baseline (reference-data method, Ott & Bonitz 2011):
    Store the g(r) of every TRAIN snapshot with its known (gamma, kappa), then predict an unknown snapshot as the
    closest-matching stored curve.
'''

def build_reference(train_rows, data_dir):
    reference = []
    for row in train_rows:
        positions = np.load(os.path.join(data_dir, f"sample_{row['sample_id']:04d}", "positions.npy"))
        _, g = radial_distribution_function([positions], len(positions), bins)
        reference.append((g, row["gamma"], row["kappa"]))
    return reference


def predict_gr(positions, reference):
    _, g = radial_distribution_function([positions], len(positions), bins)

    best_gamma, best_kappa, best_score = None, None, float("inf")
    for ref_g, gamma, kappa in reference:
        score = np.sqrt(np.mean((g[skip:] - ref_g[skip:]) ** 2))   # RMS diff, skipping noisy near-r=0 bins
        if score < best_score:
            best_score, best_gamma, best_kappa = score, gamma, kappa
    return best_gamma, best_kappa


class NearestTemplate:
    """Same algorithm as predict_gr, but the library is stored as one matrix so the
    search is a single vectorized distance computation instead of a Python loop
    (~1400 curves per query - the loop version dominated eval wall time)."""
    name = "gr_nearest"
    label = "g(r) nearest template"

    def fit(self, X, Y_enc, Y_phys):
        self.X = X                # [n_train, n_features]
        self.Y_phys = Y_phys      # answers stay in physical units - they ARE real states
        return self

    def predict(self, positions):
        g = gr_features(positions)
        d = np.sqrt(np.mean((self.X - g) ** 2, axis=1))   # RMS diff against every template
        return tuple(self.Y_phys[int(np.argmin(d))])


# ---------------------------------------------------------------------------
# baseline 2: g(r) -> supervised regressor
# ---------------------------------------------------------------------------

class GRRegressor:
    """Fit a RandomForest from the g(r) vector to [log10 gamma, kappa].

    Trees are the right first choice here: no feature scaling needed, robust to the
    strongly correlated neighbouring bins of a g(r) curve, and they give a free
    feature-importance readout (which r-shells actually carry the signal).
    """
    name = "gr_rf"
    label = "g(r) -> RandomForest"

    def __init__(self, n_estimators=300, random_state=42):
        from sklearn.ensemble import RandomForestRegressor
        self.model = RandomForestRegressor(n_estimators=n_estimators,
                                           random_state=random_state, n_jobs=-1)

    def fit(self, X, Y_enc, Y_phys):
        self.model.fit(X, Y_enc)        # <- encoded space: log10 gamma, linear kappa
        return self

    def predict(self, positions):
        enc = self.model.predict(gr_features(positions)[None, :])[0]
        return tuple(decode(enc))       # back to physical units for reporting


class GRKNN:
    """Pure-numpy fallback / second opinion: average the encoded labels of the k
    nearest g(r) curves. Unlike NearestTemplate (k=1, physical labels) this
    averages IN ENCODED SPACE, so it can land between training cells - the
    cheapest possible way to show that interpolation, not memorization, is what
    a disjoint split rewards."""
    name = "gr_knn"
    label = "g(r) k-NN (k=5)"

    def __init__(self, k=5):
        self.k = k

    def fit(self, X, Y_enc, Y_phys):
        self.X, self.Y_enc = X, Y_enc
        return self

    def predict(self, positions):
        g = gr_features(positions)
        d = np.sqrt(np.mean((self.X - g) ** 2, axis=1))
        idx = np.argpartition(d, self.k)[:self.k]
        return tuple(decode(self.Y_enc[idx].mean(axis=0)))


# ---------------------------------------------------------------------------
# one call that gives f_eval.py every fitted baseline
# ---------------------------------------------------------------------------

def build_baselines(train_rows, data_dir, verbose=True):
    """Featurize TRAIN ONLY, then fit every baseline on it.

    LEAKAGE RULE: this function must never see val/test rows. The template library
    and the regressor are both 'training' - calibrating them on eval data would
    make the comparison meaningless in exactly the way the CNN is being held to.
    """
    t0 = time.perf_counter()
    X, Y_enc, Y_phys = build_feature_table(train_rows, data_dir)
    feat_seconds = time.perf_counter() - t0
    if verbose:
        print(f"  g(r) features: {X.shape[0]} train curves x {X.shape[1]} bins "
              f"({feat_seconds:.1f} s)")

    candidates = [NearestTemplate(), GRKNN(k=5)]
    try:
        candidates.append(GRRegressor())
    except ImportError:
        print("  [warn] scikit-learn missing - skipping RandomForest baseline")

    fitted = []
    for b in candidates:
        t0 = time.perf_counter()
        fitted.append(b.fit(X, Y_enc, Y_phys))
        if verbose:
            print(f"  fitted {b.label:24s} ({time.perf_counter() - t0:.1f} s)")
    return fitted
