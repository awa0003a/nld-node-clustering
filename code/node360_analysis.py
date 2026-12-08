# =====================================================================================================
# HOW TO RUN
#   Terminal :  python node360_analysis.py
#   Jupyter  :  in a cell  ->   %run node360_analysis.py
#               (optional, BEFORE the %run line:  import os; os.environ['NODE360_QUICK']='1'   # 2-3 min smoke test)
# Output folder: ./360_output  (change with the environment variable NODE360_OUTPUT_DIR)
# Figures are saved to files; they are not drawn inside the notebook unless NODE360_SHOW=1 is set first.
# =====================================================================================================
import os
import sys
import json
os.environ.setdefault('LOKY_MAX_CPU_COUNT', str(os.cpu_count() or 1))   # silences the harmless joblib/loky core-count warning on Windows
import numpy as np
import matplotlib
# Laptop (Windows) run: figures are written to files only; no window pops up and the script never
# blocks on plt.show(). Set the environment variable NODE360_SHOW=1 to also open the figures.
SHOW_PLOTS = os.environ.get('NODE360_SHOW', '0') == '1'
if not SHOW_PLOTS:
    matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.cluster import AgglomerativeClustering, KMeans
from sklearn.metrics import silhouette_score, calinski_harabasz_score, davies_bouldin_score
from sklearn.metrics import adjusted_rand_score, normalized_mutual_info_score, homogeneity_score
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE
from sklearn.preprocessing import StandardScaler
from scipy.integrate import odeint
from scipy.linalg import eigh
from scipy.spatial.distance import pdist, squareform
from scipy.cluster.hierarchy import dendrogram, linkage
from scipy.stats import entropy, kruskal                      # kruskal added
from scipy.signal import hilbert, welch                       # phase / spectrum
from scipy.sparse import csr_matrix                           # sparse coupling
from scipy.sparse.csgraph import connected_components         # graph diagnostics
import pandas as pd

# ----------------------------------------------------------------------------
# Global settings
# ----------------------------------------------------------------------------
OUTPUT_DIR = os.environ.get('NODE360_OUTPUT_DIR', '360_output')
try:
    os.makedirs(OUTPUT_DIR, exist_ok=True)
except OSError as _e:                      # e.g. the path does not exist on this machine
    OUTPUT_DIR = os.path.abspath('360_output')
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    print(f"Warning: cannot create requested output dir ({_e}); using {OUTPUT_DIR}")

# Series whose late-time peak-to-peak amplitude is below this (same 1e-2 as the regime definition in
# analyze_stability) are treated as fixed points when
# building features (see extract_features). Set to None to reproduce the original behaviour.
FEATURE_DYNAMIC_TOL = 1e-2


def _out(name):
    """Absolute path of an output file inside OUTPUT_DIR."""
    return os.path.join(OUTPUT_DIR, name)

# Handle MiniSom import with fallback - simplified implementation for SOM functionality
try:
    from minisom import MiniSom
    MINISOM_AVAILABLE = True
except ImportError:
    MINISOM_AVAILABLE = False
    print("Warning: MiniSom not available. SOM functionality will use simplified implementation.")
    
    class MiniSom:
        def __init__(self, x, y, input_len, sigma=1.0, learning_rate=0.5, 
                     neighborhood_function='gaussian', random_seed=None):
            self.x = x
            self.y = y
            self.input_len = input_len
            self.sigma = sigma
            self.learning_rate = learning_rate
            if random_seed is not None:
                np.random.seed(random_seed)
            self.weights = np.random.random((x, y, input_len))
            
        def random_weights_init(self, data):
            self.weights = np.random.random((self.x, self.y, self.input_len))
            
        def train_random(self, data, num_iteration):
            for iteration in range(num_iteration):
                for sample in data:
                    winner = self.winner(sample)
                    self.weights[winner[0], winner[1]] += 0.1 * (sample - self.weights[winner[0], winner[1]])
                    
        def winner(self, x):
            distances = np.sum((self.weights - x)**2, axis=2)
            return np.unravel_index(np.argmin(distances), distances.shape)
            
        def distance_map(self):
            return np.random.random((self.x, self.y))
            
        def get_weights(self):
            return self.weights

import warnings
warnings.filterwarnings('ignore')

# Set random seed for reproducibility
np.random.seed(42)

class EnhancedDynamicalSystemAnalysis:
    """
    ======================================================================
    UNIFIED MODEL DEFINITION
    ======================================================================
    Nodes i = 1..N, state (m_i, n_i, p_i). A SINGLE coupling operator C is
    used in all three equations (same indexing, same matrices everywhere):

        dm_i/dt = -n_i - p_i              + C_i[m ; alpha, Kzz]
        dn_i/dt =  m_i + d_i n_i          + C_i[n ; beta , Kyy]
        dp_i/dt =  e_i - f_i p_i + m_i p_i + C_i[p ; gamma, Kzz]

    Coupling operator.  coupling='self' (DEFAULT, reproduces the ORIGINAL implementation exactly):
          C_i[x; r, K] = (sum_j K_ij) * (r - x_i)
      i.e. relaxation of node i towards the reference value r (alpha, beta, gamma are therefore
      OFFSETS that move the equilibrium; they are not interaction strengths).  The simulated form
      uses the node's OWN value x_i (never x_j).  There is NO node-to-node interaction: the N nodes are
      mutually independent, so the forward/backward ring structure of Kzz/Kyy has no effect (only row
      sums enter).

    coupling='diffusive' (optional, added for the revision) adds an explicit interaction term with its
    own strength factor kappa:
          C_i[x; r, K] = (sum_j K_ij)(r - x_i)  +  kappa * sum_j K_ij (x_j - x_i)
      kappa = 0 recovers the default model.  (The literal variant C_i = sum_j K_ij (r - x_j) is linearly
      unstable for a ring with positive weights - half of the ring modes grow - which is why it breaks
      down numerically; the diffusive form is the stable way to add genuine node-to-node coupling.)
    `kscale` multiplies Kzz and Kyy (overall strength of the K-weighted terms; 1.0 = original).

    Matrices : Kzz[i,(i+1) mod N] ~ U(0.5,1.5) (forward ring),
               Kyy[i,(i-1) mod N] ~ U(0.5,1.5) (backward ring).   (both multiplied by kscale)
    Node parameters : d_i ~ N(0,0.1^2), e_i ~ N(1,0.1^2), f_i ~ N(1,0.1^2).
    Global parameters : alpha, beta, gamma (scalars).
    All random numbers come from ONE generator seeded by `seed`.
    """

    def __init__(self, n_nodes=360, alpha_range=(0.5, 10.0), beta_range=(0.5, 2.0), gamma_range=(0.5, 2.0),
                 alpha=None, beta=None, gamma=None, coupling='self', seed=42,
                 agnes_linkage='ward', graph_n_neighbors='auto', graph_sigma_scale=1.0, spectral_n_init=20,
                 kscale=1.0, kappa=0.0):
        if coupling not in ('self', 'diffusive'):
            raise ValueError("coupling must be 'self' (original operator) or 'diffusive' (adds kappa-term)")
        if coupling == 'self' and kappa != 0.0:
            raise ValueError("kappa != 0 requires coupling='diffusive'")
        self.kscale, self.kappa = float(kscale), float(kappa)
        self.n_nodes = n_nodes
        self.alpha_range, self.beta_range, self.gamma_range = alpha_range, beta_range, gamma_range
        self.coupling = coupling
        self.seed = seed
        self.rng = np.random.default_rng(seed)

        # clustering configuration (identical for every analysis run)
        self.agnes_linkage = agnes_linkage
        self.graph_n_neighbors = graph_n_neighbors
        self.graph_sigma_scale = graph_sigma_scale
        self.spectral_n_init = spectral_n_init

        # global parameters: fixed value if given, else drawn from the 0.5-step grid
        self.alpha = self._draw_parameter(alpha_range, alpha)
        self.beta = self._draw_parameter(beta_range, beta)
        self.gamma = self._draw_parameter(gamma_range, gamma)

        # node-specific heterogeneity
        self.d_params = self.rng.normal(0.0, 0.1, n_nodes)
        self.e_params = self.rng.normal(1.0, 0.1, n_nodes)
        self.f_params = self.rng.normal(1.0, 0.1, n_nodes)

        # coupling matrices (dense for storage, row-sum / sparse for fast RHS)
        self.Kzz = self.kscale * self._create_coupling_matrix('forward')     # kscale=1 -> original
        self.Kyy = self.kscale * self._create_coupling_matrix('backward')
        self._refresh_coupling_cache()

        # initial condition is drawn ONCE here and reused by simulate_system
        self.initial_state = self.rng.uniform(-0.5, 0.5, self.n_nodes * 3)
        self.trajectory_data = None
        self.time_points = None
        self.failure_reason = None
        self.features = None
        self.features_std = None      # standardised features (used for plots)
        self.Z = None                 # shared clustering representation
        self.som_input = None         # normalised features the SOM was trained on
        self.feature_window = None
        self.som_model = None
        self.cluster_labels = {}

    def _draw_parameter(self, rng_range, fixed):
        if fixed is not None:
            return float(fixed)
        lo, hi = rng_range
        return float(self.rng.choice(np.arange(lo, hi + 1e-9, 0.5)))

    def _create_coupling_matrix(self, direction='forward'):
        """Ring coupling: forward -> node i+1, backward -> node i-1 (circular)."""
        K = np.zeros((self.n_nodes, self.n_nodes))
        for i in range(self.n_nodes):
            j = (i + 1) % self.n_nodes if direction == 'forward' else (i - 1) % self.n_nodes
            K[i, j] = self.rng.uniform(0.5, 1.5)
        return K

    def _refresh_coupling_cache(self):
        """Row sums and sparse copies of the (already scaled) coupling matrices."""
        self._Kzz_rs, self._Kyy_rs = self.Kzz.sum(axis=1), self.Kyy.sum(axis=1)
        self._Kzz_sp, self._Kyy_sp = csr_matrix(self.Kzz), csr_matrix(self.Kyy)

    def set_node_parameters(self, d=None, e=None, f=None, wz=None, wy=None):
        """
        Overwrite node parameters (used for the planted-group benchmark).  wz / wy are the single ring
        weights of Kzz[i,i+1] and Kyy[i,i-1]  (row sums = weights, as in the original construction).
        """
        N = self.n_nodes
        if d is not None: self.d_params = np.asarray(d, float).copy()
        if e is not None: self.e_params = np.asarray(e, float).copy()
        if f is not None: self.f_params = np.asarray(f, float).copy()
        if wz is not None:
            self.Kzz = np.zeros((N, N))
            self.Kzz[np.arange(N), (np.arange(N) + 1) % N] = np.asarray(wz, float) * self.kscale
        if wy is not None:
            self.Kyy = np.zeros((N, N))
            self.Kyy[np.arange(N), (np.arange(N) - 1) % N] = np.asarray(wy, float) * self.kscale
        self._refresh_coupling_cache()

    def _coupling(self, which, ref, x):
        """Unified coupling operator C[x; ref, K] (see class docstring)."""
        if which == 'z':
            rs, sp = self._Kzz_rs, self._Kzz_sp
        else:
            rs, sp = self._Kyy_rs, self._Kyy_sp
        out = rs * (ref - x)           # == sum_j K_ij (ref - x_i): offset term, node's OWN value (original)
        if self.kappa != 0.0:          # optional explicit node-to-node interaction (diffusive form)
            out = out + self.kappa * (sp @ x - rs * x)
        return out

    def model_summary(self):
        """Print the single model definition actually integrated."""
        print("Model (unified notation):")
        print("  dm_i/dt = -n_i - p_i + C_i[m; alpha, Kzz]")
        print("  dn_i/dt =  m_i + d_i n_i + C_i[n; beta, Kyy]")
        print("  dp_i/dt =  e_i - f_i p_i + m_i p_i + C_i[p; gamma, Kzz]")
        if self.kappa == 0.0:
            print("  C_i[x;r,K] = (sum_j K_ij)(r - x_i)   [own value x_i is used; nodes are NOT mutually coupled;")
            print("                alpha, beta, gamma are OFFSETS of the relaxation term, not coupling strengths]")
        else:
            print(f"  C_i[x;r,K] = (sum_j K_ij)(r - x_i) + kappa sum_j K_ij (x_j - x_i),  kappa={self.kappa}")
        print(f"  K scale factor (kscale) = {self.kscale}")
        print(f"  N={self.n_nodes}, alpha={self.alpha}, beta={self.beta}, gamma={self.gamma}, seed={self.seed}")

    def dynamical_system(self, state, t):
        """Right-hand side of the unified model (see class docstring)."""
        s = state.reshape((self.n_nodes, 3))
        m, n, p = s[:, 0], s[:, 1], s[:, 2]
        dmdt = -n - p + self._coupling('z', self.alpha, m)
        dndt = m + self.d_params * n + self._coupling('y', self.beta, n)
        dpdt = self.e_params - self.f_params * p + m * p + self._coupling('z', self.gamma, p)
        return np.column_stack([dmdt, dndt, dpdt]).flatten()

    def simulate_system(self, t_span=(0, 20), dt=0.01, rtol=1e-8, atol=1e-10, verbose=True):
        """
        Integrate the unified model. Uses self.initial_state (fixed at construction).
        Any integration breakdown (non-finite values, solver failure) is recorded in
        self.failure_reason and the method returns False.
        """
        if verbose:
            print("Starting system simulation...")
        t = np.arange(t_span[0], t_span[1] + dt / 2, dt)
        self.failure_reason = None
        try:
            solution, info = odeint(self.dynamical_system, self.initial_state, t,
                                    rtol=rtol, atol=atol, full_output=True)
        except Exception as e:
            self.failure_reason = f"exception: {e}"
            if verbose:
                print(f"Simulation failed: {e}")
            return False
        if not np.all(np.isfinite(solution)):
            self.failure_reason = 'non-finite'
        elif not str(info.get('message', '')).startswith('Integration successful'):
            self.failure_reason = 'solver'
        if self.failure_reason is not None:
            self.trajectory_data, self.time_points = None, None
            if verbose:
                print(f"Simulation failed: {self.failure_reason}")
            return False
        self.trajectory_data = solution.reshape((len(t), self.n_nodes, 3))
        self.time_points = t
        if verbose:
            print(f"Simulation completed: {len(t)} time points, {self.n_nodes} nodes")
            print(f"Parameters used: alpha={self.alpha:.1f}, beta={self.beta:.1f}, gamma={self.gamma:.1f}")
        return True
    
    def extract_features(self, window_size=200, dynamic_tol=FEATURE_DYNAMIC_TOL, window=None):
        """
        Extract comprehensive statistical features from the trajectory data.
        
        This transforms time series data into feature vectors by computing various
        statistical measures that capture the essential characteristics of each node's behavior.
        """
        if self.trajectory_data is None:
            raise ValueError("No trajectory data available. Run simulate_system() first.")
            
        print("Extracting statistical features from trajectories...")
        # Use the last portion of the trajectory to avoid transient effects
        if window is None:
            stable_data = self.trajectory_data[-window_size:, :, :]
            self.feature_window = window_size   # validation uses the preceding, disjoint window
        else:                                   # explicit sample window (e.g. the transient)
            stable_data = self.trajectory_data[window[0]:window[1], :, :]
        features_list = []
        
        for node in range(self.n_nodes):
            node_features = []
            for var in range(3):  # For each of the three variables (m, n, p)
                time_series = stable_data[:, node, var]
                
                if len(time_series) == 0:
                    node_features.extend([0.0] * 15)  # 15 features per variable
                    continue
                # opt-in: a series whose late-time peak-to-peak amplitude is below dynamic_tol is a
                # fixed point; keep its mean, set the 11 dynamical features to 0 (otherwise StandardScaler
                # amplifies numerical residuals ~1e-10 to unit variance)
                if dynamic_tol is not None and (np.max(time_series) - np.min(time_series)) <= dynamic_tol:
                    node_features.extend([float(np.mean(time_series))] + [0.0] * 11)
                    continue
                
                # Basic statistical moments
                mean_val = np.mean(time_series)
                std_val = np.std(time_series)
                var_val = np.var(time_series)
                skew_val = self._robust_skewness(time_series)
                kurt_val = self._robust_kurtosis(time_series)
                node_features.extend([mean_val, std_val, var_val, skew_val, kurt_val])
                
                # Distribution characteristics
                range_val = np.max(time_series) - np.min(time_series)
                iqr_val = np.percentile(time_series, 75) - np.percentile(time_series, 25)
                
                # Temporal dynamics
                diff_series = np.diff(time_series)
                mean_change = np.mean(np.abs(diff_series)) if len(diff_series) > 0 else 0.0
                std_change = np.std(diff_series) if len(diff_series) > 0 else 0.0
                node_features.extend([range_val, iqr_val, mean_change, std_change])
                
                # Spectral characteristics
                try:
                    fft_vals = np.abs(np.fft.fft(time_series))
                    if len(fft_vals) > 2:
                        spectral_data = fft_vals[1:len(fft_vals)//2]
                        mean_spectral = np.mean(spectral_data) if len(spectral_data) > 0 else 0.0
                        std_spectral = np.std(spectral_data) if len(spectral_data) > 0 else 0.0
                        dominant_freq = float(np.argmax(spectral_data) + 1) if len(spectral_data) > 0 else 0.0
                    else:
                        mean_spectral = std_spectral = dominant_freq = 0.0
                except:
                    mean_spectral = std_spectral = dominant_freq = 0.0
                    
                node_features.extend([mean_spectral, std_spectral, dominant_freq])
            
            features_list.append(node_features)
        
        feature_matrix = np.array(features_list)
        feature_matrix = self._clean_feature_matrix(feature_matrix)
        
        print(f"Feature extraction completed: {feature_matrix.shape[0]} nodes, {feature_matrix.shape[1]} features")
        print(f"Feature matrix statistics:")
        print(f"  Min value: {np.min(feature_matrix):.6f}")
        print(f"  Max value: {np.max(feature_matrix):.6f}")
        print(f"  Mean value: {np.mean(feature_matrix):.6f}")
        print(f"  NaN count: {np.sum(np.isnan(feature_matrix))}")
        print(f"  Infinite count: {np.sum(np.isinf(feature_matrix))}")
        
        self.features = feature_matrix
        return feature_matrix
    
    def _robust_skewness(self, data):
        """Calculate skewness with robust error handling for numerical stability."""
        if len(data) < 3:
            return 0.0
        try:
            mean_val = np.mean(data)
            std_val = np.std(data)
            if std_val < 1e-10:
                return 0.0
            normalized_deviations = (data - mean_val) / std_val
            skew_val = np.mean(normalized_deviations ** 3)
            return skew_val if np.isfinite(skew_val) else 0.0
        except (ZeroDivisionError, RuntimeWarning, FloatingPointError):
            return 0.0
    
    def _robust_kurtosis(self, data):
        """Calculate kurtosis with robust error handling for numerical stability."""
        if len(data) < 4:
            return 0.0
        try:
            mean_val = np.mean(data)
            std_val = np.std(data)
            if std_val < 1e-10:
                return 0.0
            normalized_deviations = (data - mean_val) / std_val
            kurt_val = np.mean(normalized_deviations ** 4) - 3  # Excess kurtosis
            return kurt_val if np.isfinite(kurt_val) else 0.0
        except (ZeroDivisionError, RuntimeWarning, FloatingPointError):
            return 0.0
    
    def _clean_feature_matrix(self, feature_matrix):
        """Clean the feature matrix by handling NaN, infinite, and extreme values."""
        print("Cleaning feature matrix...")
        nan_count = np.sum(np.isnan(feature_matrix))
        inf_count = np.sum(np.isinf(feature_matrix))
        
        if nan_count > 0:
            print(f"  Found {nan_count} NaN values - replacing with zeros")
            feature_matrix = np.nan_to_num(feature_matrix, nan=0.0)
            
        if inf_count > 0:
            print(f"  Found {inf_count} infinite values - replacing with finite bounds")
            feature_matrix = np.nan_to_num(feature_matrix, posinf=1e10, neginf=-1e10)
        
        if not np.all(np.isfinite(feature_matrix)):
            print("  Warning: Some non-finite values remain after cleaning")
            feature_matrix[~np.isfinite(feature_matrix)] = 0.0
            
        # Clip extreme values to prevent numerical issues
        feature_matrix = np.clip(feature_matrix, -1e8, 1e8)
        print("  Feature matrix cleaning completed successfully")
        return feature_matrix
    
    def train_som(self, features, grid_size=(12, 12), iterations=300):
        """
        Train a Self-Organizing Map to capture the feature space topology.
        
        The SOM creates a 2D representation of the high-dimensional feature space,
        preserving neighborhood relationships and revealing clustering structure.
        """
        if not MINISOM_AVAILABLE:
            print("  MiniSom not installed -> SOM step SKIPPED (fallback is not a valid SOM). Run: pip install --user minisom")
            self.som_model = None
            return {"error": "MiniSom not installed"}
        print(f"Training SOM with {grid_size[0]}x{grid_size[1]} grid...")
        
        if features is None or len(features) == 0:
            raise ValueError("Features array is empty or None")
            
        if not np.all(np.isfinite(features)):
            print("  Warning: Non-finite values detected in features - applying additional cleaning")
            features = np.nan_to_num(features, nan=0.0, posinf=1e8, neginf=-1e8)
        
        # Normalize features for SOM training
        scaler = StandardScaler()
        try:
            features_normalized = scaler.fit_transform(features)
            if not np.all(np.isfinite(features_normalized)):
                print("  Warning: Normalization produced non-finite values - using robust scaling")
                features_normalized = self._robust_normalize(features)
        except Exception as e:
            print(f"  Standard normalization failed: {e}")
            print("  Applying robust normalization...")
            features_normalized = self._robust_normalize(features)
            scaler = None
            
        self.som_input = features_normalized
        print(f"  Normalized features shape: {features_normalized.shape}")
        print(f"  Normalized features range: [{np.min(features_normalized):.4f}, {np.max(features_normalized):.4f}]")
        print(f"  Finite values: {np.sum(np.isfinite(features_normalized))} / {features_normalized.size}")
        
        try:
            self.som_model = MiniSom(grid_size[0], grid_size[1], 
                                    features_normalized.shape[1], 
                                    sigma=1.0, learning_rate=0.5,
                                    neighborhood_function='gaussian',
                                    random_seed=42)
            self.som_model.random_weights_init(features_normalized)
            
            print(f"  Starting SOM training for {iterations} iterations...")
            self.som_model.train_random(features_normalized, iterations)
            
            # Calculate quality metrics
            quantization_error = self._calculate_quantization_error(features_normalized)
            topographic_error = self._calculate_topographic_error(features_normalized)
            
            print(f"SOM training completed successfully:")
            print(f"  Quantization Error: {quantization_error:.4f}")
            print(f"  Topographic Error: {topographic_error:.4f}")
            
            return {
                'quantization_error': quantization_error,
                'topographic_error': topographic_error,
                'scaler': scaler,
                'features_normalized': features_normalized
            }
            
        except Exception as e:
            print(f"SOM training failed: {e}")
            return {
                'quantization_error': float('inf'),
                'topographic_error': float('inf'),
                'scaler': scaler,
                'error': str(e)
            }
    
    def _robust_normalize(self, features):
        """Apply robust normalization using median and median absolute deviation."""
        print("    Applying robust normalization (median-based)...")
        normalized_features = np.zeros_like(features)
        
        for i in range(features.shape[1]):
            column = features[:, i]
            median_val = np.median(column)
            mad_val = np.median(np.abs(column - median_val))
            
            if mad_val < 1e-10:
                normalized_features[:, i] = 0.0
            else:
                # Scale factor 1.4826 makes MAD equivalent to standard deviation for normal distribution
                normalized_features[:, i] = (column - median_val) / (1.4826 * mad_val)
                
        # Clip extreme values
        normalized_features = np.nan_to_num(normalized_features, nan=0.0, posinf=3.0, neginf=-3.0)
        return normalized_features
    
    def _calculate_quantization_error(self, features_normalized):
        """Calculate SOM quantization error - average distance to winning neurons."""
        try:
            if self.som_model is None:
                return float('inf')
                
            total_error = 0.0
            valid_samples = 0
            
            for x in features_normalized:
                try:
                    winner = self.som_model.winner(x)
                    winner_weights = self.som_model.get_weights()[winner[0], winner[1]]
                    distance = np.linalg.norm(x - winner_weights)
                    
                    if np.isfinite(distance):
                        total_error += distance
                        valid_samples += 1
                except Exception:
                    continue
                    
            return total_error / valid_samples if valid_samples > 0 else float('inf')
        except Exception:
            return float('inf')
    
    def _calculate_topographic_error(self, data):
        """Calculate SOM topographic error - measure of topology preservation."""
        error = 0
        for x in data:
            winner = self.som_model.winner(x)
            distances = np.zeros(self.som_model.get_weights().shape[:2])
            
            for i in range(distances.shape[0]):
                for j in range(distances.shape[1]):
                    distances[i, j] = np.linalg.norm(x - self.som_model.get_weights()[i, j])
                    
            flat_distances = distances.flatten()
            sorted_indices = np.argsort(flat_distances)
            second_winner = np.unravel_index(sorted_indices[1], distances.shape)
            
            # Check if first and second winners are adjacent
            if abs(winner[0] - second_winner[0]) + abs(winner[1] - second_winner[1]) > 1:
                error += 1
                
        return error / len(data)
    
    # ==================================================================
    # ONE SHARED REPRESENTATION FOR BOTH METHODS
    # ==================================================================
    def build_representation(self, features, var_explained=0.95):
        """
        Single preprocessing pipeline used for k-selection, AGNES, GRAPH and all
        internal metrics:  clean -> StandardScaler -> PCA (95% variance) -> Z.
        (The original code re-standardised the PCA scores, which re-inflates
        low-variance components; Z is therefore NOT re-scaled after PCA.)
        """
        if features is None or len(features) == 0:
            raise ValueError("Features array is empty or None")
        if not np.all(np.isfinite(features)):
            features = self._clean_feature_matrix(features.copy())
        Xs = StandardScaler().fit_transform(features)
        if not np.all(np.isfinite(Xs)):
            Xs = self._robust_normalize(features)
        pca = PCA(n_components=var_explained, svd_solver='full', random_state=self.seed)
        Z = pca.fit_transform(Xs)
        self.features_std, self.Z = Xs, Z
        self.representation_info = {
            'pipeline': 'clean -> StandardScaler -> PCA(var=%.2f)' % var_explained,
            'n_samples': int(Z.shape[0]), 'n_input_features': int(features.shape[1]),
            'n_components': int(Z.shape[1]),
            'explained_variance': float(np.sum(pca.explained_variance_ratio_)),
        }
        print(f"  Shared representation Z: {Z.shape} "
              f"(PCA explained variance {self.representation_info['explained_variance']:.4f})")
        return Z

    # ==================================================================
    # EXPLICIT, REPRODUCIBLE GRAPH (SPECTRAL) CLUSTERING
    # ==================================================================
    def _graph_affinity(self, Z, n_neighbors=None, sigma_scale=None):
        """
        Affinity matrix W (fully specified):
          1. Euclidean distances D in Z.
          2. kNN graph with n_neighbors. If n_neighbors == 'auto' (default): the SMALLEST
             value in {15, 20, 25, ...} (<= N/4) for which the graph is connected
             (a disconnected graph makes spectral clustering degenerate). No clustering
             metric is used for this choice.
          3. Gaussian weights  W_ij = max(exp(-D_ij^2 / (2 sigma^2)), 1e-10),
             sigma = sigma_scale * median(kNN edge distance).
          4. Symmetrise with the union rule  W <- max(W, W^T);  zero diagonal.
        Returns (W, sigma, n_neighbors_used).
        """
        nn_req = self.graph_n_neighbors if n_neighbors is None else n_neighbors
        ss = self.graph_sigma_scale if sigma_scale is None else sigma_scale
        N = len(Z)
        D = squareform(pdist(Z, metric='euclidean'))
        order = np.argsort(D, axis=1)

        def build(nn):
            nn = int(min(nn, N - 1))
            idx = order[:, 1:nn + 1]
            knn_d = np.take_along_axis(D, idx, axis=1)
            sigma = max(ss * np.median(knn_d), 1e-12)
            W = np.zeros((N, N))
            # weights floored at 1e-10 so that Gaussian underflow (far outliers) cannot delete kNN edges
            W[np.repeat(np.arange(N), nn), idx.ravel()] = np.maximum(
                np.exp(-knn_d.ravel() ** 2 / (2 * sigma ** 2)), 1e-10)
            W = np.maximum(W, W.T)
            np.fill_diagonal(W, 0.0)
            return W, sigma, nn

        if nn_req == 'auto':
            cands = list(range(15, max(15, N // 4) + 1, 5)) or [min(15, N - 1)]
            for nn in cands:
                W, sigma, nn_used = build(nn)
                if connected_components(csr_matrix(W), directed=False)[0] == 1:
                    break
            return W, sigma, nn_used
        return build(nn_req)

    def _graph_diagnostics(self, W, k):
        """Connected components and leading eigenvalues of the symmetric normalised Laplacian."""
        n_cc, _ = connected_components(csr_matrix(W), directed=False)
        d = np.maximum(W.sum(axis=1), 1e-12)
        Dm = 1.0 / np.sqrt(d)
        L = np.eye(len(W)) - Dm[:, None] * W * Dm[None, :]
        ev = np.linalg.eigvalsh(L)[:k + 2]
        return {'connected_components': int(n_cc),
                'laplacian_eigenvalues': [float(v) for v in ev],
                'eigengap_k_to_k+1': float(ev[k] - ev[k - 1]) if len(ev) > k else float('nan')}

    def _spectral_njw(self, W, k):
        """
        Ng-Jordan-Weiss spectral clustering, fully explicit:
          L_sym = I - D^{-1/2} W D^{-1/2}
          U     = eigenvectors of the k SMALLEST eigenvalues of L_sym   (k retained = number of clusters)
          T     = rows of U rescaled to unit L2 norm
          labels= KMeans(init='k-means++', n_init=spectral_n_init, random_state=seed) on T
        """
        d = np.maximum(W.sum(axis=1), 1e-12)
        Dm = 1.0 / np.sqrt(d)
        L = np.eye(len(W)) - Dm[:, None] * W * Dm[None, :]
        _, U = eigh(L, subset_by_index=[0, k - 1])
        T = U / np.maximum(np.linalg.norm(U, axis=1, keepdims=True), 1e-12)
        km = KMeans(n_clusters=k, init='k-means++', n_init=self.spectral_n_init, random_state=self.seed)
        return km.fit_predict(T)

    def _cluster(self, method, Z, k, n_neighbors=None, sigma_scale=None):
        """Dispatch to AGNES or GRAPH. Both receive the SAME Z and the SAME k."""
        if method == 'agnes':
            return AgglomerativeClustering(n_clusters=k, linkage=self.agnes_linkage).fit_predict(Z)
        if method == 'graph':
            W, _, _ = self._graph_affinity(Z, n_neighbors, sigma_scale)
            return self._spectral_njw(W, k)
        raise ValueError(f"Unsupported method: {method}")

    @staticmethod
    def _internal_metrics(Z, labels):
        out = {'silhouette': np.nan, 'calinski_harabasz': np.nan, 'davies_bouldin': np.nan}
        if len(np.unique(labels)) > 1:
            out['silhouette'] = silhouette_score(Z, labels)
            out['calinski_harabasz'] = calinski_harabasz_score(Z, labels)
            out['davies_bouldin'] = davies_bouldin_score(Z, labels)
        return out

    # ==================================================================
    # k SELECTION INDEPENDENT OF THE REPORTED METRICS
    # ==================================================================
    def select_k(self, Z, k_range=(4, 24), n_subsamples=20, subsample_frac=0.8, methods=('agnes', 'graph')):
        """
        Choose k by resampling STABILITY (mean adjusted Rand index between
        clusterings of two random 80% subsamples, evaluated on their overlap),
        averaged over the methods so that both use the same k.
        Silhouette / CH / DB are NOT used here; they are only reported afterwards.
        """
        rng = np.random.default_rng(self.seed + 1)
        N = len(Z)
        m = int(round(subsample_frac * N))
        pairs = [(np.sort(rng.choice(N, m, replace=False)), np.sort(rng.choice(N, m, replace=False)))
                 for _ in range(n_subsamples)]
        rows = []
        for k in range(k_range[0], k_range[1] + 1):
            for method in methods:
                aris = []
                for a, b in pairs:
                    la, lb = self._cluster(method, Z[a], k), self._cluster(method, Z[b], k)
                    _, ia, ib = np.intersect1d(a, b, return_indices=True)
                    aris.append(adjusted_rand_score(la[ia], lb[ib]))
                rows.append({'k': k, 'method': method,
                             'stability_mean': float(np.mean(aris)), 'stability_sd': float(np.std(aris))})
        table = pd.DataFrame(rows)
        combined = table.groupby('k')['stability_mean'].mean()
        k_star = int(combined.idxmax())          # ties -> smallest k
        print(f"  k selected by subsample stability: k* = {k_star} "
              f"(mean ARI = {combined.loc[k_star]:.3f}; grid {k_range[0]}..{k_range[1]})")
        return {'k_star': k_star, 'criterion': 'subsample-stability (ARI), averaged over methods',
                'table': table, 'combined': combined, 'n_subsamples': n_subsamples,
                'subsample_frac': subsample_frac}

    def k_sensitivity_analysis(self, Z, k_values=range(3, 13), graph_grid=None):
        """
        Sensitivity of the internal metrics (and of the AGNES/GRAPH agreement) to
        k and to the graph hyper-parameters (n_neighbors, sigma_scale).
        """
        ss0 = self.graph_sigma_scale
        nn0 = self._graph_affinity(Z)[2]          # resolved (connected-graph) neighbourhood size
        if graph_grid is None:
            graph_grid = [(nn0, ss0), (max(5, int(nn0 * 0.6)), ss0), (int(nn0 * 1.5), ss0),
                          (nn0, ss0 / 2), (nn0, ss0 * 2)]
        rows = []
        for k in k_values:
            la = self._cluster('agnes', Z, k)
            rows.append({'method': 'agnes', 'k': k, 'graph_n_neighbors': np.nan, 'graph_sigma_scale': np.nan,
                         'is_default': True, 'ari_vs_agnes': 1.0, **self._internal_metrics(Z, la)})
            for nn, ss in graph_grid:
                lg = self._cluster('graph', Z, k, nn, ss)
                rows.append({'method': 'graph', 'k': k, 'graph_n_neighbors': nn, 'graph_sigma_scale': ss,
                             'is_default': (nn, ss) == (nn0, ss0),
                             'ari_vs_agnes': adjusted_rand_score(la, lg), **self._internal_metrics(Z, lg)})
        return pd.DataFrame(rows)

    # ==================================================================
    # MAIN CLUSTERING ENTRY POINT
    # ==================================================================
    def perform_clustering(self, features, methods=('agnes', 'graph'), k=None, k_range=(4, 24),
                           n_subsamples=20, run_sensitivity=True):
        """
        AGNES and GRAPH clustering under a matched protocol:
          same features -> same Z (build_representation) -> same k -> same seed.
        k is chosen by `select_k` (stability), never by silhouette.
        """
        print("Performing clustering analysis with AGNES and GRAPH methods...")
        methods = [m for m in methods if m in ('agnes', 'graph')]
        Z = self.build_representation(features)

        if k is None:
            k_info = self.select_k(Z, k_range=k_range, n_subsamples=n_subsamples, methods=tuple(methods))
            k = k_info['k_star']
        else:
            k_info = {'k_star': int(k), 'criterion': 'user-specified', 'table': None, 'combined': None}
        self.k_info, self.k = k_info, int(k)

        clustering_results = {}
        W_ref = self._graph_affinity(Z)[0]       # graph-based (normalised-cut) score for BOTH methods
        for method in methods:
            print(f"  Applying {method.upper()} clustering (k={self.k})...")
            try:
                labels = self._cluster(method, Z, self.k)
                if labels is None or len(labels) != len(Z):
                    print(f"    Warning: {method} clustering produced invalid results")
                    continue
                metrics = self._calculate_clustering_metrics(Z, labels)
                metrics['ncut'] = self._ncut(W_ref, labels)
                metrics['ncut_norm'] = metrics['ncut'] / max(len(np.unique(labels)), 1)
                clustering_results[method] = {'labels': labels, 'metrics': metrics}
                self.cluster_labels[method] = labels
                print(f"    Silhouette: {metrics['silhouette']:.3f} | CH: {metrics['calinski_harabasz']:.1f} "
                      f"| DB: {metrics['davies_bouldin']:.3f} | NCut/k: {metrics['ncut_norm']:.3f} "
                      f"| clusters: {metrics['n_clusters']}")
            except Exception as e:
                print(f"    Error in {method} clustering: {e}")

        if not clustering_results:
            print("\nWarning: No clustering methods succeeded!")
            return {}

        # --- fully specified graph-clustering report (for the Methods section) --------------
        if 'graph' in clustering_results:
            W, sigma, nn_used = self._graph_affinity(Z)
            diag = self._graph_diagnostics(W, self.k)
            self.spectral_report = {
                'affinity': 'symmetrised (union) kNN graph with Gaussian weights (floored at 1e-10)',
                'n_neighbors': int(nn_used),
                'n_neighbors_rule': ("smallest n in {15,20,...} giving a connected graph"
                                     if self.graph_n_neighbors == 'auto' else 'fixed by user'),
                'sigma_rule': 'sigma = sigma_scale * median(kNN edge distance)',
                'sigma_scale': float(self.graph_sigma_scale), 'sigma': float(sigma),
                'graph_density': float((W > 0).sum() / (len(W) * (len(W) - 1))),
                'laplacian': 'symmetric normalised, L = I - D^-1/2 W D^-1/2',
                'n_eigenvectors_retained': self.k,
                'embedding': 'k smallest eigenvectors, rows L2-normalised (Ng-Jordan-Weiss)',
                'label_assignment': 'k-means on the row-normalised embedding',
                'kmeans_init': 'k-means++', 'kmeans_n_init': int(self.spectral_n_init),
                'random_state': int(self.seed), **diag}

        # --- protocol record (fairness) -------------------------------------------
        self.protocol = {
            'representation': self.representation_info,
            'agnes': {'linkage': self.agnes_linkage, 'metric': 'euclidean'},
            'graph': getattr(self, 'spectral_report', None),
            'k': self.k, 'k_selection': k_info['criterion'], 'seed': self.seed,
            'metrics_computed_on': 'shared representation Z (Euclidean)'}
        print("\n  MATCHED-PROTOCOL CHECK (AGNES vs GRAPH)")
        print(f"    same features/Z : {Z.shape} | same k: {self.k} | same seed: {self.seed} | "
              f"AGNES linkage: {self.agnes_linkage}")
        if 'graph' in clustering_results:
            r = self.spectral_report
            print(f"    GRAPH: kNN={r['n_neighbors']}, sigma={r['sigma']:.3f} (scale {r['sigma_scale']}), "
                  f"eigvecs={r['n_eigenvectors_retained']}, k-means++ n_init={r['kmeans_n_init']}, "
                  f"components={r['connected_components']}, eigengap={r['eigengap_k_to_k+1']:.4f}")

        if 'graph' in clustering_results and self.spectral_report['connected_components'] > 1:
            print(f"    WARNING: kNN graph has {self.spectral_report['connected_components']} connected components "
                  f"even at n_neighbors={self.spectral_report['n_neighbors']}; GRAPH labels are partly "
                  f"determined by the disconnected pieces.")
        if k_info.get('combined') is not None:
            if self.k == k_range[1]:
                print("    WARNING: selected k is the UPPER grid bound; widen k_range.")
            elif self.k == k_range[0]:
                print("    NOTE: selected k is the LOWER grid bound (stability tends to favour small k); "
                      "report the k-sensitivity table alongside.")

        if len(clustering_results) == 2:
            lab = [clustering_results[m]['labels'] for m in clustering_results]
            ari = adjusted_rand_score(*lab)
            nmi = normalized_mutual_info_score(*lab)
            self.method_agreement = {'ARI': float(ari), 'NMI': float(nmi)}
            print(f"\nMethod Agreement (AGNES vs GRAPH): ARI={ari:.3f}, NMI={nmi:.3f}")

        if run_sensitivity:
            print("  Running k / graph-parameter sensitivity analysis...")
            self.k_sensitivity = self.k_sensitivity_analysis(
                Z, k_values=range(max(2, k_range[0] - 1), k_range[1] + 1))
        return clustering_results

    # ==================================================================
    # INDEPENDENT DYNAMICAL VALIDATION OF THE CLUSTERS
    # ==================================================================
    @staticmethod
    def _holm(pvals):
        p = np.asarray(pvals, float)
        adj = np.full(p.shape, np.nan)
        ok = np.where(np.isfinite(p))[0]
        order = ok[np.argsort(p[ok])]
        run = 0.0
        for rank, i in enumerate(order):
            run = max(run, (len(order) - rank) * p[i])
            adj[i] = min(1.0, run)
        return adj

    def validate_clusters_dynamically(self, clustering_results, var=0, osc_amp_tol=1e-2,
                                      n_perm=500, trim=0.1):
        """
        Validate clusters with dynamical indicators that are NOT clustering features:
          * computed on the time window PRECEDING the feature window (disjoint samples),
          * dominant frequency (Welch PSD, physical units), spectral entropy,
          * peak-to-peak amplitude, normalised settling time (convergence),
          * phase-locking value to the mean field (Hilbert phase),
          * intra-cluster Kuramoto coherence R_within vs a label-permutation null.
        Between-cluster differences: Kruskal-Wallis H, p (Holm-corrected), epsilon^2 = H/(n-1).
        """
        if self.trajectory_data is None:
            raise ValueError("Run simulate_system() first.")
        t = self.time_points
        dt, T, N = float(t[1] - t[0]), len(t), self.n_nodes
        w = int(self.feature_window or 300)
        start, end = T - 2 * w, T - w
        disjoint = start >= 0
        if not disjoint:
            start, end = T - w, T
        X = self.trajectory_data[start:end, :, var]
        Xc = X - X.mean(axis=0)
        ptp = X.max(axis=0) - X.min(axis=0)
        osc = ptp > osc_amp_tol

        f, P = welch(Xc, fs=1.0 / dt, nperseg=min(256, len(Xc)), axis=0)
        f, P = f[1:], P[1:]
        f_dom = f[np.argmax(P, axis=0)]
        Pn = P / np.maximum(P.sum(axis=0, keepdims=True), 1e-300)
        sp_ent = -(Pn * np.log(Pn + 1e-300)).sum(axis=0) / np.log(len(f))

        full = self.trajectory_data[:, :, var]
        ref = full[-w:].mean(axis=0)
        span = np.maximum(full.max(axis=0) - full.min(axis=0), 1e-9)
        outside = np.abs(full - ref) > 0.05 * span
        last_out = np.where(outside.any(axis=0), T - 1 - np.argmax(outside[::-1], axis=0), 0)
        settle = t[last_out] / t[-1]

        phi = np.angle(hilbert(Xc, axis=0))
        cut = int(trim * len(phi))
        E = np.exp(1j * phi[cut:len(phi) - cut])
        osc_idx = np.where(osc)[0]
        plv = np.full(N, np.nan)
        R_global = np.nan
        if len(osc_idx) >= 5:
            Eo = E[:, osc_idx]
            Phi = np.angle(Eo.mean(axis=1))
            plv[osc_idx] = np.abs((Eo * np.exp(-1j * Phi)[:, None]).mean(axis=0))
            R_global = float(np.abs(Eo.mean(axis=1)).mean())

        ind = {'dominant_freq': np.where(osc, f_dom, np.nan),
               'spectral_entropy': np.where(osc, sp_ent, np.nan),
               'amplitude_ptp': ptp, 'settling_time': settle, 'plv_meanfield': plv}
        node_df = pd.DataFrame({**ind, 'oscillatory': osc})

        rows, sync_rows = [], []
        rng = np.random.default_rng(self.seed + 2)
        for method, res in clustering_results.items():
            labels = res['labels']
            for name, vals in ind.items():
                groups = [vals[(labels == c) & np.isfinite(vals)] for c in np.unique(labels)]
                groups = [g for g in groups if len(g) >= 2]
                H = p = eps2 = np.nan
                n = int(sum(len(g) for g in groups))
                if len(groups) >= 2 and np.ptp(np.concatenate(groups)) > 0:
                    try:
                        H, p = kruskal(*groups)
                        eps2 = H / (n - 1)
                    except ValueError:
                        pass
                rows.append({'method': method, 'indicator': name, 'n': n, 'H': H, 'p': p, 'epsilon2': eps2})

            if len(osc_idx) >= 5:
                Eo, lab_o = E[:, osc_idx], labels[osc_idx]

                def within_R(lbl):
                    num = den = 0.0
                    for c in np.unique(lbl):
                        cols = lbl == c
                        if cols.sum() >= 3:
                            num += cols.sum() * np.abs(Eo[:, cols].mean(axis=1)).mean()
                            den += cols.sum()
                    return num / den if den else np.nan

                obs = within_R(lab_o)
                null = np.array([within_R(rng.permutation(lab_o)) for _ in range(n_perm)])
                sync_rows.append({'method': method, 'R_within': obs, 'R_null_mean': np.nanmean(null),
                                  'R_null_95': np.nanpercentile(null, 95), 'R_global': R_global,
                                  'p_perm': (1 + np.sum(null >= obs)) / (1 + n_perm)})

        tab = pd.DataFrame(rows)
        tab['p_holm'] = self._holm(tab['p'].values)
        sync = pd.DataFrame(sync_rows)
        self.validation_results = {'table': tab, 'sync': sync, 'node_indicators': node_df,
                                   'window_samples': (int(start), int(end)), 'disjoint_from_features': bool(disjoint),
                                   'n_oscillatory_nodes': int(osc.sum())}
        print(f"  Validation window: samples {start}-{end} "
              f"({'disjoint from' if disjoint else 'SAME as'} feature window); "
              f"oscillatory nodes: {int(osc.sum())}/{N}")
        return self.validation_results

    
    @staticmethod
    def _ncut(W, labels):
        """Normalised cut of a partition on affinity W (the objective spectral clustering optimises; lower = better)."""
        tot = 0.0
        for c in np.unique(labels):
            msk = labels == c
            vol = W[msk].sum()
            tot += W[msk][:, ~msk].sum() / max(vol, 1e-12)
        return float(tot)

    def _calculate_clustering_metrics(self, features, labels):
        """Calculate comprehensive clustering quality metrics."""
        n_clusters = len(np.unique(labels))
        
        metrics = {
            'silhouette': silhouette_score(features, labels),
            'calinski_harabasz': calinski_harabasz_score(features, labels),
            'davies_bouldin': davies_bouldin_score(features, labels),
            'n_clusters': n_clusters,
        }
        
        # Additional metrics
        metrics['inertia'] = self._calculate_inertia(features, labels)
        metrics['cluster_sizes'] = np.bincount(labels)
        metrics['cluster_balance'] = np.std(metrics['cluster_sizes']) / np.mean(metrics['cluster_sizes'])
        
        return metrics
    
    def _calculate_inertia(self, features, labels):
        """Calculate within-cluster sum of squares (inertia)."""
        total_inertia = 0
        for cluster_id in np.unique(labels):
            cluster_points = features[labels == cluster_id]
            if len(cluster_points) > 0:
                centroid = np.mean(cluster_points, axis=0)
                total_inertia += np.sum((cluster_points - centroid) ** 2)
        return total_inertia
    
    def _calculate_method_agreement(self, clustering_results):
        """Calculate agreement between clustering methods using Adjusted Rand Index."""
        methods = list(clustering_results.keys())
        if len(methods) < 2:
            return 1.0
            
        labels1 = clustering_results[methods[0]]['labels']
        labels2 = clustering_results[methods[1]]['labels']
        return adjusted_rand_score(labels1, labels2)
    
    # ==================================================================
    # ONE STABILITY DEFINITION + SYSTEMATIC PARAMETER SCAN
    # ==================================================================
    @staticmethod
    def _wilson(k, n, z=1.96):
        if n == 0:
            return np.nan, np.nan
        p = k / n
        den = 1 + z * z / n
        c = (p + z * z / (2 * n)) / den
        h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
        return c - h, c + h

    @staticmethod
    def _regime_from_fosc(f_osc, lo=0.05, hi=0.95):
        """Single operational definition, based only on the late-time oscillating fraction."""
        if f_osc <= lo:
            return 'stable'          # (near) fixed point: late-time amplitude below tolerance
        if f_osc >= hi:
            return 'oscillatory'
        return 'mixed'

    def analyze_stability(self, parameter_ranges=None, n_rep=3, n_nodes=120, t_span=(0, 25), dt=0.05,
                          window=100, blowup=1e3, osc_amp_tol=1e-2, tol_grid=(1e-3, 1e-2, 1e-1),
                          f_osc_bounds=(0.05, 0.95)):
        """
        Regime analysis with ONE definition (applied identically everywhere):
          unstable    : integration breakdown (non-finite / solver failure) or max|x| > blowup
          otherwise   : f_osc = fraction of nodes whose late-time peak-to-peak amplitude
                        (last `window` samples, max over m,n,p) exceeds osc_amp_tol
                        stable (f_osc<=0.05) | mixed | oscillatory (f_osc>=0.95)
        Systematic: full alpha x beta x gamma grid, `n_rep` independent realisations
        (different node parameters / coupling weights / initial states) per cell,
        Wilson 95% CIs, and robustness to the amplitude tolerance.
        All percentages are shares of ALL runs (they sum to 100).
        Interpret results as regime changes over the tested range, not as bifurcations.
        """
        print("Performing stability analysis (single regime definition)...")
        if parameter_ranges is None:
            parameter_ranges = {'alpha': np.arange(1.0, 10.5, 1.0),
                                'beta': np.arange(0.5, 2.5, 0.5),
                                'gamma': np.arange(0.5, 2.5, 0.5)}
        grid = [(a, b, g) for a in parameter_ranges['alpha'] for b in parameter_ranges['beta']
                for g in parameter_ranges['gamma']]
        print(f"Testing {len(grid)} parameter combinations x {n_rep} realisations "
              f"= {len(grid) * n_rep} runs (n_nodes={n_nodes})")

        rows = []
        for ci, (a, b, g) in enumerate(grid):
            for rep in range(n_rep):
                seed = int(np.random.SeedSequence([self.seed, ci, rep]).generate_state(1)[0])
                s = EnhancedDynamicalSystemAnalysis(n_nodes=n_nodes, alpha=a, beta=b, gamma=g,
                                                    coupling=self.coupling, seed=seed,
                                                    kscale=self.kscale, kappa=self.kappa)
                ok = s.simulate_system(t_span=t_span, dt=dt, verbose=False)
                rec = {'alpha': a, 'beta': b, 'gamma': g, 'rep': rep, 'failure_reason': s.failure_reason,
                       'max_amplitude': np.nan}
                if ok and np.max(np.abs(s.trajectory_data)) <= blowup:
                    X = s.trajectory_data[-window:]
                    amp = (X.max(axis=0) - X.min(axis=0)).max(axis=1)      # per node
                    rec['max_amplitude'] = float(np.max(np.abs(s.trajectory_data)))
                    for tol in tol_grid:
                        rec[f'f_osc_{tol:g}'] = float(np.mean(amp > tol))
                    rec['f_osc'] = float(np.mean(amp > osc_amp_tol))
                    rec['regime'] = self._regime_from_fosc(rec['f_osc'], *f_osc_bounds)
                else:
                    rec['regime'] = 'unstable'
                    rec['max_amplitude'] = float('inf') if ok else np.nan
                    rec['f_osc'] = np.nan
                rows.append(rec)
            if (ci + 1) % 20 == 0:
                print(f"  Progress: {ci + 1}/{len(grid)} cells")

        df = pd.DataFrame(rows)
        regimes = ['stable', 'oscillatory', 'mixed', 'unstable']

        summ = []
        for par in ('alpha', 'beta', 'gamma'):
            for val in sorted(df[par].unique()):
                sub = df[df[par] == val]
                n = len(sub)
                row = {'param': par, 'value': val, 'n_runs': n}
                for r in regimes:
                    row[f'share_{r}'] = float((sub['regime'] == r).mean())
                lo, hi = self._wilson(int((sub['regime'] == 'oscillatory').sum()), n)
                row.update({'osc_ci_low': lo, 'osc_ci_high': hi, 'mean_f_osc': float(sub['f_osc'].mean())})
                summ.append(row)
        summary_df = pd.DataFrame(summ)

        tol_rows = []
        for tol in tol_grid:
            col = f'f_osc_{tol:g}'
            reg = df[col].apply(lambda f: 'unstable' if np.isnan(f) else self._regime_from_fosc(f, *f_osc_bounds))
            tol_rows.append({'osc_amp_tol': tol, **{f'share_{r}': float((reg == r).mean()) for r in regimes}})
        tol_table = pd.DataFrame(tol_rows)

        share = {r: float((df['regime'] == r).mean() * 100) for r in regimes}
        self.stability_metrics = {
            'stable_pct': share['stable'], 'oscillatory_pct': share['oscillatory'],
            'mixed_pct': share['mixed'], 'unstable_pct': share['unstable'],
            'results_df': df, 'summary_df': summary_df, 'tol_table': tol_table,
            'config': {'n_rep': n_rep, 'n_nodes': n_nodes, 't_span': t_span, 'dt': dt, 'window': window,
                       'blowup': blowup, 'osc_amp_tol': osc_amp_tol, 'f_osc_bounds': f_osc_bounds}}
        print("Stability Analysis Results (share of all runs):")
        for r in regimes:
            print(f"  {r.capitalize():<12}: {share[r]:.1f}%")
        return self.stability_metrics

    
    def create_trelliscope_plots(self, clustering_results, plots_per_page=36):
        """
        Create interactive Trelliscope plots showing individual node trajectories.
        
        This generates an HTML interface for exploring the behavior of individual nodes,
        organized by their cluster membership for easier pattern identification.
        """
        if self.trajectory_data is None or not clustering_results:
            print("No trajectory data or clustering results available for Trelliscope plots.")
            return None
        
        method = list(clustering_results.keys())[0]
        labels = clustering_results[method]['labels']
        output_dir = "trelliscope_plots"
        os.makedirs(_out(output_dir), exist_ok=True)
        
        plot_files = []
        for node in range(self.n_nodes):
            for var in range(3):
                plt.figure(figsize=(5, 4))
                plt.plot(self.time_points, self.trajectory_data[:, node, var], 
                        label=VAR_NAMES[var], linewidth=1.5)
                plt.title(f'Node {node} - {VAR_NAMES[var]}(t)  (cluster {labels[node]})')
                plt.xlabel('Time')
                plt.ylabel('State')
                plt.legend()
                plt.grid(True, alpha=0.3)
                
                filename = f"{output_dir}/node_{node}_var_{var}.png"
                plt.savefig(_out(filename), dpi=100, bbox_inches='tight')
                plt.close()
                plot_files.append(filename)
        
        # Create HTML interface with proper Unicode handling
        # Convert Greek letters to HTML entities or ASCII equivalents
        alpha_display = f"alpha={self.alpha:.2f}"
        beta_display = f"beta={self.beta:.2f}"
        gamma_display = f"gamma={self.gamma:.2f}"
        
        html_content = f"""<!DOCTYPE html>
    <html lang="en">
    <head>
        <meta charset="UTF-8">
        <meta name="viewport" content="width=device-width, initial-scale=1.0">
        <title>Trelliscope Plots - Dynamical System Analysis</title>
        <style>
            body {{ font-family: Arial, sans-serif; margin: 0; padding: 20px; background-color: #f4f4f4; }}
            .header {{ text-align: center; margin-bottom: 20px; }}
            .grid-container {{ display: grid; grid-template-columns: repeat(auto-fill, minmax(300px, 1fr)); gap: 20px; }}
            .plot-item {{ background-color: white; padding: 10px; border: 1px solid #ddd; border-radius: 5px; text-align: center; }}
            .plot-item img {{ max-width: 100%; height: auto; }}
            .pagination {{ margin-top: 20px; text-align: center; }}
            .pagination button {{ padding: 10px 20px; margin: 0 5px; cursor: pointer; background-color: #007bff; color: white; border: none; border-radius: 4px; }}
            .pagination button:disabled {{ background-color: #6c757d; cursor: not-allowed; }}
            .info {{ text-align: center; margin: 20px 0; color: #666; }}
        </style>
    </head>
    <body>
        <div class="header">
            <h1>Trelliscope Plots - Enhanced Dynamical System Analysis</h1>
            <div class="info">
                <p>Clustering Method: {method.upper()} | Total Nodes: {self.n_nodes} | Variables per Node: 3</p>
                <p>Parameters: {alpha_display}, {beta_display}, {gamma_display}</p>
            </div>
        </div>
        
        <div id="plot-grid" class="grid-container"></div>
        
        <div class="pagination">
            <button id="prev-btn">Previous</button>
            <span id="page-info"></span>
            <button id="next-btn">Next</button>
        </div>
    
        <script>
            const plotFiles = {plot_files};
            const plotsPerPage = {plots_per_page};
            let currentPage = 1;
    
            function displayPlots() {{
                const grid = document.getElementById('plot-grid');
                grid.innerHTML = '';
                const start = (currentPage - 1) * plotsPerPage;
                const end = start + plotsPerPage;
                const pagePlots = plotFiles.slice(start, end);
    
                pagePlots.forEach(file => {{
                    const div = document.createElement('div');
                    div.className = 'plot-item';
                    div.innerHTML = `<img src="${{file}}" alt="${{file}}">`;
                    grid.appendChild(div);
                }});
    
                const totalPages = Math.ceil(plotFiles.length / plotsPerPage);
                document.getElementById('page-info').textContent = 
                    `Page ${{currentPage}} of ${{totalPages}} (Showing ${{pagePlots.length}} plots)`;
                
                document.getElementById('prev-btn').disabled = currentPage === 1;
                document.getElementById('next-btn').disabled = currentPage === totalPages;
            }}
    
            document.getElementById('prev-btn').addEventListener('click', () => {{
                if (currentPage > 1) {{
                    currentPage--;
                    displayPlots();
                }}
            }});
    
            document.getElementById('next-btn').addEventListener('click', () => {{
                if (currentPage < Math.ceil(plotFiles.length / plotsPerPage)) {{
                    currentPage++;
                    displayPlots();
                }}
            }});
    
            // Initial display
            displayPlots();
        </script>
    </body>
    </html>"""
        
        # Write HTML file with explicit UTF-8 encoding
        try:
            with open(_out("trelliscope_plots.html"), "w", encoding='utf-8') as f:
                f.write(html_content)
            print("Trelliscope plots generated and saved as 'trelliscope_plots.html'. Open in a web browser.")
            return "trelliscope_plots.html"
        except Exception as e:
            print(f"Error writing HTML file: {e}")
            # Fallback: write with ASCII encoding and replace problematic characters
            try:
                with open(_out("trelliscope_plots.html"), "w", encoding='ascii', errors='replace') as f:
                    f.write(html_content)
                print("Trelliscope plots generated with ASCII encoding fallback.")
                return "trelliscope_plots.html"
            except Exception as e2:
                print(f"Failed to create Trelliscope plots: {e2}")
                return None
    
    def create_comprehensive_plots(self, clustering_results, som_metrics, features):
        """
        Generate comprehensive visualization suite for the analysis results.
        
        This creates a multi-panel figure showing various aspects of the system behavior,
        clustering results, and quality metrics in a single comprehensive view.
        """
        self.features = features
        print("Generating comprehensive visualization suite...")
        
        plt.style.use('default')
        sns.set_palette("husl")
        plt.rcParams.update({'font.size': 12, 'axes.titlesize': 13, 'axes.labelsize': 12,   # readability
                             'xtick.labelsize': 11, 'ytick.labelsize': 11, 'legend.fontsize': 10})
        
        # Create large figure with multiple subplots
        fig = plt.figure(figsize=(20, 24))
        
        # Row 1: Basic system behavior
        ax1 = plt.subplot(4, 3, 1)
        self._plot_trajectory_evolution(ax1)
        
        ax2 = plt.subplot(4, 3, 2)
        self._plot_phase_space_3d(ax2)
        
        ax3 = plt.subplot(4, 3, 3)
        self._plot_energy_evolution(ax3)
        
        # Row 2: SOM analysis
        ax4 = plt.subplot(4, 3, 4)
        self._plot_som_distance_map(ax4)
        
        ax5 = plt.subplot(4, 3, 5)
        self._plot_som_clustering_overlay(ax5, clustering_results)
        
        ax6 = plt.subplot(4, 3, 6)
        self._plot_som_quality_metrics(ax6, som_metrics)
        
        # Row 3: Clustering analysis
        ax7 = plt.subplot(4, 3, 7)
        self._plot_clustering_comparison(ax7, clustering_results)
        
        ax8 = plt.subplot(4, 3, 8)
        self._plot_cluster_validation_metrics(ax8, clustering_results)
        
        ax9 = plt.subplot(4, 3, 9)
        self._plot_feature_importance(ax9, self.features_std if self.features_std is not None else features, clustering_results)
        
        # Row 4: Advanced analysis
        ax10 = plt.subplot(4, 3, 10)
        self._plot_tsne_visualization(ax10, features, clustering_results)
        
        ax11 = plt.subplot(4, 3, 11)
        self._plot_clustering_agreement_heatmap(ax11, clustering_results)
        
        ax12 = plt.subplot(4, 3, 12)
        self._plot_cluster_size_distribution(ax12, clustering_results)
        
        plt.tight_layout(pad=3.0, rect=[0, 0, 1, 0.97])   # keep suptitle clear of panel titles
        plt.suptitle('Enhanced Dynamical System Analysis - AGNES & GRAPH Clustering Results', 
                    fontsize=16, y=0.98)
        
        return fig
    
    def _plot_trajectory_evolution(self, ax):
        """Plot trajectory evolution for selected nodes."""
        if self.trajectory_data is None:
            ax.text(0.5, 0.5, 'No trajectory data available', ha='center', va='center')
            ax.set_title('Trajectory Evolution')
            return
            
        selected_nodes = [0, 90, 180, 270]
        colors = ['red', 'blue', 'green', 'orange']
        
        selected_nodes = [n_ for n_ in selected_nodes if n_ < self.n_nodes]
        for i, node in enumerate(selected_nodes):        # m(t) only here; m, n, p are in fig_trajectories_mnp.png
            ax.plot(self.time_points, self.trajectory_data[:, node, 0], color=colors[i], lw=1.6, label=f'node {node}')
        ax.set_xlabel('Time')
        ax.set_ylabel('m(t)')
        ax.set_title('Trajectory evolution of m(t)\n(selected nodes; all three variables: fig_trajectories_mnp.png)')
        ax.grid(True, alpha=0.3)
        ax.legend(loc='upper right', fontsize=9)
    
    def _plot_phase_space_3d(self, ax):
        """Plot 2D projection of phase space for first node."""
        if self.trajectory_data is None:
            ax.text(0.5, 0.5, 'No trajectory data available', ha='center', va='center')
            ax.set_title('Phase Space Trajectory')
            return
            
        m_vals = self.trajectory_data[:, 0, 0]          # whole run (the late window is a single point for a fixed-point node)
        n_vals = self.trajectory_data[:, 0, 1]
        ax.plot(m_vals, n_vals, '-', color='0.6', lw=1)
        ax.scatter(m_vals, n_vals, c=np.arange(len(m_vals)), cmap='viridis', s=6, alpha=0.8)
        ax.plot(m_vals[0], n_vals[0], 'go', ms=8, label='start')
        ax.plot(m_vals[-1], n_vals[-1], 'r*', ms=12, label='end (equilibrium)')
        ax.legend(fontsize=9)
        ax.set_xlabel('m')
        ax.set_ylabel('n')
        ax.set_title('Phase-plane trajectory of node 0 (m-n)\ncolour = time')
        ax.grid(True, alpha=0.3)
    
    def _plot_energy_evolution(self, ax):
        """Plot total system energy over time."""
        if self.trajectory_data is None:
            ax.text(0.5, 0.5, 'No trajectory data available', ha='center', va='center')
            ax.set_title('Energy Evolution')
            return
            
        energy = np.sum(self.trajectory_data**2, axis=(1, 2))
        ax.plot(self.time_points, energy, 'b-', linewidth=1.5)
        ax.set_xlabel('Time')
        ax.set_ylabel('sum over nodes of (m^2 + n^2 + p^2)')
        ax.set_title('Sum of squared states over time\n(not a conserved energy; the system is dissipative)')
        ax.grid(True, alpha=0.3)
        
        # Add moving average if enough data points
        if len(energy) > 100:
            window = 100
            moving_avg = np.convolve(energy, np.ones(window)/window, mode='valid')
            ax.plot(self.time_points[window-1:], moving_avg, 'r--', 
                   linewidth=2, label='Moving Average')
            ax.legend()
    
    def _plot_som_distance_map(self, ax):
        """Plot SOM distance map (U-matrix)."""
        if self.som_model is None:
            ax.text(0.5, 0.5, 'No SOM model available', ha='center', va='center')
            ax.set_title('SOM Distance Map')
            return
            
        distance_map = self.som_model.distance_map()
        im = ax.imshow(distance_map, cmap='bone_r', interpolation='nearest')
        ax.set_title('SOM Distance Map\n(U-Matrix)')
        ax.set_xlabel('SOM Grid X')
        ax.set_ylabel('SOM Grid Y')
        plt.colorbar(im, ax=ax, shrink=0.8)
    
    def _plot_som_clustering_overlay(self, ax, clustering_results):
        """Plot clustering results overlaid on SOM grid."""
        if self.som_model is None or not clustering_results:
            ax.text(0.5, 0.5, 'No SOM model or clustering results', ha='center', va='center')
            ax.set_title('SOM Clustering Overlay')
            return
            
        method = list(clustering_results.keys())[0]
        labels = clustering_results[method]['labels']
        
        som_coords = np.array([self.som_model.winner(x) for x in self.som_input])
        cm_ = plt.get_cmap('tab10')
        for c in np.unique(labels):                      # discrete legend instead of a colour bar
            s_ = labels == c
            ax.scatter(som_coords[s_, 1], som_coords[s_, 0], color=cm_(int(c) % 10), s=30, alpha=0.7,
                       label=f'cluster {c}')
        ax.set_title(f'Clustering Overlay on SOM\n({method.upper()})')
        ax.set_xlabel('SOM grid column')
        ax.set_ylabel('SOM grid row')
        ax.legend(fontsize=8, loc='best')
    
    def _plot_som_quality_metrics(self, ax, som_metrics):
        """Plot SOM quality metrics."""
        if not som_metrics or 'quantization_error' not in som_metrics or 'topographic_error' not in som_metrics:
            ax.text(0.5, 0.5, 'No SOM metrics available', ha='center', va='center')
            ax.set_title('SOM Quality Metrics')
            return
            
        metrics = ['Quantization Error', 'Topographic Error']
        values = [som_metrics['quantization_error'], som_metrics['topographic_error']]
        
        bars = ax.bar(metrics, values, color=['#1f77b4', '#ff7f0e'])
        ax.set_title('SOM Quality Metrics')
        ax.set_ylabel('Error Value')
        
        for i, v in enumerate(values):
            ax.text(i, v, f'{v:.4f}', ha='center', va='bottom')
        ax.grid(True, linestyle='--', alpha=0.7)
    
    def _plot_clustering_comparison(self, ax, clustering_results):
        """Compare clustering methods performance."""
        if not clustering_results:
            ax.text(0.5, 0.5, 'No clustering results available', ha='center', va='center')
            ax.set_title('Clustering Methods Comparison')
            return
            
        methods = list(clustering_results.keys())
        # metrics live on very different scales -> every score is shown relative to the better method
        # (1 = best method for that metric; DB and NCut are lower-is-better and therefore inverted).
        metrics = [('silhouette', True), ('calinski_harabasz', True), ('davies_bouldin', False), ('ncut_norm', False)]
        metrics = [(m_, hb) for m_, hb in metrics if all(m_ in clustering_results[mm]['metrics'] for mm in methods)]
        x = np.arange(len(methods))
        width = 0.8 / max(1, len(metrics))
        for i, (metric, higher_better) in enumerate(metrics):
            raw = np.array([clustering_results[mm]['metrics'][metric] for mm in methods], float)
            rel = raw / raw.max() if higher_better else raw.min() / raw
            bars = ax.bar(x + i * width, rel, width,
                          label=metric.replace('_', ' ').replace('ncut norm', 'NCut/k').title() + (' (higher better)' if higher_better else ' (lower better)'))
            for b_, v_ in zip(bars, raw):
                ax.text(b_.get_x() + b_.get_width() / 2, b_.get_height() + 0.01, f'{v_:.2f}', ha='center', fontsize=8)
        ax.set_xlabel('Clustering method')
        ax.set_ylabel('score relative to the better method (1 = best)')
        ax.set_title('AGNES vs GRAPH: relative internal scores\n(numbers on bars = raw values)')
        ax.set_xticks(x + width * (len(metrics) - 1) / 2)
        ax.set_xticklabels([m.upper() for m in methods])
        ax.set_ylim(0, 1.18)
        ax.legend(fontsize=8, loc='lower right')
        ax.grid(True, alpha=0.3, axis='y')
    
    def _plot_cluster_validation_metrics(self, ax, clustering_results):
        """Plot cluster validation metrics in radar chart format."""
        if not clustering_results:
            ax.text(0.5, 0.5, 'No clustering results available', ha='center', va='center')
            ax.set_title('Cluster Validation Metrics')
            return
            
        methods = list(clustering_results.keys())
        metrics = ['silhouette', 'calinski_harabasz', 'davies_bouldin']
        
        # Convert to radar chart coordinates
        angles = np.linspace(0, 2 * np.pi, len(metrics), endpoint=False).tolist()
        angles += angles[:1]  # Complete the circle
        
        for method in methods:
            values = []
            for metric in metrics:
                val = clustering_results[method]['metrics'][metric]
                # Normalize values to [0,1] for radar chart
                if metric == 'silhouette':
                    values.append((val + 1) / 2)  # Silhouette ranges from -1 to 1
                elif metric == 'calinski_harabasz':
                    values.append(min(val / 1000, 1))  # Scale down large values
                elif metric == 'davies_bouldin':
                    values.append(1 / (1 + val))  # Invert and normalize
            
            values += values[:1]  # Complete the circle
            
            ax.plot(angles, values, 'o-', linewidth=2, label=method.upper())
            ax.fill(angles, values, alpha=0.25)
        
        ax.set_xticks(angles[:-1])
        ax.set_xticklabels([m.replace('_', ' ').title() for m in metrics])
        ax.set_ylim(0, 1)
        ax.set_title('Cluster Validation\nRadar Chart')
        ax.legend(loc='upper right')
        ax.grid(True)
    
    def _plot_feature_importance(self, ax, features, clustering_results):
        """Plot feature importance for clustering."""
        if not clustering_results or features is None:
            ax.text(0.5, 0.5, 'No data available for feature importance', ha='center', va='center')
            ax.set_title('Feature Importance')
            return
            
        method = list(clustering_results.keys())[0]
        labels = clustering_results[method]['labels']
        
        # named features; importance = between-cluster share of variance (eta^2) of the standardised feature
        names = FEATURE_NAMES if features.shape[1] == len(FEATURE_NAMES) else [f'feature {i}' for i in range(features.shape[1])]
        imp = np.array([_eta2(features[:, i], labels) for i in range(features.shape[1])], float)
        imp = np.nan_to_num(imp, nan=0.0)
        idx = np.argsort(imp)[::-1]
        idx = idx[imp[idx] > 1e-3][:12][::-1]                # drop features that explain nothing (constant at fixed points)
        if len(idx) == 0:
            idx = np.argsort(imp)[-3:]
        bars = ax.barh(range(len(idx)), imp[idx])
        ax.set_yticks(range(len(idx)))
        ax.set_yticklabels([names[i] for i in idx])
        ax.set_xlabel('between-cluster variance share (eta^2)')
        ax.set_title(f'Feature importance ({method.upper()} clusters)\n{len(idx)} of {features.shape[1]} features explain any variance')
        ax.grid(True, alpha=0.3, axis='x')
        for i, bar in enumerate(bars):
            bar.set_color(plt.cm.viridis(i / len(bars)))
    
    def _plot_tsne_visualization(self, ax, features, clustering_results):
        """Plot t-SNE visualization of clustering results."""
        if not clustering_results or features is None:
            ax.text(0.5, 0.5, 'No data available for t-SNE', ha='center', va='center')
            ax.set_title('t-SNE Visualization')
            return
            
        method = list(clustering_results.keys())[0]
        labels = clustering_results[method]['labels']
        
        try:
            tsne = TSNE(n_components=2, random_state=42, perplexity=min(30, len(features)-1))
            features_2d = tsne.fit_transform(self.Z if self.Z is not None else features)
            
            cm_ = plt.get_cmap('tab10')
            for c in np.unique(labels):
                s_ = labels == c
                ax.scatter(features_2d[s_, 0], features_2d[s_, 1], color=cm_(int(c) % 10), alpha=0.7, s=20,
                           label=f'cluster {c}')
            ax.set_title(f't-SNE of Z (visualisation only)\n({method.upper()} clusters)')
            ax.set_xlabel('t-SNE component 1')
            ax.set_ylabel('t-SNE component 2')
            ax.legend(fontsize=8, loc='best')
        except Exception as e:
            ax.text(0.5, 0.5, f't-SNE failed: {str(e)[:50]}...', ha='center', va='center')
            ax.set_title('t-SNE Visualization')
    
    def _plot_clustering_agreement_heatmap(self, ax, clustering_results):
        """Plot agreement heatmap between clustering methods."""
        if not clustering_results or len(clustering_results) < 2:
            ax.text(0.5, 0.5, 'Need 2+ clustering methods\nfor agreement analysis', 
                   ha='center', va='center')
            ax.set_title('Clustering Agreement')
            return
            
        methods = list(clustering_results.keys())
        n_methods = len(methods)
        agreement_matrix = np.zeros((n_methods, n_methods))
        
        for i, m1 in enumerate(methods):
            for j, m2 in enumerate(methods):
                if i <= j:
                    agreement = adjusted_rand_score(
                        clustering_results[m1]['labels'], 
                        clustering_results[m2]['labels']
                    )
                    agreement_matrix[i, j] = agreement
                    agreement_matrix[j, i] = agreement
        
        sns.heatmap(agreement_matrix, annot=True, cmap='RdYlGn', 
                   xticklabels=[m.upper() for m in methods], 
                   yticklabels=[m.upper() for m in methods], ax=ax,
                   vmin=0, vmax=1)
        ax.set_title('Clustering Method Agreement\n(Adjusted Rand Index)')
    
    def _plot_cluster_size_distribution(self, ax, clustering_results):
        """Plot distribution of cluster sizes across methods."""
        if not clustering_results:
            ax.text(0.5, 0.5, 'No clustering results available', ha='center', va='center')
            ax.set_title('Cluster Size Distribution')
            return
            
        sizes = {}
        for method, data in clustering_results.items():
            sizes[method] = data['metrics']['cluster_sizes']
        
        K_ = max(len(v) for v in sizes.values())
        sizes = {m_: np.pad(v, (0, K_ - len(v))) for m_, v in sizes.items()}
        x = np.arange(K_)
        width = 0.35 if len(sizes) == 2 else 0.25
        
        for i, (method, size) in enumerate(sizes.items()):
            offset = (i - 0.5) * width if len(sizes) == 2 else (i - 1) * width
            ax.bar(x + offset, size, width, label=method.upper(), alpha=0.7)
        
        ax.set_xticks(x)
        ax.set_xlabel('Cluster index')
        ax.set_ylabel('Number of nodes')
        ax.set_title('Cluster Size Distribution\nAcross Methods')
        ax.legend()
        ax.grid(True, alpha=0.3, axis='y')
    
    def save_analysis_results(self, filename_prefix='agnes_graph_analysis'):
        """Save comprehensive analysis results to files."""
        filename_prefix = _out(filename_prefix)
        print(f"Saving analysis results with prefix: {filename_prefix}")
        results = {}
        
        # Save trajectory data
        if self.trajectory_data is not None:
            results['trajectory_data'] = {
                'data': self.trajectory_data,
                'time_points': self.time_points,
                'parameters': {
                    'alpha': self.alpha,
                    'beta': self.beta, 
                    'gamma': self.gamma,
                    'n_nodes': self.n_nodes
                }
            }
            
        # Save features
        if self.features is not None:
            results['features'] = self.features
            
        # Save clustering results
        if hasattr(self, 'cluster_labels') and self.cluster_labels:
            results['clustering'] = self.cluster_labels
            
        # Save stability metrics
        if hasattr(self, 'stability_metrics'):
            results['stability'] = self.stability_metrics
            
        # Save SOM model state
        if self.som_model is not None:
            try:
                results['som'] = {
                    'weights': self.som_model.get_weights(),
                    'grid_size': tuple(self.som_model.get_weights().shape[:2])
                }
            except Exception as e:
                print(f"Could not save SOM model: {e}")
        
        # revision outputs
        revision = {k_: getattr(self, k_, None) for k_ in
                    ('k', 'k_info', 'k_sensitivity', 'protocol', 'spectral_report', 'representation_info',
                     'method_agreement', 'validation_results')}
        results['revision'] = revision
        try:
            def _js(o):
                if isinstance(o, (np.integer,)): return int(o)
                if isinstance(o, (np.floating,)): return float(o)
                if isinstance(o, np.ndarray): return o.tolist()
                return str(o)
            with open(f'{filename_prefix}_protocol.json', 'w') as fh:
                json.dump(self.protocol if hasattr(self, 'protocol') else {}, fh, indent=2, default=_js)
            print(f"Protocol saved to {filename_prefix}_protocol.json")
            if getattr(self, 'k_sensitivity', None) is not None:
                self.k_sensitivity.to_csv(f'{filename_prefix}_k_sensitivity.csv', index=False)
            vr = getattr(self, 'validation_results', None)
            if vr is not None:
                vr['table'].to_csv(f'{filename_prefix}_dynamical_validation.csv', index=False)
            if hasattr(self, 'stability_metrics'):
                self.stability_metrics['summary_df'].to_csv(f'{filename_prefix}_stability_summary.csv', index=False)
        except Exception as e:
            print(f"Could not save revision tables: {e}")

        # Save the arrays used by the figure scripts (plain NumPy archive, no pickle)
        try:
            np.savez_compressed(
                f'{filename_prefix}_results.npz',
                trajectory_data=np.asarray(results['trajectory_data']['data']),
                time_points=np.asarray(results['trajectory_data']['time_points']),
                features=np.asarray(results['features'], float),
                som_weights=np.asarray(results['som']['weights']))
            print(f"Results saved to {filename_prefix}_results.npz")
        except Exception as e:
            print(f"Error saving results archive: {e}")

        # Save summary statistics to CSV
        try:
            summary_data = []
            
            if hasattr(self, 'stability_metrics'):
                summary_data.extend([
                    {'metric': 'stability_stable_pct', 'value': self.stability_metrics.get('stable_pct', 0)},
                    {'metric': 'stability_oscillatory_pct', 'value': self.stability_metrics.get('oscillatory_pct', 0)},
                    {'metric': 'stability_mixed_pct', 'value': self.stability_metrics.get('mixed_pct', 0)},
                    {'metric': 'stability_unstable_pct', 'value': self.stability_metrics.get('unstable_pct', 0)}
                ])
                
            if hasattr(self, 'cluster_labels') and self.cluster_labels:
                for method, labels in self.cluster_labels.items():
                    summary_data.append({
                        'metric': f'clusters_{method}_count',
                        'value': len(np.unique(labels))
                    })
                    
            if summary_data:
                summary_df = pd.DataFrame(summary_data)
                summary_df.to_csv(f'{filename_prefix}_summary.csv', index=False)
                print(f"Summary saved to {filename_prefix}_summary.csv")
                
        except Exception as e:
            print(f"Error saving summary CSV: {e}")
            
        return results

    def create_revision_plots(self, clustering_results):
        """
        Diagnostics added for the revision (2x3 figure):
 k-selection stability curve; silhouette and Davies-Bouldin vs k
                  (band = range over graph hyper-parameters)
 effect sizes of dynamical indicators; intra-cluster coherence vs null
 regime shares vs alpha (Wilson 95% CI for the oscillatory share)
        """
        fig, axes = plt.subplots(2, 3, figsize=(18, 10))
        ki = getattr(self, 'k_info', None)
        ks = getattr(self, 'k_sensitivity', None)

        ax = axes[0, 0]
        if ki is not None and ki.get('table') is not None:
            for method, g in ki['table'].groupby('method'):
                ax.errorbar(g['k'], g['stability_mean'], yerr=g['stability_sd'], marker='o', capsize=2,
                            label=method.upper(), alpha=0.8)
            ax.plot(ki['combined'].index, ki['combined'].values, 'k--', lw=2, label='mean (selection)')
            ax.axvline(self.k, color='r', ls=':', label=f'k*={self.k}')
            ax.set_xlabel('k'); ax.set_ylabel('Subsample stability (ARI)')
            ax.set_title('k selection (independent of silhouette)'); ax.legend(fontsize=8)
        else:
            ax.text(0.5, 0.5, 'k was user-specified', ha='center', va='center')
        ax.grid(alpha=0.3)

        for ax, metric, title in ((axes[0, 1], 'silhouette', 'Silhouette vs k (reported, not used for k)'),
                                  (axes[0, 2], 'davies_bouldin', 'Davies-Bouldin vs k (lower is better)')):
            if ks is not None:
                a = ks[ks['method'] == 'agnes']
                ax.plot(a['k'], a[metric], 'o-', label='AGNES')
                g = ks[ks['method'] == 'graph']
                d = g[g['is_default']]
                ax.plot(d['k'], d[metric], 's-', label='GRAPH (default)')
                rng_ = g.groupby('k')[metric].agg(['min', 'max'])
                ax.fill_between(rng_.index, rng_['min'], rng_['max'], alpha=0.2, color='C1',
                                label='GRAPH range over graph params')
                ax.axvline(self.k, color='r', ls=':')
                ax.set_xlabel('k'); ax.set_ylabel(metric); ax.legend(fontsize=8)
            ax.set_title(title); ax.grid(alpha=0.3)

        ax = axes[1, 0]
        vr = getattr(self, 'validation_results', None)
        if vr is not None and len(vr['table']):
            piv = vr['table'].pivot(index='indicator', columns='method', values='epsilon2')
            piv.plot.barh(ax=ax)
            ax.set_xlabel('epsilon^2 (Kruskal-Wallis effect size)')
            ax.set_title('Dynamical indicators vs clusters')
        else:
            ax.text(0.5, 0.5, 'Run validate_clusters_dynamically()', ha='center', va='center')
        ax.grid(alpha=0.3, axis='x')

        ax = axes[1, 1]
        if vr is not None and len(vr['sync']):
            s = vr['sync']
            x = np.arange(len(s))
            ax.bar(x - 0.2, s['R_within'], 0.4, label='R within clusters')
            ax.bar(x + 0.2, s['R_null_mean'], 0.4, yerr=s['R_null_95'] - s['R_null_mean'],
                   label='permutation null (mean, 95%)', alpha=0.7)
            ax.set_xticks(x); ax.set_xticklabels([m.upper() for m in s['method']])
            for xi, p in zip(x, s['p_perm']):
                ax.text(xi - 0.2, s['R_within'].iloc[xi], f'p={p:.3f}', ha='center', va='bottom', fontsize=8)
            ax.set_ylabel('Kuramoto order parameter R'); ax.legend(fontsize=8)
            ax.set_title('Intra-cluster phase coherence')
        else:
            ax.text(0.5, 0.5, 'Too few oscillatory nodes for phase analysis', ha='center', va='center')
        ax.grid(alpha=0.3, axis='y')

        ax = axes[1, 2]
        sm = getattr(self, 'stability_metrics', None)
        if sm is not None:
            a = sm['summary_df']
            a = a[a['param'] == 'alpha']
            for r, c in (('stable', 'C2'), ('oscillatory', 'C0'), ('mixed', 'C1'), ('unstable', 'C3')):
                ax.plot(a['value'], a[f'share_{r}'], 'o-', color=c, label=r)
            ax.fill_between(a['value'], a['osc_ci_low'], a['osc_ci_high'], color='C0', alpha=0.2)
            ax.set_xlabel('alpha'); ax.set_ylabel('Share of runs'); ax.set_ylim(-0.02, 1.02)
            ax.set_title('Regime shares vs alpha\n(pooled over beta, gamma, realisations)'); ax.legend(fontsize=8)
        else:
            ax.text(0.5, 0.5, 'Run analyze_stability()', ha='center', va='center')
        ax.grid(alpha=0.3)

        plt.tight_layout()
        return fig


# ============================================================================
# EXTENDED ANALYSIS SUITE
# ----------------------------------------------------------------------------
# State-space analysis, null models, benchmarks, coupling and size scans, attractor search.
# Each one writes CSV tables (and a figure where useful) into OUTPUT_DIR.
# ============================================================================
import copy
import io
import contextlib
import time
from scipy.stats import spearmanr, pearsonr, wilcoxon, kruskal as _kruskal
from scipy.optimize import linear_sum_assignment
from sklearn.cluster import DBSCAN
from sklearn.mixture import GaussianMixture

try:
    from joblib import Parallel, delayed
    JOBLIB_AVAILABLE = True
except ImportError:                                           # pragma: no cover
    JOBLIB_AVAILABLE = False

# ---- run configuration (laptop-friendly defaults; NODE360_QUICK=1 gives a fast smoke-test) ----------
QUICK = os.environ.get('NODE360_QUICK', '0') == '1'
N_JOBS = int(os.environ.get('NODE360_N_JOBS', max(1, min(4, (os.cpu_count() or 2) // 2))))
CFG = dict(
    n_null=200 if not QUICK else 20,               # surrogate datasets for the null-model comparison
    n_null_perm=100 if not QUICK else 10,
    sizes=(60, 120, 240, 360, 480, 720) if not QUICK else (60, 120),
    size_seeds=3 if not QUICK else 1,
    scan_points=7 if not QUICK else 3,
    scan_seeds=3 if not QUICK else 1,
    scan_nodes=180 if not QUICK else 90,
    attractor_nodes=60 if not QUICK else 12,
    attractor_ics=30 if not QUICK else 12,
    coupling_nodes=120 if not QUICK else 60,
    coupling_seeds=2 if not QUICK else 1,
    reliability_runs=12 if not QUICK else 3,
    quick_k_range=(3, 12),
    quick_subsamples=8 if not QUICK else 4,
    planted_noise=(0.02, 0.1, 0.2, 0.4) if not QUICK else (0.02, 0.2),
)

VAR_NAMES = ('m', 'n', 'p')
STAT_NAMES = ('mean', 'std', 'var', 'skew', 'kurt', 'range', 'iqr', 'mean_abs_diff', 'std_diff',
              'spec_mean', 'spec_std', 'dom_freq_bin')
FEATURE_NAMES = [f'{v}_{s}' for v in VAR_NAMES for s in STAT_NAMES]          # 3 x 12 = 36 features
STAT_DEFINITIONS = {
    'mean': 'arithmetic mean of x(t) over the feature window',
    'std': 'standard deviation of x(t)',
    'var': 'variance of x(t)',
    'skew': 'skewness (3rd standardised moment; 0 if std<1e-10)',
    'kurt': 'excess kurtosis (4th standardised moment - 3; 0 if std<1e-10)',
    'range': 'max(x) - min(x)',
    'iqr': '75th - 25th percentile of x',
    'mean_abs_diff': 'mean of |x(t_k+1) - x(t_k)|',
    'std_diff': 'standard deviation of x(t_k+1) - x(t_k)',
    'spec_mean': 'mean of |FFT(x)| over bins 1..L/2-1',
    'spec_std': 'standard deviation of |FFT(x)| over bins 1..L/2-1',
    'dom_freq_bin': 'index of the largest |FFT(x)| bin among bins 1..L/2-1',
}


def _quiet(fn, *args, **kwargs):
    """Call fn with stdout suppressed (the pipeline methods are chatty)."""
    with contextlib.redirect_stdout(io.StringIO()):
        return fn(*args, **kwargs)


def _fork(analyzer):
    """Shallow copy of an analyzer whose results containers can be changed without touching the original."""
    b = copy.copy(analyzer)
    b.cluster_labels = {}
    return b


def _pmap(fn, items, n_jobs=None):
    """Parallel map (joblib/loky) with a serial fallback."""
    n_jobs = N_JOBS if n_jobs is None else n_jobs
    if JOBLIB_AVAILABLE and n_jobs > 1 and len(items) > 1:
        try:
            return Parallel(n_jobs=n_jobs)(delayed(fn)(it) for it in items)
        except Exception as e:                                   # e.g. worker start-up problem in Jupyter / Windows
            print(f"  (parallel run failed: {type(e).__name__}: {str(e)[:80]}; repeating serially)")
    return [fn(it) for it in items]


def _savefig(name, dpi=200):
    plt.savefig(_out(name), dpi=dpi, bbox_inches='tight')
    if SHOW_PLOTS:
        plt.show()
    plt.close('all')
    print(f"  saved {_out(name)}")


def _vi(a, b):
    """Variation of information between two partitions (nats)."""
    a, b = np.asarray(a), np.asarray(b)
    n = len(a)
    ua, ia = np.unique(a, return_inverse=True)
    ub, ib = np.unique(b, return_inverse=True)
    P = np.zeros((len(ua), len(ub)))
    np.add.at(P, (ia, ib), 1.0)
    P /= n
    pa, pb = P.sum(1), P.sum(0)
    nz = P > 0
    mi = (P[nz] * np.log(P[nz] / (pa[:, None] * pb[None, :])[nz])).sum()
    ha, hb = -(pa * np.log(pa)).sum(), -(pb * np.log(pb)).sum()
    return float(ha + hb - 2 * mi)


def _matched_agreement(a, b):
    """Fraction of nodes on which two partitions agree after optimal (Hungarian) label matching."""
    a, b = np.asarray(a), np.asarray(b)
    ua, ub = np.unique(a), np.unique(b)
    M = np.array([[np.sum((a == x) & (b == y)) for y in ub] for x in ua])
    r, c = linear_sum_assignment(-M)
    return float(M[r, c].sum() / len(a))


def _eta2(x, labels):
    """Between-cluster share of variance (one-way ANOVA eta^2) of a variable."""
    x = np.asarray(x, float)
    ok = np.isfinite(x)
    x, lab = x[ok], np.asarray(labels)[ok]
    tot = np.sum((x - x.mean()) ** 2)
    if tot <= 0:
        return np.nan
    bet = sum(np.sum(lab == c) * (x[lab == c].mean() - x.mean()) ** 2 for c in np.unique(lab))
    return float(bet / tot)


def _kw_eps2(x, labels):
    """Kruskal-Wallis H, p and epsilon^2 of a variable across clusters."""
    x = np.asarray(x, float)
    groups = [x[(labels == c) & np.isfinite(x)] for c in np.unique(labels)]
    groups = [g for g in groups if len(g) >= 2]
    n = sum(len(g) for g in groups)
    if len(groups) < 2 or n < 3 or np.ptp(np.concatenate(groups)) == 0:
        return np.nan, np.nan, np.nan
    H, p = _kruskal(*groups)
    return float(H), float(p), float(H / (n - 1))


# ============================================================================
# feature definition table (all retained features, named and defined)
# ============================================================================
def feature_definition_table():
    rows = []
    for vi, v in enumerate(VAR_NAMES):
        for si, s in enumerate(STAT_NAMES):
            rows.append({'index': vi * len(STAT_NAMES) + si, 'name': f'{v}_{s}', 'variable': v, 'statistic': s,
                         'definition': STAT_DEFINITIONS[s] + f'; computed on variable {v}(t)'})
    df = pd.DataFrame(rows)
    df.to_csv(_out('feature_definitions.csv'), index=False)
    print(f"  feature definition table: {len(df)} features "
          f"({len(VAR_NAMES)} variables x {len(STAT_NAMES)} statistics) -> feature_definitions.csv")
    return df


# ============================================================================
# EXACT FIXED POINTS + LINEAR STABILITY (state-space analysis)
# ----------------------------------------------------------------------------
# For coupling='self' (kappa = 0) the nodes are independent 3-D systems.  Eliminating n and p gives a
# QUADRATIC equation for m*, i.e. every node has at most TWO equilibria, found exactly (no search).
# ============================================================================
def _node_fixed_points(a, b, d, e, f, alpha, beta, gamma):
    """
    All real equilibria (m*, n*, p*) of one node and the eigenvalues of its 3x3 Jacobian.
      a = row sum of Kzz (acts on m and p), b = row sum of Kyy (acts on n).
        0 = -n - p + a(alpha - m)         ->  n = a(alpha - m) - p
        0 =  m + d n + b(beta - n)
        0 =  e - f p + m p + a(gamma - p) ->  p = (e + a gamma) / (f + a - m)
    """
    q = 1.0 - (d - b) * a
    c0 = (d - b) * a * alpha + b * beta
    roots = np.roots([-q, q * (f + a) - c0, c0 * (f + a) - (d - b) * (e + a * gamma)])
    out = []
    for r in roots:
        if abs(r.imag) > 1e-9:
            continue
        mm = float(r.real)
        D = f + a - mm
        if abs(D) < 1e-12:
            continue
        p = (e + a * gamma) / D
        n = a * (alpha - mm) - p
        J = np.array([[-a, -1.0, -1.0], [1.0, d - b, 0.0], [p, 0.0, -f + mm - a]])
        out.append((mm, n, p, np.linalg.eigvals(J)))
    return out


def fixed_point_analysis(analyzer, save=True):
    """
    Exact equilibria and linear stability of every node (valid for kappa = 0).
    Returns a node table with the stable equilibrium, its eigenvalues, relaxation time and the
    nearby unstable equilibrium (basin boundary), and checks the simulated end state against it.
    """
    if analyzer.kappa != 0.0:
        print("  fixed_point_analysis: exact per-node solution needs kappa=0; use network_linear_stability().")
        return None
    N = analyzer.n_nodes
    rows = []
    for i in range(N):
        fps = _node_fixed_points(analyzer._Kzz_rs[i], analyzer._Kyy_rs[i], analyzer.d_params[i],
                                 analyzer.e_params[i], analyzer.f_params[i],
                                 analyzer.alpha, analyzer.beta, analyzer.gamma)
        stable = [x for x in fps if x[3].real.max() < 0]
        unstab = [x for x in fps if x[3].real.max() >= 0]
        rec = {'node': i, 'n_fixed_points': len(fps), 'n_stable': len(stable)}
        if stable:
            m_, n_, p_, ev = min(stable, key=lambda x: -x[3].real.max())
            lead = ev[np.argmax(ev.real)]
            rec.update({'m_star': m_, 'n_star': n_, 'p_star': p_,
                        'max_re_lambda': float(ev.real.max()),
                        'tau_relax': float(-1.0 / ev.real.max()),
                        'lead_im': float(abs(lead.imag)),
                        'is_focus': bool(abs(lead.imag) > 1e-9),
                        'eig_re1': float(np.sort(ev.real)[0]), 'eig_re2': float(np.sort(ev.real)[1]),
                        'eig_re3': float(np.sort(ev.real)[2])})
            if unstab:
                u = unstab[0]
                rec.update({'unstable_m': u[0], 'unstable_n': u[1], 'unstable_p': u[2],
                            'unstable_max_re': float(u[3].real.max()),
                            'basin_margin': float(np.linalg.norm(np.array(u[:3]) - np.array([m_, n_, p_])))})
        rows.append(rec)
    df = pd.DataFrame(rows)
    if analyzer.trajectory_data is not None:
        fin = analyzer.trajectory_data[-1]
        err = np.linalg.norm(fin - df[['m_star', 'n_star', 'p_star']].values, axis=1)
        df['sim_vs_exact_err'] = err
    df['damping_ratio'] = -df['max_re_lambda'] / np.sqrt(df['max_re_lambda'] ** 2 + df['lead_im'] ** 2)
    analyzer.fixed_points = df
    if save:
        df.to_csv(_out('fixed_point_analysis.csv'), index=False)
    s = {'n_nodes': N,
         'fixed_points_per_node': {int(k_): int(v_) for k_, v_ in pd.Series(df['n_fixed_points']).value_counts().sort_index().items()},
         'nodes_with_exactly_one_stable_fp': int((df['n_stable'] == 1).sum()),
         'frac_focus': float(df['is_focus'].mean()),
         'tau_min': float(df['tau_relax'].min()), 'tau_median': float(df['tau_relax'].median()),
         'tau_max': float(df['tau_relax'].max()),
         'max_re_lambda_worst': float(df['max_re_lambda'].max())}
    if 'sim_vs_exact_err' in df:
        s['sim_vs_exact_err_median'] = float(df['sim_vs_exact_err'].median())
        s['sim_vs_exact_err_max'] = float(df['sim_vs_exact_err'].max())
    analyzer.fixed_point_summary = s
    print("  State-space analysis (exact equilibria + linear stability, per node):")
    print(f"    equilibria per node: {s['fixed_points_per_node']} | nodes with exactly one stable equilibrium: "
          f"{s['nodes_with_exactly_one_stable_fp']}/{N}")
    print(f"    stable equilibria that are foci (damped oscillation): {100 * s['frac_focus']:.1f}% | "
          f"relaxation time tau = -1/max Re(lambda): {s['tau_min']:.2f} .. {s['tau_max']:.2f} "
          f"(median {s['tau_median']:.2f}); worst Re(lambda) = {s['max_re_lambda_worst']:.3f}")
    if 'sim_vs_exact_err_max' in s:
        print(f"    |simulated end state - exact stable equilibrium|: median {s['sim_vs_exact_err_median']:.1e}, "
              f"max {s['sim_vs_exact_err_max']:.1e}  (=> late-window features are fixed-point values, not "
              f"integration noise)")
    return df


def _full_jacobian(analyzer, state):
    """Analytic 3N x 3N Jacobian of the full model (any kappa) at a state of shape (N,3)."""
    N = analyzer.n_nodes
    kap = analyzer.kappa
    Kz, Ky = analyzer.Kzz, analyzer.Kyy
    rz, ry = analyzer._Kzz_rs, analyzer._Kyy_rs
    mm, pp = state[:, 0], state[:, 2]
    I = np.eye(N)
    Jmm = -(1 + kap) * np.diag(rz) + kap * Kz
    Jnn = np.diag(analyzer.d_params) - (1 + kap) * np.diag(ry) + kap * Ky
    Jpp = np.diag(-analyzer.f_params + mm - (1 + kap) * rz) + kap * Kz
    Z0 = np.zeros((N, N))
    return np.block([[Jmm, -I, -I], [I, Jnn, Z0], [np.diag(pp), Z0, Jpp]])


def network_linear_stability(analyzer, state=None):
    """Linear stability of the end state of the FULL network (valid for any kappa, kscale)."""
    if state is None:
        state = analyzer.trajectory_data[-1]
    ev = np.linalg.eigvals(_full_jacobian(analyzer, state))
    mre = float(ev.real.max())
    return {'max_re_lambda': mre, 'tau_max': float(-1.0 / mre) if mre < 0 else np.inf,
            'frac_complex_modes': float(np.mean(np.abs(ev.imag) > 1e-9)), 'stable': bool(mre < 0)}


# ============================================================================
# alpha, beta, gamma are OFFSETS: effect on equilibria vs effect of the coupling scale
# ============================================================================
def offsets_vs_coupling_strength(analyzer):
    rows = []
    N = analyzer.n_nodes

    def summarise(alpha, beta, gamma, kscale, label, value):
        ms, ns, ps, taus = [], [], [], []
        for i in range(N):
            fps = _node_fixed_points(kscale * analyzer._Kzz_rs[i] / analyzer.kscale,
                                     kscale * analyzer._Kyy_rs[i] / analyzer.kscale,
                                     analyzer.d_params[i], analyzer.e_params[i], analyzer.f_params[i],
                                     alpha, beta, gamma)
            st = [x for x in fps if x[3].real.max() < 0]
            if st:
                x = min(st, key=lambda y: -y[3].real.max())
                ms.append(x[0]); ns.append(x[1]); ps.append(x[2]); taus.append(-1 / x[3].real.max())
        rows.append({'varied': label, 'value': value, 'mean_m_star': np.mean(ms), 'mean_n_star': np.mean(ns),
                     'mean_p_star': np.mean(ps), 'mean_tau': np.mean(taus), 'sd_m_star': np.std(ms),
                     'n_nodes_stable': len(ms)})

    a0, b0, g0, ks0 = analyzer.alpha, analyzer.beta, analyzer.gamma, analyzer.kscale
    for v in (1, 2, 4, 6, 8, 10):
        summarise(v, b0, g0, ks0, 'alpha', v)
    for v in (0.5, 1.0, 1.5, 2.0):
        summarise(a0, v, g0, ks0, 'beta', v)
    for v in (0.5, 1.0, 1.5, 2.0):
        summarise(a0, b0, v, ks0, 'gamma', v)
    for v in (0.25, 0.5, 1.0, 2.0, 4.0):
        summarise(a0, b0, g0, v, 'K_scale', v)
    df = pd.DataFrame(rows)
    df.to_csv(_out('offsets_vs_coupling_strength.csv'), index=False)
    print("  alpha/beta/gamma act as offsets; K_scale sets the relaxation rate (mean values over nodes):")
    print(df.round(3).to_string(index=False))
    return df


# ============================================================================
# COUPLING-STRENGTH SCAN: is there a coupling-driven transition?
# ----------------------------------------------------------------------------
# Simulate each setting up to a long horizon; report the oscillatory fraction measured at the
# SAME horizon as the main run (T_short) and at T_long, plus the linear-stability prediction.
# ============================================================================
def _coupling_scan_one(args):
    kscale, kappa, seed, n_nodes, alpha, beta, gamma, T_short, T_long, dt, tol = args
    a = EnhancedDynamicalSystemAnalysis(n_nodes=n_nodes, alpha=alpha, beta=beta, gamma=gamma, seed=seed,
                                        coupling='diffusive' if kappa != 0 else 'self', kscale=kscale, kappa=kappa)
    ok = a.simulate_system(t_span=(0, T_long), dt=dt, verbose=False)
    rec = {'K_scale': kscale, 'kappa': kappa, 'seed': seed, 'sim_ok': ok}
    if not ok:
        return rec
    n_short = int(round(T_short / dt)) + 1
    w = int(round(5.0 / dt))                                       # 5 time units late window

    def f_osc(X):
        amp = (X.max(axis=0) - X.min(axis=0)).max(axis=1)
        return float(np.mean(amp > tol))
    rec['f_osc_short'] = f_osc(a.trajectory_data[n_short - w:n_short])
    rec['f_osc_long'] = f_osc(a.trajectory_data[-w:])
    ls = network_linear_stability(a)
    rec.update({'max_re_lambda': ls['max_re_lambda'], 'tau_max': ls['tau_max'],
                'frac_complex_modes': ls['frac_complex_modes'], 'linearly_stable': ls['stable']})
    return rec


def coupling_strength_scan(analyzer, T_short=25.0, T_long=250.0, dt=0.05, tol=1e-2):
    N, seeds = CFG['coupling_nodes'], range(1, CFG['coupling_seeds'] + 1)
    settings = [(ks, 0.0) for ks in (0.02, 0.05, 0.1, 0.25, 0.5, 1.0, 2.0, 4.0)]
    settings += [(1.0, kp) for kp in (0.5, 2.0, 8.0)] + [(0.05, 2.0)]
    jobs = [(ks, kp, sd, N, analyzer.alpha, analyzer.beta, analyzer.gamma, T_short, T_long, dt, tol)
            for ks, kp in settings for sd in seeds]
    t0 = time.time()
    res = pd.DataFrame(_pmap(_coupling_scan_one, jobs))
    res.to_csv(_out('coupling_scan_runs.csv'), index=False)
    g = res.groupby(['K_scale', 'kappa']).agg(
        f_osc_T25=('f_osc_short', 'mean'), f_osc_T250=('f_osc_long', 'mean'),
        max_re_lambda=('max_re_lambda', 'max'), tau_max=('tau_max', 'max'),
        frac_complex_modes=('frac_complex_modes', 'mean'), all_linearly_stable=('linearly_stable', 'all'),
        n_runs=('seed', 'count')).reset_index()
    g['tau_max_over_T25'] = g['tau_max'] / T_short
    g.to_csv(_out('coupling_scan_summary.csv'), index=False)
    print(f"  Coupling-strength scan ({N} nodes, {len(list(seeds))} seeds, {time.time() - t0:.0f}s): "
          f"oscillatory fraction at T={T_short:g} vs T={T_long:g}")
    print(g.round(3).to_string(index=False))
    s = g[g['kappa'] == 0]
    fig, ax = plt.subplots(1, 2, figsize=(12, 4.5))
    ax[0].semilogx(s['K_scale'], s['f_osc_T25'], 'o-', label=f'observed at T={T_short:g} (as in main run)')
    ax[0].semilogx(s['K_scale'], s['f_osc_T250'], 's-', label=f'observed at T={T_long:g}')
    ax[0].set_xlabel('K scale (strength of the K-weighted terms)')
    ax[0].set_ylabel('fraction of nodes with late-time amplitude > 0.01')
    ax[0].set_title('Apparent "transition" vs K scale\n(disappears when the run is long enough)')
    ax[0].legend(fontsize=9); ax[0].grid(alpha=0.3)
    ax[1].loglog(s['K_scale'], s['tau_max'], 'o-', color='C3', label='slowest relaxation time (linear theory)')
    ax[1].axhline(T_short, color='k', ls='--', label=f'simulation horizon T={T_short:g}')
    ax[1].set_xlabel('K scale'); ax[1].set_ylabel('relaxation time tau_max')
    ax[1].set_title('All runs are linearly stable (Re lambda < 0);\noscillations are damped transients')
    ax[1].legend(fontsize=9); ax[1].grid(alpha=0.3, which='both')
    plt.tight_layout()
    _savefig('fig_coupling_scan.png')
    analyzer.coupling_scan = g
    return g


# ============================================================================
# raw feature variances, solver-tolerance sensitivity, transient-window analysis
# ============================================================================
def raw_feature_variance(analyzer):
    """Raw (un-standardised) variance of every feature, with and without fixed-point handling."""
    f_raw = _quiet(_fork(analyzer).extract_features, window_size=analyzer.feature_window or 300, dynamic_tol=None)
    f_fix = analyzer.features if analyzer.features is not None else f_raw
    X = analyzer.trajectory_data[-(analyzer.feature_window or 300):]
    ptp = (X.max(axis=0) - X.min(axis=0)).max(axis=1)
    df = pd.DataFrame({'feature': FEATURE_NAMES, 'raw_variance_no_fixed_point_handling': f_raw.var(axis=0),
                       'raw_variance_with_fixed_point_handling': f_fix.var(axis=0),
                       'median_abs_value_no_handling': np.median(np.abs(f_raw), axis=0)})
    df.to_csv(_out('raw_feature_variances.csv'), index=False)
    analyzer.window_ptp = ptp
    print(f"  Late-window amplitude: median peak-to-peak = {np.median(ptp):.2e}, max = {ptp.max():.2e} "
          f"(nodes above the 0.01 tolerance: {int((ptp > 1e-2).sum())}/{len(ptp)})")
    tiny = int((df['raw_variance_no_fixed_point_handling'] < 1e-12).sum())
    print(f"  {tiny}/{len(df)} features have raw variance < 1e-12 across nodes (they carry only numerical residuals "
          f"unless set to 0 by the fixed-point rule); raw variances saved to raw_feature_variances.csv")
    return df


def solver_tolerance_sensitivity(analyzer):
    """Re-simulate with different solver tolerances; do the clusters change?  (with / without fixed-point rule)"""
    k = analyzer.k
    tols = [(1e-6, 1e-8), (1e-8, 1e-10), (1e-10, 1e-12)]
    rows, base = [], {}
    w = analyzer.feature_window or 300
    t_span = (analyzer.time_points[0], analyzer.time_points[-1])
    dt = analyzer.time_points[1] - analyzer.time_points[0]
    for mode, tol in (('fixed-point rule ON (tol=1e-2)', FEATURE_DYNAMIC_TOL), ('fixed-point rule OFF', None)):
        for rtol, atol in tols:
            b = _fork(analyzer)
            if not b.simulate_system(t_span=t_span, dt=dt, rtol=rtol, atol=atol, verbose=False):
                continue
            F = _quiet(b.extract_features, window_size=w, dynamic_tol=tol)
            Z = _quiet(b.build_representation, F)
            labs = {m_: b._cluster(m_, Z, k) for m_ in ('agnes', 'graph')}
            if (rtol, atol) == (1e-8, 1e-10):
                base[mode] = labs
            rows.append({'features': mode, 'rtol': rtol, 'atol': atol, 'Z_dim': Z.shape[1],
                         'labels': labs, 'silhouette_agnes': silhouette_score(Z, labs['agnes']),
                         'silhouette_graph': silhouette_score(Z, labs['graph'])})
    out = []
    for r in rows:
        b0 = base[r['features']]
        out.append({'features': r['features'], 'rtol': f"{r['rtol']:.0e}", 'atol': f"{r['atol']:.0e}", 'Z_dim': r['Z_dim'],
                    'silhouette_agnes': r['silhouette_agnes'], 'silhouette_graph': r['silhouette_graph'],
                    'ARI_vs_default_agnes': adjusted_rand_score(b0['agnes'], r['labels']['agnes']),
                    'ARI_vs_default_graph': adjusted_rand_score(b0['graph'], r['labels']['graph'])})
    df = pd.DataFrame(out)
    df.to_csv(_out('solver_tolerance_sensitivity.csv'), index=False)
    print(f"  Solver-tolerance sensitivity (k={k} fixed; ARI of clusters vs the default rtol=1e-8/atol=1e-10 run):")
    print(df.round(3).to_string(index=False))
    return df


def transient_window_analysis(analyzer):
    """Cluster on a window that still contains transient (non-constant) dynamics; compare with the main result."""
    k = analyzer.k
    dt = analyzer.time_points[1] - analyzer.time_points[0]
    w = analyzer.feature_window or 300
    windows = {'transient t in [0, 5]': (0, int(5.0 / dt)),
               'transient t in [2, 7]': (int(2.0 / dt), int(7.0 / dt)),
               f'late window (main analysis, last {w} samples)': (len(analyzer.time_points) - w, len(analyzer.time_points))}
    rows = []
    main = {m_: analyzer.cluster_labels[m_] for m_ in ('agnes', 'graph') if m_ in analyzer.cluster_labels}
    for name, win in windows.items():
        b = _fork(analyzer)
        F = _quiet(b.extract_features, window_size=w, dynamic_tol=FEATURE_DYNAMIC_TOL, window=win)
        Z = _quiet(b.build_representation, F)
        ks = _quiet(b.select_k, Z, k_range=CFG['quick_k_range'], n_subsamples=CFG['quick_subsamples'])['k_star']
        labs = {m_: b._cluster(m_, Z, k) for m_ in ('agnes', 'graph')}
        X = analyzer.trajectory_data[win[0]:win[1]]
        ptp = (X.max(axis=0) - X.min(axis=0)).max(axis=1)
        rows.append({'window': name, 'median_ptp_amplitude': float(np.median(ptp)),
                     'frac_nodes_dynamic(>0.01)': float(np.mean(ptp > 1e-2)), 'Z_dim': Z.shape[1],
                     'k_star_by_stability': ks,
                     'silhouette_agnes': silhouette_score(Z, labs['agnes']),
                     'silhouette_graph': silhouette_score(Z, labs['graph']),
                     'ARI_agnes_vs_graph': adjusted_rand_score(labs['agnes'], labs['graph']),
                     'ARI_vs_main_agnes': adjusted_rand_score(main['agnes'], labs['agnes']) if 'agnes' in main else np.nan,
                     'ARI_vs_main_graph': adjusted_rand_score(main['graph'], labs['graph']) if 'graph' in main else np.nan})
    df = pd.DataFrame(rows)
    df.to_csv(_out('transient_window_analysis.csv'), index=False)
    print(f"  Clustering on windows with transient dynamics (k={k} for the ARI comparison):")
    print(df.round(3).to_string(index=False))
    return df


# ============================================================================
# Is the selected k an artefact of the lower edge of the k grid?
# ============================================================================
def k_grid_check(analyzer):
    info = _quiet(analyzer.select_k, analyzer.Z, k_range=(2, 24),
                  n_subsamples=20 if not QUICK else CFG['quick_subsamples'])
    comb = info['combined']
    info['table'].to_csv(_out('k_grid_check_stability.csv'), index=False)
    k_full = int(info['k_star'])
    top = comb.sort_values(ascending=False).head(5)
    print(f"  Stability by k on the extended grid 2..24 (the main analysis uses 4..24): best k = {k_full}; "
          f"top-5 (k: mean ARI) = " + ", ".join(f"{int(k)}: {v:.3f}" for k, v in top.items()))
    if k_full < 4:
        msg = (f"the lower edge of the main grid (k=4) is binding: the extended grid prefers k={k_full}; report k as the "
               f"'smallest stable partition', not as a natural cluster number")
    elif analyzer.k == 4:
        msg = (f"the main analysis selected k=4, the lower edge of its grid (extended-grid optimum: k={k_full}); "
               f"report k as the finest stable partition, not as a natural cluster number")
    else:
        msg = "the selected k is interior to the main grid"
    print("    -> " + msg)
    analyzer.k_grid_check = {'k_full_grid': k_full, 'k_used': analyzer.k, 'stability': comb}
    return comb


# ============================================================================
# NULL-MODEL REFERENCE: are the internal scores larger than for structure-free data?
# ============================================================================
def null_model_comparison(analyzer):
    """
    Observed silhouette / CH / DB versus two structure-free surrogates, clustered with the SAME k and methods:
      * Gaussian null     : N points from a multivariate normal with the mean / covariance of Z (unimodal cloud)
      * permutation null  : every standardised feature shuffled independently across nodes, then the SAME
                            PCA step (keeps each feature's marginal distribution, destroys all joint structure)
    """
    Z, k, N = analyzer.Z, analyzer.k, len(analyzer.Z)
    rng = np.random.default_rng(analyzer.seed + 7)

    def metr(Zs):
        out = {}
        for m_ in ('agnes', 'graph'):
            lab = analyzer._cluster(m_, Zs, k)
            out[m_] = (silhouette_score(Zs, lab), calinski_harabasz_score(Zs, lab), davies_bouldin_score(Zs, lab))
        return out

    obs = metr(Z)
    mu, C = Z.mean(axis=0), np.atleast_2d(np.cov(Z.T))
    gauss = [metr(rng.multivariate_normal(mu, C, size=N)) for _ in range(CFG['n_null'])]
    Xs = analyzer.features_std
    perm = []
    for _ in range(CFG['n_null_perm']):
        Xp = np.column_stack([rng.permutation(Xs[:, j]) for j in range(Xs.shape[1])])
        Zp = PCA(n_components=0.95, svd_solver='full').fit_transform(Xp)
        perm.append(metr(Zp))
    rows = []
    names = ('silhouette', 'calinski_harabasz', 'davies_bouldin')
    for null_name, null in (('Gaussian (same mean/cov as Z)', gauss), ('feature permutation', perm)):
        for m_ in ('agnes', 'graph'):
            for mi, nm in enumerate(names):
                v = np.array([x[m_][mi] for x in null])
                o = obs[m_][mi]
                better = (v >= o) if nm != 'davies_bouldin' else (v <= o)
                rows.append({'null_model': null_name, 'method': m_, 'metric': nm, 'observed': o,
                             'null_mean': v.mean(), 'null_sd': v.std(),
                             'null_95th_pct_best_side': np.percentile(v, 95 if nm != 'davies_bouldin' else 5),
                             'z_score': (o - v.mean()) / v.std() if v.std() > 0 else np.nan,
                             'p_empirical': (1 + better.sum()) / (1 + len(v)), 'n_null': len(v)})
    df = pd.DataFrame(rows)
    df.to_csv(_out('null_model_comparison.csv'), index=False)
    print(f"  Null-model comparison (k={k}; {CFG['n_null']} Gaussian and {CFG['n_null_perm']} permutation surrogates):")
    print(df[df['metric'] == 'silhouette'][['null_model', 'method', 'observed', 'null_mean', 'null_95th_pct_best_side',
                                           'z_score', 'p_empirical']].round(3).to_string(index=False))
    fig, axes = plt.subplots(2, 2, figsize=(11, 8))
    for r, (nm, null) in enumerate((('Gaussian null', gauss), ('Permutation null', perm))):
        for c, m_ in enumerate(('agnes', 'graph')):
            v = [x[m_][0] for x in null]
            axes[r, c].hist(v, bins=20, color='0.7', edgecolor='k')
            axes[r, c].axvline(obs[m_][0], color='r', lw=2, label=f'observed = {obs[m_][0]:.3f}')
            axes[r, c].set_title(f'{m_.upper()} - {nm}')
            axes[r, c].set_xlabel('silhouette'); axes[r, c].set_ylabel('count'); axes[r, c].legend()
    plt.tight_layout()
    _savefig('fig_null_model.png')
    analyzer.null_results = df
    return df


# ============================================================================
# GRAPH bandwidth / affinity sensitivity (incl. a 0.1 x median kernel)
# ============================================================================
def graph_bandwidth_sensitivity(analyzer):
    Z, k = analyzer.Z, analyzer.k
    D = squareform(pdist(Z))
    med_all = np.median(D[np.triu_indices(len(Z), 1)])
    lab_a = analyzer._cluster('agnes', Z, k)
    W_ref, _, nn_def = analyzer._graph_affinity(Z)
    rows = []
    for aff, nn in (('kNN', 15), ('kNN', 30), ('kNN', 60), ('full RBF', None)):
        for ss in (0.1, 0.25, 0.5, 1.0, 2.0):
            if aff == 'kNN':
                W, sig, _ = analyzer._graph_affinity(Z, nn, ss)
                ncomp = int(connected_components(csr_matrix(W), directed=False)[0])
            else:
                sig = ss * med_all                                  # kernel width = ss x median pairwise distance
                W = np.maximum(np.exp(-D ** 2 / (2 * sig ** 2)), 1e-10)
                np.fill_diagonal(W, 0.0)
                ncomp = 1
            lab = analyzer._spectral_njw(W, k)
            sz = np.bincount(lab, minlength=k)
            rows.append({'affinity': aff, 'n_neighbors': nn if nn else np.nan, 'sigma_scale': ss,
                         'sigma': sig, 'connected_components': ncomp,
                         'silhouette': silhouette_score(Z, lab) if len(np.unique(lab)) > 1 else np.nan,
                         'calinski_harabasz': calinski_harabasz_score(Z, lab) if len(np.unique(lab)) > 1 else np.nan,
                         'davies_bouldin': davies_bouldin_score(Z, lab) if len(np.unique(lab)) > 1 else np.nan,
                         'ncut_norm_ref_graph': analyzer._ncut(W_ref, lab) / k,
                         'largest_cluster_frac': sz.max() / len(lab), 'smallest_cluster': int(sz.min()),
                         'ARI_vs_AGNES': adjusted_rand_score(lab_a, lab),
                         'is_default': bool(aff == 'kNN' and nn == nn_def and ss == analyzer.graph_sigma_scale)})
    df = pd.DataFrame(rows)
    df.to_csv(_out('graph_bandwidth_sensitivity.csv'), index=False)
    print(f"  GRAPH affinity sensitivity (k={k}); AGNES silhouette for reference = "
          f"{silhouette_score(Z, lab_a):.3f}")
    print(df[['affinity', 'n_neighbors', 'sigma_scale', 'silhouette', 'largest_cluster_frac', 'smallest_cluster',
              'ARI_vs_AGNES']].round(3).to_string(index=False))
    fig, ax = plt.subplots(1, 2, figsize=(12, 4.5))
    for (aff, nn), g in df.groupby(['affinity', 'n_neighbors'], dropna=False):
        lbl = f'{aff}' + (f' (n={int(nn)})' if aff == 'kNN' else '')
        ax[0].semilogx(g['sigma_scale'], g['silhouette'], 'o-', label=lbl)
        ax[1].semilogx(g['sigma_scale'], g['largest_cluster_frac'], 'o-', label=lbl)
    ax[0].axhline(silhouette_score(Z, lab_a), color='k', ls='--', label='AGNES')
    ax[0].set_xlabel('kernel width / reference distance'); ax[0].set_ylabel('GRAPH silhouette')
    ax[0].set_title('GRAPH silhouette vs kernel width'); ax[0].legend(fontsize=8); ax[0].grid(alpha=0.3)
    ax[1].set_xlabel('kernel width / reference distance'); ax[1].set_ylabel('fraction of nodes in largest cluster')
    ax[1].set_title('Cluster balance vs kernel width\n(a value near 0.6 = one dominant cluster)'); ax[1].grid(alpha=0.3)
    plt.tight_layout()
    _savefig('fig_graph_bandwidth.png')
    analyzer.graph_sensitivity = df
    return df


# ============================================================================
# ESTABLISHED / REFERENCE CLUSTERING APPROACHES on the same representation
# ============================================================================
def baseline_methods_comparison(analyzer, clustering_results):
    Z, k = analyzer.Z, analyzer.k
    sd = analyzer.seed
    labs = {'AGNES (Ward)': clustering_results['agnes']['labels'] if 'agnes' in clustering_results else None,
            'GRAPH (Ng-Jordan-Weiss)': clustering_results['graph']['labels'] if 'graph' in clustering_results else None}
    labs['k-means (k-means++)'] = KMeans(n_clusters=k, init='k-means++', n_init=20, random_state=sd).fit_predict(Z)
    gm = GaussianMixture(n_components=k, covariance_type='full', n_init=5, random_state=sd).fit(Z)
    labs[f'Gaussian mixture (k={k})'] = gm.predict(Z)
    bic = {kk: GaussianMixture(n_components=kk, covariance_type='full', n_init=3, random_state=sd).fit(Z).bic(Z)
           for kk in range(2, 13)}
    k_bic = min(bic, key=bic.get)
    labs[f'Gaussian mixture (k by BIC = {k_bic})'] = GaussianMixture(
        n_components=k_bic, covariance_type='full', n_init=5, random_state=sd).fit_predict(Z)
    d5 = np.sort(squareform(pdist(Z)), axis=1)[:, 5]
    eps = float(np.percentile(d5, 90))
    labs[f'DBSCAN (eps={eps:.3f}, min_samples=5)'] = DBSCAN(eps=eps, min_samples=5).fit_predict(Z)
    try:
        from sklearn.cluster import HDBSCAN
        labs['HDBSCAN (min_cluster_size=N/40)'] = HDBSCAN(min_cluster_size=max(5, len(Z) // 40)).fit_predict(Z)
    except Exception:
        pass
    ref_a, ref_g = labs['AGNES (Ward)'], labs['GRAPH (Ng-Jordan-Weiss)']
    rows = []
    for name, lab in labs.items():
        core = lab >= 0
        ncl = len(np.unique(lab[core]))
        rows.append({'method': name, 'n_clusters': ncl, 'n_noise_points': int((~core).sum()),
                     'silhouette': silhouette_score(Z[core], lab[core]) if ncl > 1 else np.nan,
                     'ARI_vs_AGNES': adjusted_rand_score(ref_a, lab), 'ARI_vs_GRAPH': adjusted_rand_score(ref_g, lab)})
    df = pd.DataFrame(rows)
    df.to_csv(_out('baseline_methods_comparison.csv'), index=False)
    print(f"  Reference clustering methods on the same Z (k={k}):")
    print(df.round(3).to_string(index=False))
    analyzer.baselines = df
    return df


# ============================================================================
# DO THE TWO METHODS PROVIDE DIFFERENT / COMPLEMENTARY INFORMATION?
# ============================================================================
def _signature_table(analyzer, fp):
    sig = pd.DataFrame({'m_star': fp['m_star'], 'n_star': fp['n_star'], 'p_star': fp['p_star'],
                        'tau_relax': fp['tau_relax'], 'lead_im': fp['lead_im'], 'damping_ratio': fp['damping_ratio'],
                        'basin_margin': fp.get('basin_margin', np.nan), 'd': analyzer.d_params,
                        'e': analyzer.e_params, 'f': analyzer.f_params,
                        'K_zz_rowsum': analyzer._Kzz_rs, 'K_yy_rowsum': analyzer._Kyy_rs})
    return sig


def method_complementarity(analyzer, clustering_results):
    if 'agnes' not in clustering_results or 'graph' not in clustering_results:
        return None
    la, lg = clustering_results['agnes']['labels'], clustering_results['graph']['labels']
    ct = pd.crosstab(pd.Series(la, name='AGNES'), pd.Series(lg, name='GRAPH'))
    ct.to_csv(_out('method_contingency_table.csv'))
    out = {'ARI': adjusted_rand_score(la, lg), 'NMI': normalized_mutual_info_score(la, lg),
           'VI_nats': _vi(la, lg), 'matched_agreement': _matched_agreement(la, lg)}
    # nodes on which the methods disagree: are they at the edge of their cluster?
    ua, ub = np.unique(la), np.unique(lg)
    M = np.array([[np.sum((la == x) & (lg == y)) for y in ub] for x in ua])
    r, c = linear_sum_assignment(-M)
    mapping = {ub[ci]: ua[ri] for ri, ci in zip(r, c)}
    lg_mapped = np.array([mapping.get(x, -1) for x in lg])
    dis = lg_mapped != la
    from sklearn.metrics import silhouette_samples
    sil = silhouette_samples(analyzer.Z, la)
    out['n_disagree'] = int(dis.sum())
    out['mean_silhouette_agree'] = float(sil[~dis].mean())
    out['mean_silhouette_disagree'] = float(sil[dis].mean()) if dis.any() else np.nan
    print("  AGNES vs GRAPH:  ARI={ARI:.3f}  NMI={NMI:.3f}  VI={VI_nats:.3f}  matched agreement={matched_agreement:.3f}"
          .format(**out))
    print(f"    {out['n_disagree']} nodes are assigned differently; their mean AGNES silhouette is "
          f"{out['mean_silhouette_disagree']:.3f} vs {out['mean_silhouette_agree']:.3f} for the others "
          f"(disagreement concentrates at cluster boundaries)")
    print("    contingency table (rows AGNES, columns GRAPH):")
    print(ct.to_string())
    fp = getattr(analyzer, 'fixed_points', None)
    if fp is not None:
        sig = _signature_table(analyzer, fp)
        rows = []
        for col in sig.columns:
            row = {'indicator': col}
            for m_, lab in (('agnes', la), ('graph', lg)):
                H, p, e2 = _kw_eps2(sig[col].values, lab)
                row[f'eps2_{m_}'] = e2
                row[f'eta2_{m_}'] = _eta2(sig[col].values, lab)
            rows.append(row)
        sd = pd.DataFrame(rows)
        sd.to_csv(_out('method_dynamical_signatures.csv'), index=False)
        print("    dynamical content of each partition (between-cluster eta^2 of node-level dynamical quantities):")
        print(sd[['indicator', 'eta2_agnes', 'eta2_graph']].round(3).to_string(index=False))
        out['signatures'] = sd
    analyzer.complementarity = out
    return out


# ============================================================================
# DYNAMICAL INTERPRETATION OF THE CLUSTERS
# ============================================================================
def interpret_clusters(analyzer, clustering_results):
    fp = getattr(analyzer, 'fixed_points', None)
    if fp is None:
        return None
    sig = _signature_table(analyzer, fp)
    sig['is_focus'] = fp['is_focus'].astype(float)
    prof, par = [], []
    for m_, res in clustering_results.items():
        lab = res['labels']
        for c in np.unique(lab):
            g = sig[lab == c]
            row = {'method': m_, 'cluster': int(c), 'size': int((lab == c).sum())}
            for col in ('m_star', 'n_star', 'p_star', 'tau_relax', 'lead_im', 'damping_ratio', 'd', 'e', 'f',
                        'K_zz_rowsum', 'K_yy_rowsum'):
                row[f'{col}_mean'] = g[col].mean()
                row[f'{col}_sd'] = g[col].std()
            row['frac_focus'] = g['is_focus'].mean()
            prof.append(row)
        for col in sig.columns:
            H, p, e2 = _kw_eps2(sig[col].values, lab)
            par.append({'method': m_, 'quantity': col, 'eta2': _eta2(sig[col].values, lab), 'KW_H': H,
                        'KW_p': p, 'epsilon2': e2})
        # how much of the partition is reproduced from the equilibrium alone?
        eq = StandardScaler().fit_transform(sig[['m_star', 'n_star', 'p_star']].values)
        re_a = AgglomerativeClustering(n_clusters=analyzer.k, linkage=analyzer.agnes_linkage).fit_predict(eq)
        res['ari_recluster_equilibrium'] = adjusted_rand_score(lab, re_a)
    prof, par = pd.DataFrame(prof), pd.DataFrame(par)
    prof.to_csv(_out('cluster_dynamical_profiles.csv'), index=False)
    par.to_csv(_out('cluster_vs_dynamical_quantities.csv'), index=False)
    print("  Dynamical interpretation of the clusters (per-cluster means of node-level dynamical quantities):")
    for m_ in clustering_results:
        print(f"   {m_.upper()}  (re-clustering the exact equilibria (m*,n*,p*) alone reproduces this partition: "
              f"ARI = {clustering_results[m_]['ari_recluster_equilibrium']:.3f})")
        print(prof[prof['method'] == m_][['cluster', 'size', 'm_star_mean', 'n_star_mean', 'p_star_mean', 'tau_relax_mean',
                                          'lead_im_mean', 'frac_focus']].round(3).to_string(index=False))
    pp = par[par['quantity'].isin(['m_star', 'n_star', 'p_star', 'tau_relax', 'lead_im', 'damping_ratio', 'd', 'e', 'f',
                                   'K_zz_rowsum', 'K_yy_rowsum'])]
    print("   between-cluster eta^2 (share of variance explained by the partition; generating parameters included):")
    print(pp.pivot(index='quantity', columns='method', values='eta2').round(3).to_string())
    analyzer.cluster_profiles = prof
    analyzer.cluster_profiles_par = par
    return prof, par


def plot_cluster_space(analyzer, clustering_results):
    """ PCA vs t-SNE roles made explicit + equilibrium-space view, discrete legends."""
    Z = analyzer.Z
    Z2 = np.column_stack([Z[:, 0], Z[:, 1] if Z.shape[1] > 1 else np.zeros(len(Z))])
    tsne = TSNE(n_components=2, random_state=42, perplexity=min(30, len(Z) - 1)).fit_transform(Z)
    fp = getattr(analyzer, 'fixed_points', None)
    methods = list(clustering_results)
    fig, axes = plt.subplots(len(methods), 3, figsize=(17, 5.2 * len(methods)), squeeze=False)
    cmap = plt.get_cmap('tab10')
    for r, m_ in enumerate(methods):
        lab = clustering_results[m_]['labels']
        panels = [(Z2, 'PC 1 of Z', 'PC 2 of Z', f'{m_.upper()}: PCA scores Z (the clustering space)'),
                  (tsne, 't-SNE 1', 't-SNE 2', f'{m_.upper()}: t-SNE of Z (visualisation only)')]
        if fp is not None:
            panels.append((fp[['m_star', 'p_star']].values, 'm* (equilibrium)', 'p* (equilibrium)',
                           f'{m_.upper()}: exact stable equilibria of the nodes'))
        for c_i, (X, xl, yl, ttl) in enumerate(panels):
            ax = axes[r, c_i]
            for c in np.unique(lab):
                ax.scatter(X[lab == c, 0], X[lab == c, 1], s=22, alpha=0.75, color=cmap(int(c) % 10),
                           label=f'cluster {c} (n={int((lab == c).sum())})')
            ax.set_xlabel(xl); ax.set_ylabel(yl); ax.set_title(ttl); ax.grid(alpha=0.3)
            ax.legend(fontsize=9, loc='best')
        for c_i in range(len(panels), 3):
            axes[r, c_i].axis('off')
    fig.suptitle('PCA builds the representation used for clustering; t-SNE is only a 2-D picture of the same Z; '
                 'the right panel shows what the clusters mean dynamically', fontsize=12)
    plt.tight_layout(rect=[0, 0, 1, 0.96])
    _savefig('fig_cluster_space.png')


def plot_cluster_dynamics(analyzer, clustering_results):
    fp = getattr(analyzer, 'fixed_points', None)
    if fp is None:
        return
    methods = list(clustering_results)
    cmap = plt.get_cmap('tab10')
    fig, axes = plt.subplots(len(methods), 3, figsize=(17, 5 * len(methods)), squeeze=False)
    for r, m_ in enumerate(methods):
        lab = clustering_results[m_]['labels']
        ax = axes[r, 0]
        for c in np.unique(lab):
            s = lab == c
            ax.scatter(fp['max_re_lambda'][s], fp['lead_im'][s], s=22, alpha=0.75, color=cmap(int(c) % 10),
                       label=f'cluster {c}')
        ax.set_xlabel('Re(lambda), leading eigenvalue'); ax.set_ylabel('|Im(lambda)|')
        ax.set_title(f'{m_.upper()}: linear spectrum at the equilibrium\n(Re<0: stable; Im != 0: damped oscillation)')
        ax.legend(fontsize=9); ax.grid(alpha=0.3)
        for ax, col, ttl in ((axes[r, 1], 'tau_relax', 'relaxation time tau = -1/Re(lambda)'),
                             (axes[r, 2], 'damping_ratio', 'damping ratio of the leading mode')):
            data = [fp[col][lab == c].values for c in np.unique(lab)]
            bp = ax.boxplot(data, patch_artist=True)
            ax.set_xticklabels([str(c) for c in np.unique(lab)])
            for patch, c in zip(bp['boxes'], np.unique(lab)):
                patch.set_facecolor(cmap(int(c) % 10)); patch.set_alpha(0.7)
            ax.set_xlabel('cluster'); ax.set_ylabel(ttl); ax.set_title(f'{m_.upper()}: {ttl}'); ax.grid(alpha=0.3)
    plt.tight_layout()
    _savefig('fig_cluster_dynamics.png')


def plot_trajectories_mnp(analyzer, clustering_results):
    """ each variable in its own panel; two representative nodes per cluster; dashed = exact equilibrium."""
    method = 'agnes' if 'agnes' in clustering_results else list(clustering_results)[0]
    lab = clustering_results[method]['labels']
    fp = getattr(analyzer, 'fixed_points', None)
    Z = analyzer.Z
    t = analyzer.time_points
    cmap = plt.get_cmap('tab10')
    fig, axes = plt.subplots(3, 1, figsize=(10, 10), sharex=True)
    for c in np.unique(lab):
        idx = np.where(lab == c)[0]
        cen = Z[idx].mean(axis=0)
        order = idx[np.argsort(np.linalg.norm(Z[idx] - cen, axis=1))][:2]
        for j, node in enumerate(order):
            for v, ax in enumerate(axes):
                ax.plot(t, analyzer.trajectory_data[:, node, v], color=cmap(int(c) % 10), lw=1.6,
                        ls='-' if j == 0 else '--', label=f'cluster {c}, node {node}')
                if fp is not None and np.isfinite(fp[['m_star', 'n_star', 'p_star'][v]][node]):
                    ax.axhline(fp[['m_star', 'n_star', 'p_star'][v]][node], color=cmap(int(c) % 10), lw=0.8, ls=':')
    for v, ax in enumerate(axes):
        ax.set_ylabel(f'{VAR_NAMES[v]}(t)'); ax.grid(alpha=0.3)
    axes[0].legend(ncol=2, fontsize=8, loc='upper right')
    axes[-1].set_xlabel('time')
    axes[0].set_title(f'State variables m, n, p of representative nodes ({method.upper()} clusters). '
                      'Dotted lines: exact stable equilibrium')
    plt.tight_layout()
    _savefig('fig_trajectories_mnp.png')


def som_dynamical_interpretation(analyzer, clustering_results):
    """ what do positions on the SOM mean dynamically?  Component planes of the equilibrium / tau."""
    fp = getattr(analyzer, 'fixed_points', None)
    if analyzer.som_model is None or fp is None or analyzer.som_input is None:
        print("  SOM dynamical interpretation skipped (no SOM or no equilibria).")
        return None
    W = analyzer.som_model.get_weights()
    gx, gy = W.shape[:2]
    win = np.array([analyzer.som_model.winner(x) for x in analyzer.som_input])
    quantities = {'m*': 'm_star', 'n*': 'n_star', 'p*': 'p_star', 'tau (relaxation time)': 'tau_relax'}
    fig, axes = plt.subplots(2, 3, figsize=(17, 10))
    rows = []
    maps = {}
    for name, col in quantities.items():
        M = np.full((gx, gy), np.nan)
        for i in range(gx):
            for j in range(gy):
                s = (win[:, 0] == i) & (win[:, 1] == j)
                if s.any():
                    M[i, j] = fp[col].values[s].mean()
        maps[name] = M
    cnt = np.zeros((gx, gy))
    for i, j in win:
        cnt[i, j] += 1
    for ax, (name, M) in zip(axes.ravel()[:4], maps.items()):
        im = ax.imshow(M, cmap='viridis', interpolation='nearest')
        ax.set_title(f'SOM cell mean of {name}'); ax.set_xlabel('SOM grid column'); ax.set_ylabel('SOM grid row')
        plt.colorbar(im, ax=ax, shrink=0.8, label=name)
    im = axes.ravel()[4].imshow(cnt, cmap='Greys', interpolation='nearest')
    axes.ravel()[4].set_title('nodes per SOM cell'); plt.colorbar(im, ax=axes.ravel()[4], shrink=0.8, label='count')
    lab = clustering_results[list(clustering_results)[0]]['labels']
    cmap = plt.get_cmap('tab10')
    ax = axes.ravel()[5]
    for c in np.unique(lab):
        s = lab == c
        ax.scatter(win[s, 1], win[s, 0], s=30, color=cmap(int(c) % 10), alpha=0.7, label=f'cluster {c}')
    ax.invert_yaxis(); ax.legend(fontsize=9); ax.set_title(f'{list(clustering_results)[0].upper()} clusters on the SOM')
    ax.set_xlabel('SOM grid column'); ax.set_ylabel('SOM grid row')
    plt.suptitle('SOM positions vary smoothly with the equilibrium values and the relaxation time: '
                 'the SOM ordering is an ordering of equilibria', fontsize=12)
    plt.tight_layout(rect=[0, 0, 1, 0.96])
    _savefig('fig_som_dynamics.png')
    # smoothness check: do SOM neighbours have similar equilibria?  (neighbour vs random pairs)
    pos = win.astype(float)
    Dp = squareform(pdist(pos))
    Dq = squareform(pdist(fp[['m_star', 'n_star', 'p_star']].values))
    near = (Dp > 0) & (Dp <= 1.5)
    rho = spearmanr(Dp[np.triu_indices(len(pos), 1)], Dq[np.triu_indices(len(pos), 1)])[0]
    print(f"    Spearman correlation between SOM-grid distance and equilibrium distance of node pairs: {rho:.3f}")
    analyzer.som_equilibrium_rho = float(rho)
    return rho


# ============================================================================
# FEATURE IMPORTANCE, NAMED AND RELATED TO THE DYNAMICS
# ============================================================================
def feature_importance_table(analyzer, clustering_results):
    X = analyzer.features_std
    raw = analyzer.features
    fp = getattr(analyzer, 'fixed_points', None)
    rows = []
    for j, name in enumerate(FEATURE_NAMES):
        row = {'feature': name, 'index': j}
        for m_, res in clustering_results.items():
            e2_ = _eta2(X[:, j], res['labels'])
            row[f'eta2_{m_}'] = 0.0 if not np.isfinite(e2_) else e2_      # constant feature: explains nothing
        row['n_nodes_nonconstant'] = int(np.sum(np.abs(raw[:, j] - np.median(raw[:, j])) > 1e-12))
        if fp is not None:
            for q, col in (('m*', 'm_star'), ('n*', 'n_star'), ('p*', 'p_star'), ('tau', 'tau_relax')):
                if np.std(raw[:, j]) > 0:
                    row[f'spearman_with_{q}'] = spearmanr(raw[:, j], fp[col])[0]
        rows.append(row)
    df = pd.DataFrame(rows)
    sort_col = f"eta2_{'agnes' if 'agnes' in clustering_results else list(clustering_results)[0]}"
    df = df.sort_values(sort_col, ascending=False).reset_index(drop=True)
    df.to_csv(_out('feature_importance.csv'), index=False)
    analyzer.top_features = [FEATURE_NAMES.index(f) for f in df['feature'].head(3)]
    print("  Feature importance (between-cluster eta^2 of the standardised features; top 6):")
    cols = ['feature'] + [c for c in df.columns if c.startswith('eta2_')] + \
           [c for c in df.columns if c.startswith('spearman_with_')][:4]
    print(df[cols].head(6).round(3).to_string(index=False))
    n_inf = int((df[sort_col].fillna(0) > 0.05).sum())
    print(f"    {n_inf} of {len(df)} features have eta^2 > 0.05; the informative ones are the node means "
          f"m_mean, n_mean, p_mean, i.e. the equilibrium coordinates; all other statistics are zero for "
          f"fixed-point nodes.")
    top = df.head(12).iloc[::-1]
    fig, ax = plt.subplots(figsize=(8, 6))
    ypos = np.arange(len(top))
    ms = [c for c in df.columns if c.startswith('eta2_')]
    for i, c in enumerate(ms):
        ax.barh(ypos + (i - (len(ms) - 1) / 2) * 0.38, top[c].fillna(0), height=0.36, label=c.replace('eta2_', '').upper())
    ax.set_yticks(ypos); ax.set_yticklabels(top['feature'])
    ax.set_xlabel('between-cluster eta^2 (variance explained by the partition)')
    ax.set_title('Feature importance (named features)'); ax.legend(); ax.grid(alpha=0.3, axis='x')
    plt.tight_layout()
    _savefig('fig_feature_importance.png')
    return df


# ============================================================================
# shared helper: the complete pipeline (features -> Z -> k by stability -> AGNES / GRAPH) on one analyzer
# ============================================================================
def _quick_pipeline(a, win, k=None, k_range=None, methods=('agnes', 'graph'), dynamic_tol=FEATURE_DYNAMIC_TOL):
    F = _quiet(a.extract_features, window_size=win, dynamic_tol=dynamic_tol)
    Z = _quiet(a.build_representation, F)
    if k is None:
        k = _quiet(a.select_k, Z, k_range=k_range or CFG['quick_k_range'], n_subsamples=CFG['quick_subsamples'],
                   methods=methods)['k_star']
    labs = {m_: a._cluster(m_, Z, k) for m_ in methods}
    sil = {m_: (silhouette_score(Z, l_) if len(np.unique(l_)) > 1 else np.nan) for m_, l_ in labs.items()}
    return {'F': F, 'Z': Z, 'k': int(k), 'labs': labs, 'sil': sil}


def _perm_spearman(x, y, n_perm=20000, seed=0):
    """Spearman rho with an asymptotic p (scipy) and a Monte-Carlo permutation p (+1 correction)."""
    x, y = np.asarray(x, float), np.asarray(y, float)
    ok = np.isfinite(x) & np.isfinite(y)
    x, y = x[ok], y[ok]
    if len(x) < 4 or np.ptp(x) == 0 or np.ptp(y) == 0:
        return np.nan, np.nan, np.nan, int(len(x))
    rho, p_as = spearmanr(x, y)
    rng = np.random.default_rng(seed)
    rx, ry = pd.Series(x).rank().values, pd.Series(y).rank().values
    cnt = 0
    for _ in range(n_perm):
        if abs(np.corrcoef(rx, rng.permutation(ry))[0, 1]) >= abs(rho) - 1e-12:
            cnt += 1
    return float(rho), float(p_as), float((cnt + 1) / (n_perm + 1)), int(len(x))


# ============================================================================
# WHY N = 360?  Size sensitivity of the clustering results
# ============================================================================
def _size_one(args):
    N, seed, alpha, beta, gamma, T, dt = args
    a = EnhancedDynamicalSystemAnalysis(n_nodes=N, alpha=alpha, beta=beta, gamma=gamma, seed=seed)
    if not a.simulate_system(t_span=(0, T), dt=dt, verbose=False):
        return {'N': N, 'seed': seed, 'ok': False}
    r = _quick_pipeline(a, win=int(round(6.0 / dt)))
    return {'N': N, 'seed': seed, 'ok': True, 'k_star': r['k'], 'Z_dim': r['Z'].shape[1],
            'silhouette_agnes': r['sil']['agnes'], 'silhouette_graph': r['sil']['graph'],
            'ARI_agnes_graph': adjusted_rand_score(r['labs']['agnes'], r['labs']['graph'])}


def size_sensitivity(analyzer, T=25.0, dt=0.05):
    jobs = [(N, 100 + s, analyzer.alpha, analyzer.beta, analyzer.gamma, T, dt)
            for N in CFG['sizes'] for s in range(CFG['size_seeds'])]
    t0 = time.time()
    res = pd.DataFrame(_pmap(_size_one, jobs))
    res = res[res['ok']]
    res.to_csv(_out('size_sensitivity_runs.csv'), index=False)
    g = res.groupby('N').agg(k_star_mean=('k_star', 'mean'), k_star_min=('k_star', 'min'), k_star_max=('k_star', 'max'),
                             sil_agnes=('silhouette_agnes', 'mean'), sil_agnes_sd=('silhouette_agnes', 'std'),
                             sil_graph=('silhouette_graph', 'mean'), sil_graph_sd=('silhouette_graph', 'std'),
                             ARI_methods=('ARI_agnes_graph', 'mean'), n_runs=('seed', 'count')).reset_index()
    g.to_csv(_out('size_sensitivity_summary.csv'), index=False)
    print(f"  Size sensitivity (alpha,beta,gamma fixed as in the main run; {CFG['size_seeds']} seeds per N; "
          f"{time.time() - t0:.0f}s):")
    print(g.round(3).to_string(index=False))
    fig, ax = plt.subplots(1, 3, figsize=(15, 4.3))
    ax[0].errorbar(g['N'], g['sil_agnes'], g['sil_agnes_sd'].fillna(0), fmt='o-', label='AGNES', capsize=3)
    ax[0].errorbar(g['N'], g['sil_graph'], g['sil_graph_sd'].fillna(0), fmt='s-', label='GRAPH', capsize=3)
    ax[0].set_xlabel('number of nodes N'); ax[0].set_ylabel('silhouette'); ax[0].legend(); ax[0].grid(alpha=0.3)
    ax[1].plot(g['N'], g['k_star_mean'], 'o-'); ax[1].fill_between(g['N'], g['k_star_min'], g['k_star_max'], alpha=0.2)
    ax[1].set_xlabel('number of nodes N'); ax[1].set_ylabel('k selected by stability'); ax[1].grid(alpha=0.3)
    ax[2].plot(g['N'], g['ARI_methods'], 'o-'); ax[2].set_xlabel('number of nodes N')
    ax[2].set_ylabel('ARI(AGNES, GRAPH)'); ax[2].grid(alpha=0.3)
    plt.tight_layout()
    _savefig('fig_size_sensitivity.png')
    analyzer.size_summary = g
    return g


# ============================================================================
# DENSER PARAMETER SCAN with exact p-values for the trends
# ============================================================================
def _scan_one(args):
    which, value, seed, N, alpha, beta, gamma, T, dt = args
    par = {'alpha': alpha, 'beta': beta, 'gamma': gamma}
    par[which] = value
    a = EnhancedDynamicalSystemAnalysis(n_nodes=N, seed=seed, **par)
    if not a.simulate_system(t_span=(0, T), dt=dt, verbose=False):
        return {'param': which, 'value': value, 'seed': seed, 'ok': False}
    win = int(round(6.0 / dt))
    r = _quick_pipeline(a, win=win)
    X = a.trajectory_data[-win:]
    ptp = (X.max(axis=0) - X.min(axis=0)).max(axis=1)
    fp = _quiet(fixed_point_analysis, a, False)
    return {'param': which, 'value': value, 'seed': seed, 'ok': True, 'k_star': r['k'],
            'silhouette_agnes': r['sil']['agnes'], 'silhouette_graph': r['sil']['graph'],
            'ARI_agnes_graph': adjusted_rand_score(r['labs']['agnes'], r['labs']['graph']),
            'frac_dynamic_nodes': float(np.mean(ptp > 1e-2)),
            'median_tau': float(fp['tau_relax'].median()) if fp is not None else np.nan,
            'mean_m_star': float(fp['m_star'].mean()) if fp is not None else np.nan}


def denser_parameter_scan(analyzer, T=25.0, dt=0.05):
    N, P, S = CFG['scan_nodes'], CFG['scan_points'], CFG['scan_seeds']
    grids = {'alpha': np.linspace(1.0, 8.0, P), 'beta': np.linspace(0.5, 2.0, P), 'gamma': np.linspace(0.5, 2.0, P)}
    jobs = [(w, float(v), 200 + s, N, analyzer.alpha, analyzer.beta, analyzer.gamma, T, dt)
            for w, vs in grids.items() for v in vs for s in range(S)]
    t0 = time.time()
    res = pd.DataFrame(_pmap(_scan_one, jobs))
    res = res[res['ok']]
    res.to_csv(_out('parameter_scan_runs.csv'), index=False)
    rows = []
    for w in grids:
        g = res[res['param'] == w]
        for met in ('silhouette_agnes', 'silhouette_graph', 'k_star', 'frac_dynamic_nodes', 'median_tau',
                    'mean_m_star'):
            rho, p_as, p_perm, n = _perm_spearman(g['value'], g[met])
            try:                                   # non-monotone dependence (peak / dip) is invisible to Spearman
                groups = [x[met].dropna().values for _, x in g.groupby('value')]
                kw_p = kruskal(*groups).pvalue if np.ptp(g[met].dropna().values) > 0 else np.nan
            except Exception:
                kw_p = np.nan
            rows.append({'param': w, 'metric': met, 'spearman_rho': rho, 'p_asymptotic': p_as,
                         'p_permutation': p_perm, 'kruskal_p_any_difference': kw_p, 'n_runs': n})
    tr = pd.DataFrame(rows)
    tr.to_csv(_out('parameter_scan_trend_tests.csv'), index=False)
    summ = res.groupby(['param', 'value']).agg(sil_agnes=('silhouette_agnes', 'mean'),
                                               sil_graph=('silhouette_graph', 'mean'),
                                               k_star=('k_star', 'mean'),
                                               frac_dynamic=('frac_dynamic_nodes', 'mean'),
                                               median_tau=('median_tau', 'mean')).reset_index()
    summ.to_csv(_out('parameter_scan_summary.csv'), index=False)
    print(f"  Denser parameter scan: {P} values per parameter x {S} seeds, N={N}, one parameter varied at a time "
          f"({time.time() - t0:.0f}s). Trend tests (Spearman, exact/permutation p):")
    print(tr[tr['metric'].isin(['silhouette_agnes', 'silhouette_graph', 'frac_dynamic_nodes', 'median_tau'])]
          .round(4).to_string(index=False))
    print("    (NaN = the quantity is constant in all runs, e.g. no node oscillates at any scanned value; p-values are "
          "uncorrected for the 12 tests shown)")
    fig, axes = plt.subplots(2, 3, figsize=(15, 8))
    for c, w in enumerate(grids):
        s = summ[summ['param'] == w]
        axes[0, c].plot(s['value'], s['sil_agnes'], 'o-', label='AGNES')
        axes[0, c].plot(s['value'], s['sil_graph'], 's-', label='GRAPH')
        axes[0, c].set_title(f'silhouette vs {w}'); axes[0, c].set_xlabel(w); axes[0, c].legend()
        axes[0, c].grid(alpha=0.3)
        axes[1, c].plot(s['value'], s['frac_dynamic'], 'o-', color='C3', label='fraction oscillating')
        ax2 = axes[1, c].twinx(); ax2.plot(s['value'], s['median_tau'], 's--', color='C2')
        ax2.set_ylabel('median relaxation time', color='C2')
        axes[1, c].set_ylim(-0.05, 1.05)
        axes[1, c].set_xlabel(w); axes[1, c].set_ylabel('fraction of nodes with amplitude > 0.01')
        axes[1, c].set_title(f'dynamics vs {w}'); axes[1, c].grid(alpha=0.3)
    plt.tight_layout()
    _savefig('fig_parameter_scan.png')
    analyzer.scan_trends = tr
    return tr


# ============================================================================
# ATTRACTOR FINDING (featurize -> cluster, as in attractor-finding software)
# ----------------------------------------------------------------------------
# For each sampled node, N_IC random initial conditions are integrated; the final window of each
# trajectory is featurised and the features are grouped with DBSCAN; each group is one attractor.
# Compared with the exact equilibria found analytically, for three different feature sets.
# ============================================================================
def attractor_search(analyzer, T=120.0, box=3.0, seed=0):
    fp = getattr(analyzer, 'fixed_points', None)
    if fp is None:
        print("  attractor search skipped (needs fixed_point_analysis)")
        return None
    rng = np.random.default_rng(seed)
    nodes = rng.choice(analyzer.n_nodes, CFG['attractor_nodes'], replace=False)
    n_ic = CFG['attractor_ics']
    al, be, ga = analyzer.alpha, analyzer.beta, analyzer.gamma
    t = np.linspace(0, T, 241)
    w = 20                                                          # last 20 samples (10 time units)
    rows = []
    t0 = time.time()
    from scipy.integrate import solve_ivp
    for i in nodes:
        az, by, d, e, f = analyzer._Kzz_rs[i], analyzer._Kyy_rs[i], analyzer.d_params[i], analyzer.e_params[i], \
            analyzer.f_params[i]

        def rhs(tt, s_):
            mm, nn, pp = s_
            return [-nn - pp + az * (al - mm), mm + d * nn + by * (be - nn), e - f * pp + mm * pp + az * (ga - pp)]

        def blow(tt, s_):                                           # initial states beyond the saddle blow up (m*p term)
            return 1e3 - np.max(np.abs(s_))
        blow.terminal = True
        ends, wins = [], []
        for ic in rng.uniform(-box, box, (n_ic, 3)):
            r = solve_ivp(rhs, (0, T), ic, method='LSODA', t_eval=t, rtol=1e-8, atol=1e-10, events=blow)
            if r.status == 0 and r.y.shape[1] == len(t):
                wins.append(r.y[:, -w:].T)
                ends.append(r.y[:, -1])
        n_good = len(wins)
        rec = {'node': int(i), 'divergent_fraction': 1.0 - n_good / n_ic, 'exact_n_stable': int(fp.loc[i, 'n_stable']),
               'tau_relax': float(fp.loc[i, 'tau_relax'])}
        if n_good >= 2:
            W = np.stack(wins, axis=1)                              # (window, n_good, 3)
            eq = fp.loc[i, ['m_star', 'n_star', 'p_star']].values.astype(float)
            rec['max_dist_to_exact_eq'] = float(np.linalg.norm(np.array(ends) - eq, axis=1).max())
            f_mean = W.mean(axis=0)
            f_msr = np.column_stack([W.mean(axis=0), W.std(axis=0), W.max(axis=0) - W.min(axis=0)])
            sd = f_mean.std(axis=0)
            f_z = (f_mean - f_mean.mean(axis=0)) / np.where(sd > 0, sd, 1.0)      # standardised, as in the main pipeline
            rec['found_mean_eps0.01'] = len(set(DBSCAN(eps=1e-2, min_samples=1).fit_predict(f_mean)))
            rec['found_mean_std_range_eps0.01'] = len(set(DBSCAN(eps=1e-2, min_samples=1).fit_predict(f_msr)))
            rec['found_standardised_eps0.3'] = len(set(DBSCAN(eps=0.3, min_samples=1).fit_predict(f_z)))
        rows.append(rec)
    df = pd.DataFrame(rows)
    df.to_csv(_out('attractor_search.csv'), index=False)
    ok = df.dropna(subset=['found_mean_eps0.01'])
    print(f"  Attractor search ({len(nodes)} nodes x {n_ic} random initial conditions in [-{box},{box}]^3, T={T:g}, "
          f"{time.time() - t0:.0f}s):")
    print(f"    exact analysis: number of stable equilibria per sampled node = "
          f"{[int(v) for v in sorted(df['exact_n_stable'].unique())]} (each node also has one saddle, which bounds the basin); "
          f"fraction of initial conditions that blow up (start beyond the saddle's basin boundary): {100 * df['divergent_fraction'].mean():.1f}%")
    for col, lab in (('found_mean_eps0.01', 'features = late-window mean of (m,n,p)               '),
                     ('found_mean_std_range_eps0.01', 'features = mean, std, range of (m,n,p)             '),
                     ('found_standardised_eps0.3', 'features = standardised means (z-score over ICs)  ')):
        vc = ok[col].astype(int).value_counts().sort_index().to_dict()
        print(f"    {lab}: attractors found per node -> {vc}")
    print(f"    max distance of a converged end state from the exact equilibrium: "
          f"{ok['max_dist_to_exact_eq'].max():.2e}  (largest tau among sampled nodes = {df['tau_relax'].max():.1f}; "
          f"T/tau >= {T / df['tau_relax'].max():.1f})")
    analyzer.attractor_table = df
    return df


# ============================================================================
# SYSTEMS WITH KNOWN GROUP STRUCTURE (ground truth)
# ============================================================================
def _planted_ode(N, G, noise, seed, alpha, beta, gamma, T=25.0, dt=0.05):
    """Planted groups INSIDE the studied model: groups differ in the node parameters (d,e,f) and ring weights."""
    gp = [(-0.05, 0.6, 0.8, 0.6, 0.6), (0.0, 1.0, 1.0, 1.0, 1.0), (0.05, 1.6, 1.2, 1.5, 1.5),
          (0.10, 2.2, 0.9, 0.9, 1.3)][:G]
    rng = np.random.default_rng(seed + 1000)
    lab = np.arange(N) % G
    P = np.array([gp[g] for g in lab])
    nz = lambda s: s * noise * rng.standard_normal(N)
    d, e, f = P[:, 0] + nz(0.25), P[:, 1] + nz(1.0), np.maximum(P[:, 2] + nz(1.0), 0.2)
    wz, wy = np.maximum(P[:, 3] + nz(1.0), 0.1), np.maximum(P[:, 4] + nz(1.0), 0.1)
    a = EnhancedDynamicalSystemAnalysis(n_nodes=N, alpha=alpha, beta=beta, gamma=gamma, seed=seed)
    a.set_node_parameters(d=d, e=e, f=f, wz=wz, wy=wy)
    ok = a.simulate_system(t_span=(0, T), dt=dt, verbose=False)
    return a, lab, ok


def _planted_job(args):
    N, G, noise, seed, alpha, beta, gamma = args
    a, lab, ok = _planted_ode(N, G, noise, seed, alpha, beta, gamma)
    if not ok:
        return {'benchmark': 'planted ODE groups', 'noise': noise, 'seed': seed, 'ok': False}
    r = _quick_pipeline(a, win=120, k_range=(2, 8))
    rk = _quick_pipeline(a, win=120, k=G)
    km = KMeans(n_clusters=G, n_init=20, random_state=0).fit_predict(rk['Z'])
    return {'benchmark': 'planted ODE groups', 'noise': noise, 'seed': seed, 'ok': True, 'G_true': G,
            'k_star_by_stability': r['k'],
            'ARI_truth_agnes_kstar': adjusted_rand_score(lab, r['labs']['agnes']),
            'ARI_truth_graph_kstar': adjusted_rand_score(lab, r['labs']['graph']),
            'ARI_truth_agnes_kG': adjusted_rand_score(lab, rk['labs']['agnes']),
            'ARI_truth_graph_kG': adjusted_rand_score(lab, rk['labs']['graph']),
            'ARI_truth_kmeans_kG': adjusted_rand_score(lab, km),
            'silhouette_agnes_kG': rk['sil']['agnes'], 'silhouette_graph_kG': rk['sil']['graph']}


def _stuart_landau(N=150, seed=2, T=100.0, dt=0.05, omegas=(1.0, 2.0, 3.5), lam=1.0, kap=0.1):
    """Mean-field coupled Stuart-Landau oscillators with 3 frequency groups (limit cycles, known truth)."""
    rng = np.random.default_rng(seed)
    G = len(omegas)
    lab = np.arange(N) % G
    om = np.array(omegas)[lab] + 0.03 * rng.standard_normal(N)

    def rhs(s, t):
        x, y = s[:N], s[N:]
        r2 = x * x + y * y
        return np.concatenate([(lam - r2) * x - om * y + kap * (x.mean() - x),
                               (lam - r2) * y + om * x + kap * (y.mean() - y)])
    t = np.arange(0, T + dt / 2, dt)
    sol = odeint(rhs, rng.uniform(-1, 1, 2 * N), t, rtol=1e-8, atol=1e-10)
    x, y = sol[:, :N], sol[:, N:]
    return t, np.stack([x, y, np.sqrt(x * x + y * y)], axis=2), lab


def _sl_job(seed):
    t, X, lab = _stuart_landau(seed=seed)
    b = EnhancedDynamicalSystemAnalysis(n_nodes=X.shape[1], seed=1)
    b.trajectory_data, b.time_points = X, t
    r = _quick_pipeline(b, win=300, k_range=(2, 8))
    rk = _quick_pipeline(b, win=300, k=3)
    return {'benchmark': 'Stuart-Landau frequency groups', 'noise': np.nan, 'seed': seed, 'ok': True, 'G_true': 3,
            'k_star_by_stability': r['k'],
            'ARI_truth_agnes_kstar': adjusted_rand_score(lab, r['labs']['agnes']),
            'ARI_truth_graph_kstar': adjusted_rand_score(lab, r['labs']['graph']),
            'ARI_truth_agnes_kG': adjusted_rand_score(lab, rk['labs']['agnes']),
            'ARI_truth_graph_kG': adjusted_rand_score(lab, rk['labs']['graph']),
            'ARI_truth_kmeans_kG': adjusted_rand_score(lab, KMeans(n_clusters=3, n_init=20, random_state=0)
                                                       .fit_predict(rk['Z'])),
            'silhouette_agnes_kG': rk['sil']['agnes'], 'silhouette_graph_kG': rk['sil']['graph']}


def known_structure_benchmarks(analyzer, G=3, N=240):
    jobs = [(N, G, nz, 10 + s, analyzer.alpha, analyzer.beta, analyzer.gamma)
            for nz in CFG['planted_noise'] for s in range(2 if not QUICK else 1)]
    t0 = time.time()
    res = pd.DataFrame(_pmap(_planted_job, jobs) + _pmap(_sl_job, [2, 3] if not QUICK else [2]))
    res = res[res['ok']]
    res.to_csv(_out('known_structure_benchmarks_runs.csv'), index=False)
    cols = [c for c in res.columns if c.startswith('ARI_truth') or c.startswith('silhouette') or c == 'k_star_by_stability']
    g = res.groupby(['benchmark', 'noise'], dropna=False)[cols].mean().reset_index()
    g.to_csv(_out('known_structure_benchmarks_summary.csv'), index=False)
    print(f"  Benchmarks with KNOWN group structure ({G} planted groups; mean over seeds; {time.time() - t0:.0f}s):")
    print("    (noise = sd of the within-group e, f and ring weights, 0.25 x noise for d. The main model has sd 0.1 in d, e, f "
          "and sd 0.29 in the ring weights (uniform 0.5-1.5), so its weight heterogeneity lies between noise 0.2 and 0.4)")
    print(g[['benchmark', 'noise', 'k_star_by_stability', 'ARI_truth_agnes_kG', 'ARI_truth_graph_kG',
             'ARI_truth_kmeans_kG', 'silhouette_agnes_kG', 'silhouette_graph_kG']].round(3).to_string(index=False))
    fig, ax = plt.subplots(1, 2, figsize=(12, 4.5))
    s = g[g['benchmark'] == 'planted ODE groups']
    for col, lab_ in (('ARI_truth_agnes_kG', 'AGNES'), ('ARI_truth_graph_kG', 'GRAPH'), ('ARI_truth_kmeans_kG', 'k-means')):
        ax[0].plot(s['noise'], s[col], 'o-', label=lab_)
    ax[0].set_xlabel('within-group parameter noise'); ax[0].set_ylabel('ARI with the planted groups')
    ax[0].set_title('Planted groups in the studied model'); ax[0].legend(); ax[0].grid(alpha=0.3)
    ax[1].plot(s['noise'], s['silhouette_agnes_kG'], 'o-', label='AGNES'); ax[1].plot(s['noise'], s['silhouette_graph_kG'], 's-', label='GRAPH')
    ax[1].axhline(float(analyzer.cluster_metrics_ref['agnes']), color='C0', ls=':', label='observed AGNES (main run)')
    ax[1].axhline(float(analyzer.cluster_metrics_ref['graph']), color='C1', ls=':', label='observed GRAPH (main run)')
    ax[1].set_xlabel('within-group parameter noise'); ax[1].set_ylabel('silhouette at k = true G')
    ax[1].set_title('Silhouette level of data with real groups'); ax[1].legend(fontsize=8); ax[1].grid(alpha=0.3)
    plt.tight_layout()
    _savefig('fig_known_structure.png')
    analyzer.benchmark_summary = g
    return g


# ============================================================================
# RELIABILITY OVER INDEPENDENT REALISATIONS, with proper statistics
# ============================================================================
def _reliability_job(run):
    a = EnhancedDynamicalSystemAnalysis(n_nodes=240, alpha_range=(2.0, 6.0), beta_range=(1.0, 2.0),
                                        gamma_range=(1.0, 2.0), seed=42 + run * 10)
    if not a.simulate_system(t_span=(0, 20), dt=0.03, verbose=False):
        return None
    r = _quick_pipeline(a, win=250, k_range=(4, 24))
    out = []
    for m_ in ('agnes', 'graph'):
        met = a._internal_metrics(r['Z'], r['labs'][m_])
        out.append({'run': run + 1, 'method': m_, 'n_clusters': r['k'], 'silhouette': met['silhouette'],
                    'calinski_harabasz': met['calinski_harabasz'], 'davies_bouldin': met['davies_bouldin'],
                    'ari_agnes_graph': adjusted_rand_score(r['labs']['agnes'], r['labs']['graph']),
                    'alpha': a.alpha, 'beta': a.beta, 'gamma': a.gamma})
    return out


def _boot_ci(x, n=5000, seed=0):
    rng = np.random.default_rng(seed)
    x = np.asarray(x, float)
    bs = [rng.choice(x, len(x)).mean() for _ in range(n)]
    return float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))


def run_comparative_analysis(n_runs=None):
    """Independent realisations (new node parameters, couplings, initial states); paired statistics AGNES vs GRAPH."""
    n_runs = n_runs or CFG['reliability_runs']
    print("\n" + "=" * 60)
    print("COMPARATIVE RELIABILITY ANALYSIS: AGNES vs GRAPH")
    print("=" * 60)
    t0 = time.time()
    out = _pmap(_reliability_job, list(range(n_runs)))
    rows = [r for o in out if o for r in o]
    if not rows:
        return None
    df = pd.DataFrame(rows)
    df.to_csv(_out('comparative_reliability_results.csv'), index=False)
    piv = {m_: df[df['method'] == m_].set_index('run') for m_ in ('agnes', 'graph')}
    runs = sorted(set(piv['agnes'].index) & set(piv['graph'].index))
    stats_rows = []
    for met, better in (('silhouette', 'high'), ('calinski_harabasz', 'high'), ('davies_bouldin', 'low')):
        a_, g_ = piv['agnes'].loc[runs, met].values, piv['graph'].loc[runs, met].values
        diff = g_ - a_
        try:
            w_p = wilcoxon(diff).pvalue if np.any(diff != 0) else 1.0
        except Exception:
            w_p = np.nan
        pr = pearsonr(a_, g_) if len(runs) > 2 else (np.nan, np.nan)
        sr = spearmanr(a_, g_) if len(runs) > 2 else (np.nan, np.nan)
        lo, hi = _boot_ci(diff)
        wins = int(np.sum(diff > 0) if better == 'high' else np.sum(diff < 0))
        stats_rows.append({'metric': met, 'n_runs': len(runs), 'mean_AGNES': a_.mean(), 'sd_AGNES': a_.std(ddof=1),
                           'mean_GRAPH': g_.mean(), 'sd_GRAPH': g_.std(ddof=1), 'mean_diff_GRAPH_minus_AGNES': diff.mean(),
                           'boot95_low': lo, 'boot95_high': hi, 'wilcoxon_p_exact': w_p,
                           'GRAPH_better_in_runs': wins, 'pearson_r': pr[0], 'pearson_p': pr[1],
                           'spearman_rho': sr[0], 'spearman_p': sr[1]})
    st = pd.DataFrame(stats_rows)
    st.to_csv(_out('comparative_reliability_stats.csv'), index=False)
    summ = df.groupby('method')[['silhouette', 'n_clusters', 'calinski_harabasz', 'davies_bouldin',
                                 'ari_agnes_graph']].agg(['mean', 'std'])
    summ.to_csv(_out('comparative_reliability_summary.csv'))
    print(f"  {len(runs)} independent realisations ({time.time() - t0:.0f}s). Mean / sd:")
    print(summ.round(3).to_string())
    print("  Paired comparison GRAPH vs AGNES (Wilcoxon signed-rank, bootstrap CI of the mean difference):")
    print(st[['metric', 'mean_diff_GRAPH_minus_AGNES', 'boot95_low', 'boot95_high', 'wilcoxon_p_exact',
              'GRAPH_better_in_runs', 'pearson_r', 'pearson_p', 'spearman_rho', 'spearman_p']].round(4).to_string(index=False))
    fig, axes = plt.subplots(2, 2, figsize=(13, 9))
    sns.boxplot(data=df, x='method', y='silhouette', ax=axes[0, 0]); axes[0, 0].set_title('Silhouette across realisations')
    sns.boxplot(data=df, x='method', y='n_clusters', ax=axes[0, 1]); axes[0, 1].set_title('k selected by stability')
    sns.lineplot(data=df, x='run', y='silhouette', hue='method', marker='o', ax=axes[1, 0])
    axes[1, 0].set_title('Silhouette per realisation')
    a_, g_ = piv['agnes'].loc[runs, 'silhouette'], piv['graph'].loc[runs, 'silhouette']
    axes[1, 1].scatter(a_, g_, s=70, alpha=0.8)
    lim = [min(a_.min(), g_.min()) - 0.03, max(a_.max(), g_.max()) + 0.03]
    axes[1, 1].plot(lim, lim, 'r--'); axes[1, 1].set_xlabel('AGNES silhouette'); axes[1, 1].set_ylabel('GRAPH silhouette')
    pr_ = st.loc[st['metric'] == 'silhouette', 'pearson_r'].values[0]
    axes[1, 1].set_title(f'Paired silhouettes (Pearson r = {pr_:.2f})')
    plt.tight_layout()
    _savefig('comparative_reliability_analysis.png')
    return {'df': df, 'stats': st}


# ============================================================================
# ORCHESTRATION + AUTOMATIC REVISION REPORT
# ============================================================================
OBJECTIVE_STATEMENT = (
    "Objective of the clustering: to group the N nodes by the long-time (late-window) statistics of their "
    "(m,n,p) trajectories - in this model these are the stable equilibrium (m*,n*,p*) of each node, and the "
    "relaxation toward it - and to ask whether the groups are real (null models, benchmarks, stability) and "
    "dynamically meaningful (equilibria, eigenvalues, relaxation times). Internal scores (silhouette, CH, DB, NCut) "
    "describe cluster geometry only; they do not select k (k is selected by resampling stability).")


def run_extended_analyses(analyzer, clustering_results, som_metrics=None, skip=()):
    # steps can be skipped without editing the code:  os.environ['NODE360_SKIP'] = 'parameter_scan,size_sensitivity,k_grid_check'
    skip = tuple(skip) + tuple(x.strip() for x in os.environ.get('NODE360_SKIP', '').split(',') if x.strip())
    """
    Run every extended analysis.  Each step is isolated: a failure in one prints a message and the
    remaining steps still run.  Returns {step: 'ok' | 'failed: ...' | 'skipped'}.
    """
    import traceback
    print("\n" + "=" * 60)
    print("EXTENDED ANALYSES" + ("  [QUICK mode]" if QUICK else ""))
    print("=" * 60)
    print(OBJECTIVE_STATEMENT)
    analyzer.cluster_metrics_ref = {m_: r['metrics']['silhouette'] for m_, r in clustering_results.items()}
    cr = clustering_results
    steps = [
        ('feature_definitions', lambda: feature_definition_table()),
        ('fixed_points', lambda: fixed_point_analysis(analyzer)),
        ('offsets_vs_coupling', lambda: offsets_vs_coupling_strength(analyzer)),
        ('k_grid_check', lambda: k_grid_check(analyzer)),
        ('cluster_interpretation', lambda: interpret_clusters(analyzer, cr)),
        ('feature_importance', lambda: feature_importance_table(analyzer, cr)),
        ('method_complementarity', lambda: method_complementarity(analyzer, cr)),
        ('null_models', lambda: null_model_comparison(analyzer)),
        ('graph_bandwidth', lambda: graph_bandwidth_sensitivity(analyzer)),
        ('baseline_methods', lambda: baseline_methods_comparison(analyzer, cr)),
        ('raw_variances', lambda: raw_feature_variance(analyzer)),
        ('solver_tolerance', lambda: solver_tolerance_sensitivity(analyzer)),
        ('transient_windows', lambda: transient_window_analysis(analyzer)),
        ('figures: cluster space / dynamics / trajectories / SOM', lambda: (
            plot_cluster_space(analyzer, cr), plot_cluster_dynamics(analyzer, cr),
            plot_trajectories_mnp(analyzer, cr), som_dynamical_interpretation(analyzer, cr))),
        ('attractor_search', lambda: attractor_search(analyzer)),
        ('known_structure_benchmarks', lambda: known_structure_benchmarks(analyzer)),
        ('coupling_scan', lambda: coupling_strength_scan(analyzer)),
        ('size_sensitivity', lambda: size_sensitivity(analyzer)),
        ('parameter_scan', lambda: denser_parameter_scan(analyzer)),
    ]
    status = {}
    for i, (name, fn) in enumerate(steps, 1):
        key = name.split(' [')[0]
        if any(s in name for s in skip):
            status[name] = 'skipped'
            continue
        print(f"\n--- R-step {i}/{len(steps)}: {name} ---")
        t0 = time.time()
        try:
            fn()
            status[name] = 'ok'
        except Exception as e:                                     # keep going; report at the end
            status[name] = f'failed: {type(e).__name__}: {e}'
            print(f"  step failed: {type(e).__name__}: {e}")
            traceback.print_exc(limit=3, file=sys.stdout)
            plt.close('all')
        print(f"  ({time.time() - t0:.0f}s)")
    analyzer.extended_status = status
    try:
        write_revision_report(analyzer, clustering_results, status)
    except Exception as e:
        print(f"  report writing failed: {type(e).__name__}: {e}")
    bad = [k for k, v in status.items() if v.startswith('failed')]
    print(f"\nExtended analyses finished: {len(status) - len(bad)} ok, {len(bad)} failed" + (f" ({bad})" if bad else ""))
    return status


def _fmt(x, nd=3):
    try:
        return f"{float(x):.{nd}f}"
    except Exception:
        return str(x)


def write_revision_report(analyzer, clustering_results, status):
    """Plain-text (markdown) summary of the findings and the analysis -> output mapping, filled from the run."""
    L = []
    A = L.append
    A("# Revision report (auto-generated from this run)\n")
    A(f"N = {analyzer.n_nodes}, alpha = {analyzer.alpha}, beta = {analyzer.beta}, gamma = {analyzer.gamma}, "
      f"seed = {analyzer.seed}, k = {analyzer.k} (selected by subsample stability)\n")
    A(OBJECTIVE_STATEMENT + "\n")
    A("## Key findings\n")
    fs = getattr(analyzer, 'fixed_point_summary', None)
    if fs:
        A(f"* **State space / dynamics.** Every node is an independent 3-D system with "
          f"{fs['fixed_points_per_node']} equilibria (one stable, one saddle). Stable equilibria: "
          f"{fs['nodes_with_exactly_one_stable_fp']}/{fs['n_nodes']}; {100 * fs['frac_focus']:.0f}% are foci. "
          f"Relaxation time {_fmt(fs['tau_min'], 2)}..{_fmt(fs['tau_max'], 2)} (median {_fmt(fs['tau_median'], 2)}). "
          + (f"Simulated end states agree with the exact equilibria to {fs['sim_vs_exact_err_max']:.1e}. "
             if 'sim_vs_exact_err_max' in fs else "")
          + "The clustered features are therefore the equilibrium coordinates (m*,n*,p*), not noise.")
    kg = getattr(analyzer, 'k_grid_check', None)
    if kg is not None:
        A(f"* **k grid.** Stability on the extended grid 2..24 is highest at k = {kg['k_full_grid']} "
          f"(main analysis: k = {kg['k_used']} on grid 4..24). Small k is always the most stable partition of a continuum; "
          f"report k as the finest stable partition, not as a natural cluster number.")
    cs = getattr(analyzer, 'coupling_scan', None)
    if cs is not None:
        s = cs[cs['kappa'] == 0]
        A(f"* **No coupling-driven transition.** With coupling='self' the nodes are independent and alpha,beta,gamma "
          f"are offsets. Scanning the K scale ({_fmt(s['K_scale'].min(), 2)}..{_fmt(s['K_scale'].max(), 1)}) the "
          f"oscillatory fraction at T=25 varies up to {_fmt(s['f_osc_T25'].max(), 2)} but at T=250 it is at most "
          f"{_fmt(s['f_osc_T250'].max(), 2)}; all runs are linearly stable. The apparent transition is a finite-horizon "
          f"(slow damping) effect. A genuine explicit coupling is available as coupling='diffusive' (kappa).")
    nm = getattr(analyzer, 'null_results', None)
    if nm is not None:
        sub = nm[nm['metric'] == 'silhouette']
        for _, r in sub.iterrows():
            floor = 1.0 / (1 + r['n_null'])
            ptxt = f"p <= {_fmt(r['p_empirical'], 4)} (no surrogate reached the observed value)" if r['p_empirical'] <= floor + 1e-12 \
                else f"empirical p = {_fmt(r['p_empirical'], 4)}"
            A(f"* **Null model** {r['method'].upper()} vs {r['null_model']}: observed silhouette "
              f"{_fmt(r['observed'])} vs null mean {_fmt(r['null_mean'])} (95th pct {_fmt(r['null_95th_pct_best_side'])}), {ptxt}.")
    gs = getattr(analyzer, 'graph_sensitivity', None)
    if gs is not None:
        d = gs[gs['is_default']]
        rbf = gs[(gs['affinity'] == 'full RBF') & (gs['sigma_scale'] == 0.1)]
        deg = gs[gs['largest_cluster_frac'] > 0.5]
        A(f"* **GRAPH sensitivity.** Silhouette ranges {_fmt(gs['silhouette'].min())}..{_fmt(gs['silhouette'].max())} "
          f"over the affinity grid (default {_fmt(d['silhouette'].iloc[0]) if len(d) else 'n/a'}); the full RBF kernel at 0.1 x "
          f"median distance gives {_fmt(rbf['silhouette'].iloc[0]) if len(rbf) else 'n/a'} (largest cluster fraction "
          f"{_fmt(rbf['largest_cluster_frac'].iloc[0]) if len(rbf) else 'n/a'}). "
          + (f"{len(deg)} of {len(gs)} settings degenerate (one cluster holds > 50% of the nodes): "
             + ", ".join(f"{r.affinity} n={'' if pd.isna(r.n_neighbors) else int(r.n_neighbors)} width {r.sigma_scale}" for r in deg.itertuples()) + ". "
             if len(deg) else "No setting degenerates (largest cluster <= 50% everywhere). ")
          + "The GRAPH result is therefore sensitive to the affinity choice (see graph_bandwidth_sensitivity.csv).")
    cp = getattr(analyzer, 'cluster_profiles_par', None)
    if cp is not None:
        pv = cp.pivot(index='quantity', columns='method', values='eta2')
        gen = [q for q in ('K_zz_rowsum', 'K_yy_rowsum', 'd', 'e', 'f') if q in pv.index]
        A("* **What the clusters encode.** Between-cluster eta^2 of the generating parameters: "
          + "; ".join(f"{q} {_fmt(pv.loc[q].mean(), 2)}" for q in gen)
          + ". A large value for the ring-weight row sum K_zz_rowsum and ~0 for d, e, f means the partition mostly bins the "
            "random coupling weights (through the equilibrium they set), not an emergent dynamical structure.")
    cm = getattr(analyzer, 'complementarity', None)
    if cm:
        A(f"* **AGNES vs GRAPH.** ARI = {_fmt(cm['ARI'])}, NMI = {_fmt(cm['NMI'])}, matched agreement = "
          f"{_fmt(cm['matched_agreement'])}; {cm['n_disagree']} nodes are assigned differently (mean AGNES silhouette of these "
          f"nodes {_fmt(cm['mean_silhouette_disagree'])} vs {_fmt(cm['mean_silhouette_agree'])} for the others: low values mean they lie "
          f"near cluster boundaries). Both methods explain the equilibrium coordinates about equally well (method_dynamical_signatures.csv), "
          f"so there is no consistent winner; they differ mainly in where they cut a continuum.")
    bm = getattr(analyzer, 'benchmark_summary', None)
    if bm is not None:
        p = bm[bm['benchmark'] == 'planted ODE groups']
        A("* **Known-structure benchmarks.** Planted groups inside the studied model are recovered "
          f"with ARI up to {_fmt(p['ARI_truth_agnes_kG'].max(), 2)} (AGNES) / {_fmt(p['ARI_truth_graph_kG'].max(), 2)} (GRAPH) at "
          "low within-group noise and degrade as the groups overlap; the silhouette of data with REAL but overlapping groups "
          "is comparable to the observed values (compare fig_known_structure.png), i.e. silhouette alone cannot tell "
          "'continuum cut into pieces' from 'real groups'. Stuart-Landau frequency groups give the oscillatory reference "
          "(known_structure_benchmarks_summary.csv).")
    ss = getattr(analyzer, 'size_summary', None)
    if ss is not None:
        A(f"* **Why N = 360.** Over N = {int(ss['N'].min())}..{int(ss['N'].max())} the silhouette (AGNES "
          f"{_fmt(ss['sil_agnes'].min())}..{_fmt(ss['sil_agnes'].max())}) and k "
          f"({_fmt(ss['k_star_mean'].min(), 1)}..{_fmt(ss['k_star_mean'].max(), 1)}) are shown in size_sensitivity_summary.csv.")
    at = getattr(analyzer, 'attractor_table', None)
    if at is not None and 'found_mean_eps0.01' in at:
        ok = at.dropna(subset=['found_mean_eps0.01'])
        A(f"* **Attractor finding.** With late-window means as features, DBSCAN finds exactly one attractor per "
          f"node in {int((ok['found_mean_eps0.01'] == 1).sum())}/{len(ok)} sampled nodes, matching the exact analysis; "
          f"standardised features produce spurious extra groups in {int((ok['found_standardised_eps0.3'] > 1).sum())} nodes.")
    if hasattr(analyzer, 'som_equilibrium_rho'):
        A(f"* **SOM interpretation.** Spearman correlation between SOM-grid distance and equilibrium distance of "
          f"node pairs = {_fmt(analyzer.som_equilibrium_rho)} (SOM position orders the equilibria).")
    A("\n## Analysis -> output map\n")
    A("| Analysis | Output (OUTPUT_DIR) |\n|---|---|")
    mapping = [
        ("State-space analysis", "fixed_point_analysis.csv, fig_cluster_dynamics.png"),
        ("Why N=360", "size_sensitivity_*.csv, fig_size_sensitivity.png"),
        ("Interpretation, SOM, objective", "cluster_dynamical_profiles.csv, cluster_vs_dynamical_quantities.csv, fig_som_dynamics.png, objective statement in log"),
        ("Reference cases", "null_model_comparison.csv, baseline_methods_comparison.csv, known_structure_benchmarks_*.csv"),
        ("Methods complementary?", "method_contingency_table.csv, method_dynamical_signatures.csv"),
        ("Attractor finding, features", "attractor_search.csv"),
        ("Simple known system", "known_structure_benchmarks_*.csv, fig_known_structure.png"),
        ("Feature importance", "feature_importance.csv, fig_feature_importance.png, feature_definitions.csv"),
        ("PCA vs t-SNE, readability, trajectories", "fig_cluster_space.png, fig_trajectories_mnp.png"),
        ("Offsets vs coupling", "offsets_vs_coupling_strength.csv, coupling_scan_*.csv, fig_coupling_scan.png"),
        ("Dynamical content", "raw_feature_variances.csv, solver_tolerance_sensitivity.csv, transient_window_analysis.csv"),
        ("Evaluation bias", "NCut columns in clustering_metrics.csv, known_structure_benchmarks_*.csv, cluster_vs_dynamical_quantities.csv"),
        ("Null model / GRAPH bandwidth", "null_model_comparison.csv, graph_bandwidth_sensitivity.csv, fig_graph_bandwidth.png"),
        ("Denser scan, exact p, feature table", "parameter_scan_*.csv, feature_definitions.csv"),
        ("k at the grid edge (own check)", "k_grid_check_stability.csv"),
    ]
    for c, o in mapping:
        A(f"| {c} | {o} |")
    A("\n## Step status\n")
    for k, v in status.items():
        A(f"* {k}: {v}")
    with open(_out('revision_report.md'), 'w', encoding='utf-8') as fh:
        fh.write("\n".join(L))
    print(f"  revision report written to {_out('revision_report.md')}")


# Main execution functions (revised)
def _print_df(title, df, cols=None, floatfmt="{:.3f}".format):
    print(f"\n{title}")
    print((df if cols is None else df[cols]).to_string(index=False, float_format=floatfmt))


def _save_fig(name, dpi=300, pdf=False):
    plt.savefig(_out(name), dpi=dpi, bbox_inches='tight')
    if pdf:
        plt.savefig(_out(os.path.splitext(name)[0] + '.pdf'), bbox_inches='tight')
    print(f"  saved {_out(name)}")
    if SHOW_PLOTS:
        plt.show()
    plt.close('all')


def export_all_tables(analyzer, clustering_results):
    """Write every result table to OUTPUT_DIR as CSV."""
    lab = {'node': np.arange(analyzer.n_nodes)}
    for m, r in clustering_results.items():
        lab[f'label_{m}'] = r['labels']
    pd.DataFrame(lab).to_csv(_out('cluster_labels.csv'), index=False)
    pd.DataFrame(analyzer.features).to_csv(_out('features_raw.csv'), index=False)
    pd.DataFrame(analyzer.Z).to_csv(_out('representation_Z.csv'), index=False)
    pd.DataFrame([{'method': m, 'k': r['metrics']['n_clusters'], 'silhouette': r['metrics']['silhouette'],
                   'calinski_harabasz': r['metrics']['calinski_harabasz'],
                   'davies_bouldin': r['metrics']['davies_bouldin'],
                   'ncut': r['metrics'].get('ncut', np.nan), 'ncut_per_cluster': r['metrics'].get('ncut_norm', np.nan),
                   'cluster_sizes': list(map(int, r['metrics']['cluster_sizes']))}
                  for m, r in clustering_results.items()]).to_csv(_out('clustering_metrics.csv'), index=False)
    ki = getattr(analyzer, 'k_info', None)
    if ki is not None and ki.get('table') is not None:
        ki['table'].to_csv(_out('k_selection_stability.csv'), index=False)
        ki['combined'].rename('stability_mean_over_methods').to_csv(_out('k_selection_combined.csv'))
    if getattr(analyzer, 'k_sensitivity', None) is not None:
        analyzer.k_sensitivity.to_csv(_out('k_sensitivity.csv'), index=False)
    vr = getattr(analyzer, 'validation_results', None)
    if vr is not None:
        vr['table'].to_csv(_out('dynamical_validation_tests.csv'), index=False)
        vr['sync'].to_csv(_out('dynamical_validation_sync.csv'), index=False)
        vr['node_indicators'].to_csv(_out('dynamical_validation_node_indicators.csv'), index=False)
    sm = getattr(analyzer, 'stability_metrics', None)
    if sm is not None:
        sm['results_df'].to_csv(_out('stability_all_runs.csv'), index=False)
        sm['summary_df'].to_csv(_out('stability_summary.csv'), index=False)
        sm['tol_table'].to_csv(_out('stability_tolerance_robustness.csv'), index=False)
    print(f"  tables exported to {OUTPUT_DIR}")


class _Tee:
    """Duplicate stdout into a log file in OUTPUT_DIR."""
    def __init__(self, *streams):
        self.streams = streams
    def write(self, s):
        for st in self.streams:
            st.write(s)
    def flush(self):
        for st in self.streams:
            st.flush()


def run_agnes_graph_analysis(seed=42, n_nodes=360, coupling='self', make_trelliscope=True,
                             feature_dynamic_tol=FEATURE_DYNAMIC_TOL, stability_kwargs=None,
                             sensitivity=True, n_subsamples=20, k_range=(4, 24),
                             t_span=(0, 25), dt=0.02, som_grid=(15, 15), som_iterations=20000,
                             prefix='enhanced_agnes_graph_analysis', extended_analyses=True):
    """
    Full workflow. Revision-relevant steps: 5 (matched clustering, k by stability),
    6 (dynamical validation), 7 (systematic stability scan).
    NOTE: MiniSom `iterations` are single-sample updates (not epochs), hence 20000.
    """
    print("=" * 60)
    print("ENHANCED DYNAMICAL SYSTEM ANALYSIS (REVISED)")
    print("AGNES & GRAPH CLUSTERING METHODS")
    print(f"Output directory: {OUTPUT_DIR}")
    print("=" * 60)

    print("\n1. Initializing coupled dynamical system...")
    analyzer = EnhancedDynamicalSystemAnalysis(n_nodes=n_nodes, alpha_range=(1.0, 8.0),
                                               beta_range=(0.5, 2.0), gamma_range=(0.5, 2.0),
                                               coupling=coupling, seed=seed)
    analyzer.model_summary()

    print("\n2. Running system simulation...")
    if not analyzer.simulate_system(t_span=t_span, dt=dt):
        print("System simulation failed. Check parameters and try again.")
        return None

    print("\n3. Extracting statistical features...")
    try:
        features = analyzer.extract_features(window_size=300, dynamic_tol=feature_dynamic_tol)
    except Exception as e:
        print(f"Feature extraction failed: {e}")
        return None

    print("\n4. Training Self-Organizing Map...")
    try:
        som_metrics = analyzer.train_som(features, grid_size=som_grid, iterations=som_iterations)
    except Exception as e:
        print(f"SOM training failed: {e}")
        som_metrics = {'error': str(e)}
    if 'error' in som_metrics:
        print(f"  SOM unavailable: {som_metrics['error']}")
        som_metrics = {}                       # plots show 'No SOM metrics available'

    print("\n5. AGNES & GRAPH clustering (matched protocol, k by stability)...")
    clustering_results = analyzer.perform_clustering(features, methods=('agnes', 'graph'), k_range=k_range,
                                                     n_subsamples=n_subsamples, run_sensitivity=sensitivity)
    if not clustering_results:
        return None
    rows = [{'method': m.upper(), 'k': r['metrics']['n_clusters'], 'silhouette': r['metrics']['silhouette'],
             'CH': r['metrics']['calinski_harabasz'], 'DB': r['metrics']['davies_bouldin']}
            for m, r in clustering_results.items()]
    _print_df("Clustering summary (same Z, same k):", pd.DataFrame(rows))
    if hasattr(analyzer, 'k_sensitivity'):
        ks = analyzer.k_sensitivity
        _print_df("k-sensitivity (GRAPH default vs AGNES):",
                  ks[(ks['method'] == 'agnes') | ks['is_default']],
                  ['method', 'k', 'silhouette', 'calinski_harabasz', 'davies_bouldin', 'ari_vs_agnes'])

    print("\n6. Dynamical validation of clusters (independent indicators)...")
    try:
        vr = analyzer.validate_clusters_dynamically(clustering_results)
        _print_df("Between-cluster differences (Kruskal-Wallis):", vr['table'])
        if len(vr['sync']):
            _print_df("Intra-cluster phase coherence vs permutation null:", vr['sync'])
    except Exception as e:
        print(f"Dynamical validation skipped: {e}")

    print("\n7. Systematic stability analysis...")
    try:
        analyzer.analyze_stability(**(stability_kwargs or {}))
        _print_df("Regime shares by alpha:", analyzer.stability_metrics['summary_df']
                  .query("param == 'alpha'"),
                  ['value', 'n_runs', 'share_stable', 'share_oscillatory', 'share_mixed',
                   'share_unstable', 'osc_ci_low', 'osc_ci_high'])
        _print_df("Robustness to amplitude tolerance:", analyzer.stability_metrics['tol_table'])
    except Exception as e:
        print(f"Stability analysis skipped due to error: {e}")

    if extended_analyses:
        print("\n7b. Extended analyses (state space, null models, benchmarks, coupling, size, attractors)...")
        run_extended_analyses(analyzer, clustering_results, som_metrics)

    print("\n8. Generating visualizations...")
    try:
        analyzer.create_comprehensive_plots(clustering_results, som_metrics, features)
        _save_fig('agnes_graph_comprehensive_analysis.png', pdf=True)
        analyzer.create_revision_plots(clustering_results)
        _save_fig('revision_diagnostics.png')
    except Exception as e:
        print(f"Plot generation encountered issues: {e}")

    if make_trelliscope:
        print("\n9. Creating interactive Trelliscope plots...")
        try:
            analyzer.create_trelliscope_plots(clustering_results, plots_per_page=40)
        except Exception as e:
            print(f"Trelliscope plot creation failed: {e}")

    print("\n10. Saving analysis results...")
    results = analyzer.save_analysis_results(prefix)
    export_all_tables(analyzer, clustering_results)

    print("\n" + "=" * 60)
    print("ANALYSIS COMPLETED - FINAL SUMMARY")
    print("=" * 60)
    print(f"  N={analyzer.n_nodes}, alpha={analyzer.alpha:.2f}, beta={analyzer.beta:.2f}, "
          f"gamma={analyzer.gamma:.2f}, features={features.shape[1]}, "
          f"fixed-point feature tol={feature_dynamic_tol}")
    print(f"  k = {analyzer.k} ({analyzer.k_info['criterion']}; grid {k_range[0]}..{k_range[1]})")
    best = max(clustering_results, key=lambda x: clustering_results[x]['metrics']['silhouette'])
    sil = clustering_results[best]['metrics']['silhouette']
    print(f"  Highest silhouette (reported only): {best.upper()} = {sil:.4f}")
    if hasattr(analyzer, 'method_agreement'):
        print(f"  AGNES-GRAPH agreement: ARI={analyzer.method_agreement['ARI']:.3f}")
    if som_metrics and 'quantization_error' in som_metrics:
        print(f"  SOM: QE={som_metrics['quantization_error']:.4f}, TE={som_metrics['topographic_error']:.4f}")
    print("  NOTE: the implemented coupling operator has no node-to-node interaction (nodes are independent); "
          "synchronisation results are not evidence of network coupling.")
    vr_ = getattr(analyzer, 'validation_results', None)
    if vr_ is not None and vr_['n_oscillatory_nodes'] == 0:
        print("  NOTE: all nodes settle to fixed points; frequency/phase indicators are undefined. "
              "Clusters group fixed-point values; amplitude/settling-time (computed on a disjoint window "
              "from the raw trajectories) are the only valid independent indicators.")

    return {'analyzer': analyzer, 'features': features, 'clustering_results': clustering_results,
            'som_metrics': som_metrics, 'stability_metrics': getattr(analyzer, 'stability_metrics', None),
            'validation_results': getattr(analyzer, 'validation_results', None), 'results': results}


def demonstrate_parameter_sensitivity():
    """Effect of (alpha, beta, gamma) on clustering; k chosen per setting by stability (not silhouette)."""
    print("\n" + "=" * 60)
    print("PARAMETER SENSITIVITY ANALYSIS")
    print("=" * 60)
    parameter_sets = [
        {'alpha': 2.0, 'beta': 1.0, 'gamma': 1.0, 'description': 'Low (alpha=2)'},
        {'alpha': 5.0, 'beta': 1.5, 'gamma': 1.5, 'description': 'Medium (alpha=5)'},
        {'alpha': 8.0, 'beta': 2.0, 'gamma': 2.0, 'description': 'High (alpha=8)'}]
    results_comparison = []
    for i, params in enumerate(parameter_sets):
        print(f"\nTesting Parameter Set {i + 1}: {params['description']}")
        analyzer = EnhancedDynamicalSystemAnalysis(n_nodes=180, alpha=params['alpha'], beta=params['beta'],
                                                   gamma=params['gamma'], seed=42 + i)
        if not analyzer.simulate_system(t_span=(0, 15), dt=0.05):
            print("  Simulation failed")
            continue
        features = analyzer.extract_features(window_size=200)
        cr = analyzer.perform_clustering(features, methods=('agnes', 'graph'), n_subsamples=10,
                                         run_sensitivity=False)
        if not cr:
            print("  Clustering failed")
            continue
        for method, result in cr.items():
            results_comparison.append({
                'parameter_set': params['description'], 'method': method,
                **{k_: params[k_] for k_ in ('alpha', 'beta', 'gamma')},
                'n_clusters': result['metrics']['n_clusters'], 'silhouette': result['metrics']['silhouette'],
                'calinski_harabasz': result['metrics']['calinski_harabasz'],
                'davies_bouldin': result['metrics']['davies_bouldin'],
                'min_cluster_size': int(np.min(result['metrics']['cluster_sizes'])),
                'graph_components': getattr(analyzer, 'spectral_report', {}).get('connected_components', np.nan)})
        print("  Analysis completed")

    if results_comparison:
        df = pd.DataFrame(results_comparison)
        df.to_csv(_out('parameter_sensitivity_results.csv'), index=False)
        fig, axes = plt.subplots(2, 2, figsize=(15, 12))
        for ax, (col, title) in zip(axes.ravel(), [('silhouette', 'Silhouette Score'),
                                                    ('n_clusters', 'Number of Clusters (k by stability)'),
                                                    ('calinski_harabasz', 'Calinski-Harabasz Score'),
                                                    ('davies_bouldin', 'Davies-Bouldin Score (Lower is Better)')]):
            sns.barplot(data=df, x='parameter_set', y=col, hue='method', ax=ax)
            ax.set_title(title + (' (log scale)' if col == 'calinski_harabasz' else ''))
            if col == 'calinski_harabasz':
                ax.set_yscale('log')                              # CH differs by >100x between sets / methods
        plt.tight_layout()
        _save_fig('parameter_sensitivity_comparison.png')
        _print_df("Parameter sensitivity summary:", df)
        print("  NOTE: alpha, beta and gamma change TOGETHER here, so differences cannot be attributed to one parameter "
              "(see parameter_scan_trend_tests.csv for the one-at-a-time scan); a GRAPH CH far below AGNES CH or a very "
              "small min_cluster_size signals degenerate tiny clusters at that k.")
    return results_comparison


if __name__ == "__main__":
    for _s in (sys.stdout, sys.stderr):        # Windows consoles default to cp1252; avoid encoding errors
        try:
            _s.reconfigure(encoding='utf-8', errors='replace')
        except Exception:
            pass
    _log = open(_out('run_log.txt'), 'w', encoding='utf-8')
    _stdout = sys.stdout
    sys.stdout = _Tee(_stdout, _log)
    try:
        print("Starting Enhanced Dynamical System Analysis with AGNES & GRAPH Methods")
        main_results = run_agnes_graph_analysis()
        if main_results is not None:
            print("\nMain analysis completed successfully.")
            demonstrate_parameter_sensitivity()
            run_comparative_analysis()                 # extended statistics (joblib, Wilcoxon, bootstrap CI)
            print(f"\nALL ANALYSES COMPLETED. Everything saved in: {OUTPUT_DIR}")
        else:
            print("\nMain analysis failed. Please check system parameters and try again.")
    finally:
        sys.stdout = _stdout
        _log.close()