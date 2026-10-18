"""
config.py

Purpose: 
Centralises all system parameters (carrier frequency fc, bandwidth B, antenna counts Nt, Nr, subcarriers Nc), file paths, simulation defaults, and training hyperparameters.
"""

from pathlib import Path                                                        
import torch                                                                    
                                                                                
BASE_DIR           = Path(__file__).resolve().parent
DATA_DIR           = BASE_DIR / "data"
RAW_DATA_DIR       = DATA_DIR / "raw"
PROCESSED_DATA_DIR = DATA_DIR / "sydney"            # default sim
SAVED_MODELS_DIR   = BASE_DIR / "saved_models"
OUTPUTS_DIR        = BASE_DIR / "outputs"

DEFAULT_DATASET    = "sydney"

def get_dataset_dir(dataset_name=None):
    """
    Resolves the directory containing dataset arrays for 'sydney' or any extra simulation (e.g. 'o1').
    """
    if dataset_name is None:
        dataset_name = DEFAULT_DATASET
    name = str(dataset_name).strip().lower()

    if name in ("sydney", "processed"):
        return DATA_DIR / "sydney"

    custom_dir = DATA_DIR / name
    if custom_dir.exists():
        return custom_dir

    raw_dir = RAW_DATA_DIR / name
    if raw_dir.exists():
        return raw_dir

    raise FileNotFoundError(
        f"Dataset '{dataset_name}' not found. Checked: {custom_dir} and {PROCESSED_DATA_DIR}."
    )

# Physical & MIMO Array Constants                                               
FC = 3.5e9   # 3.5 GHz carrier frequency                               
B  = 10.0e6  # 10 MHz raw ray-tracing bandwidth (not one resource block)
SUBCARRIER_SPACING_HZ = 15_000.0  # Sydney OFDM grid
C  = 3.0e8   # Speed of light                                          
LAMBDA_VAL      = C / FC
ANTENNA_SPACING = LAMBDA_VAL / 2.0
N_USERS         = 27805
NT              = 32                # Transmit antennas at Base Station                       
NR              = 1                 # Single antenna user equipment                           
NC              = 12                # 12 OFDM subcarriers                                     
NS              = 14                # 14 OFDM symbols per slot / resource block                                     

SLOT_DURATION_S = 1e-3              # Approximate duration of the 14 OFDM symbols
PILOT_SYMBOLS_BY_DENSITY = {100: (2, 5, 8, 11), 75: (2, 5, 11), 50: (2, 11), 25: (2,)}  # 0 indexing
PILOT_ANTENNAS_PER_CELL = 2        # Ideal orthogonal-code separation assumed by Yang et al.
DATA_SYMBOL = 12                    # First zero-based symbol after the last Fig. 3 pilot
                                                                                
# Simulation Defaults                                                           
DEFAULT_SNR          = 15.0    # dB                                                 
DEFAULT_FADING_RATIO = 0.1     # Rayleigh scattering K - noise                        
DEFAULT_LOC_STD      = 1.0     # GPS standard deviation (meters)                    
DEFAULT_ETA          = 50      # Reduced pilot density (50%)                        
PILOT_OVERHEAD_RATIO = 0.0476  # 8 pilot REs / 168 total REs per RB             
DEFAULT_N_TRAIN      = 1000    # Default number of training samples to use (subsampled from train split)

# Benchmark Sweeps                                                              
SWEEP_SNR          = [0, 5, 10, 15, 20, 25, 30]
SWEEP_LOC_STD      = [0, 1, 2, 3, 4, 5]
SWEEP_FADING_RATIO = [0.0, 0.05, 0.1, 0.15, 0.2]
SWEEP_ETA          = [25, 50, 75, 100]
SWEEP_N_TRAIN      = [250, 500, 1000, 2000, 5000, 10000]
SWEEP_UE_SPEEDS_M_S = [0.0, 1.5, 5.0, 15.0, 30.0]       # User speeds
SWEEP_DATA_SLOT_OFFSETS = [0, 1, 2, 5]                  # Data slot indices measured from the experiment start

# Training Hyperparameters                                                      
TEST_SIZE     = 0.2
VAL_SIZE      = 0.125   # 1/8 (10% of 80% train+val size)
RANDOM_SEED   = 1
BATCH_SIZE    = 128
LEARNING_RATE = 1e-3
EPOCHS_RM     = 1000
EPOCHS_RP     = 100
EPOCHS_INT    = 200
DEVICE        = "cuda" if torch.cuda.is_available() else ("mps" if torch.backends.mps. 
is_available() else "cpu")
# search for best parameters
# Coordinates are normalized in [0, 1] (variance ~0.05), so gamma='scale' is ~10.
# Gamma values should be scaled appropriately for normalized inputs.
PARAM_GRID = {'C': [0.1, 1, 10, 50, 100, 500],
              'gamma': ['scale', 0.1, 0.5, 1, 5, 10, 20, 50],
              'kernel': ['rbf']}
PARAM_GRID_MIN = {'C': [1, 10, 50, 100],
                  'gamma': ['scale', 1.0, 5.0, 10.0, 20.0],
                  'kernel': ['rbf']}
