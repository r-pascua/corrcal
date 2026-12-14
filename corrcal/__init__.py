import logging
from pathlib import Path

from . import _cfuncs as _cfuncs
from . import beams as beams
from . import calibrate as calibrate
from . import gridding as gridding
from . import linalg as linalg
from . import models as models
from . import optimize as optimize
from . import parsers as parsers
from . import sparse as sparse
from . import utils as utils
from .calibrate import CorrCal as CorrCal
from .sparse import SparseCov as SparseCov

LOGGER = logging.getLogger(name="corrcal_logger", level=logging.WARNING)
NOISE_MODELS = {}

# Ripped from hera_sim
try:
    from importlib.metadata import PackageNotFoundError, version
except ImportError:
    from importlib_metadata import PackageNotFoundError, version

try:
    DATA_PATH = Path(__file__).parent / "data"
    SRC_PATH = Path(__file__).parent / "src"
    __version__ = version(__name__)
except PackageNotFoundError:
    print("corrcal is not installed.")
