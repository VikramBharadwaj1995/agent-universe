# Import datasets before any torch-importing module to avoid Windows CUDA DLL conflict.
# When torch is loaded before datasets, importing datasets causes a segfault on Windows.
import datasets as _datasets  # noqa: F401 — side-effect import only

from .hack_detector import HackDetector
from .hack_inducer import HackableReward, UtilizationReward, PRMGuidedReward

__all__ = ["HackDetector", "HackableReward", "UtilizationReward", "PRMGuidedReward"]

