#!/usr/bin/env python3

from ._version import __version__

try:
    from . import algorithms
except ImportError:
    pass

try:
    from . import data
except ImportError:
    pass

try:
    from . import gym
except ImportError:
    pass

try:
    from . import text
except ImportError:
    pass

try:
    from . import vision
except ImportError:
    pass

try:
    from . import optim
except ImportError:
    pass

try:
    from . import nn
except ImportError:
    pass

from . import benchmarks
from .utils import *
