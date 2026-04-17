import sys
import pathlib

sys.path.insert(0, str(pathlib.Path(__file__).absolute().parents[3]))

from core.ops.xccl_ops import AllReduce_H2D_Op

OP_MAPPING = {"torch": AllReduce_H2D_Op}
