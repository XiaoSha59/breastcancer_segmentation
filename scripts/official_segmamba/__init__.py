"""
Official ge-xing/SegMamba package wrapper preserving segmamba.py 100% verbatim
while providing SegMamba's Tri-orientated Mamba (bimamba_type="v3") via mamba_ssm >= 2.x.
"""

from official_segmamba.mamba_v3 import load_official_segmamba_class

__all__ = ["load_official_segmamba_class"]
