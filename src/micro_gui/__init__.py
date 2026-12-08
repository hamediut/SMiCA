"""
Micro_GUI - Microstructure Analysis GUI Application

A professional GUI application for analyzing microstructure images using
correlation functions and statistical analysis methods.
"""

__version__ = '0.4.0'  # also in setup.py and installer/SMiCA.iss - change all three
__author__ = 'Hamed Amiri'
__email__ = 'amiiri.hamed@gmail.com'

from .analysis.smds import calculate_s2, calculate_s2_3d

__all__ = ['calculate_s2', 'calculate_s2_3d']
