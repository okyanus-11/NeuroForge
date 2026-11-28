"""Small datasets used in the first NeuroForge experiments."""

XOR_INPUTS = [[0.0, 0.0], [0.0, 1.0], [1.0, 0.0], [1.0, 1.0]]
XOR_TARGETS = [[0.0], [1.0], [1.0], [0.0]]

AND_INPUTS = XOR_INPUTS
AND_TARGETS = [[0.0], [0.0], [0.0], [1.0]]

OR_INPUTS = XOR_INPUTS
OR_TARGETS = [[0.0], [1.0], [1.0], [1.0]]
