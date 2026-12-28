'''
Tests for the wake sources in impedances/wakes.py
'''

import unittest

import numpy as np

from PyHEADTAIL.impedances import wakes
from PyHEADTAIL.particles.slicing import UniformBinSlicer


class TestParallelPlatesResistiveWall(unittest.TestCase):
    '''The parallel plates classes are resistive walls with fixed
    Yokoya factors. Vertical plates are horizontal plates with the
    two transverse planes exchanged.
    '''
    def setUp(self):
        self.params = dict(pipe_radius=0.02, resistive_wall_length=100.,
                           conductivity=1e6, dt_min=1e-12)
        self.slicer = UniformBinSlicer(10, n_sigma_z=2)
        self.dt = -np.array([1e-11, 1e-10, 1e-9])

    def evaluate(self, wake_source):
        return {type(kick).__name__: kick.wake_function(self.dt, beta=1.)
                for kick in wake_source.get_wake_kicks(self.slicer)}

    def check(self, wake_source, yokoya):
        expected = self.evaluate(wakes.ResistiveWall(
            Yokoya_X1=yokoya[0], Yokoya_Y1=yokoya[1],
            Yokoya_X2=yokoya[2], Yokoya_Y2=yokoya[3], **self.params))
        result = self.evaluate(wake_source)
        self.assertEqual(set(result), set(expected))
        for name in expected:
            np.testing.assert_allclose(result[name], expected[name])

    def test_horizontal_plates(self):
        self.check(
            wakes.ParallelHorizontalPlatesResistiveWall(**self.params),
            np.pi**2 / 24. * np.array([1., 2., -1., 1.]))

    def test_vertical_plates(self):
        self.check(
            wakes.ParallelVerticalPlatesResistiveWall(**self.params),
            np.pi**2 / 24. * np.array([2., 1., 1., -1.]))


if __name__ == '__main__':
    unittest.main()
