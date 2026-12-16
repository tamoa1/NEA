import numpy as np
from layers import upconv
import pytest


class TestUpConv:
    def setup_method(self):
        self.upconv_layer = upconv(C_in=1, C_out=1)
        self.upconv_layer._W = np.array([[[[1, 1],
                                            [1, 1]]]])

    def test_forward_normal(self):
        A = np.array([[[[1]]]])

        out = self.upconv_layer.forward(A)

        expected = np.array([[[[1, 1],
                                [1, 1]]]])

        assert out.shape == (1, 1, 2, 2)
        assert np.array_equal(out, expected)


    def test_forward_boundary(self):
        A = np.array([[[[1, 2],
                        [3, 4]]]])

        out = self.upconv_layer.forward(A)

        expected = np.array([[[[1, 1, 2, 2],
                                [1, 1, 2, 2],
                                [3, 3, 4, 4],
                                [3, 3, 4, 4]]]])

        assert out.shape == (1, 1, 4, 4)
        assert np.array_equal(out, expected)


    def test_forward_erroneous(self):
        A = np.full((1, 1, 512, 128), np.nan)

        with pytest.raises(ValueError):
            self.upconv_layer.forward(A)
