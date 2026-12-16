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


    def test_backward_normal(self):
        A = np.array([[[[1, 2],
                        [3, 4]]]])

        d_out = np.array([[[[1, 1, 1, 1],
                            [1, 1, 1, 1],
                            [1, 1, 1, 1],
                            [1, 1, 1, 1]]]])
        
        self.upconv_layer.forward(A)

        dX = self.upconv_layer.backward(d_out)



        expected_dX = np.array([[[[4, 4],
                                  [4, 4]]]])


        expected_dW = np.array([[[[10, 10],
                                  [10, 10]]]])

        assert dX.shape == (1, 1, 2, 2)
        assert self.upconv_layer._dW.shape == (1, 1, 2, 2)
        assert self.upconv_layer._db.shape == (1,)
        assert np.array_equal(self.upconv_layer._dW, expected_dW)
        assert np.array_equal(self.upconv_layer._db, np.array([16]))
        assert np.array_equal(dX, expected_dX)


    def test_backward_boundary(self):
        A = np.array([[[[1]]]])

        d_out = np.array([[[[1, 2],
                            [3, 4]]]])

        self.upconv_layer._W = np.array([[[[1, 2],
                                            [3, 4]]]])

        out = self.upconv_layer.forward(A)

        dX = self.upconv_layer.backward(d_out)
        expected_dX = np.array([[[[30]]]])

        expected_dW = np.array([[[[1, 2],
                                  [3, 4]]]])

        assert dX.shape == (1, 1, 1, 1)
        assert self.upconv_layer._dW.shape == (1, 1, 2, 2)
        assert self.upconv_layer._db.shape == (1,)
        assert np.array_equal(self.upconv_layer._dW, expected_dW)
        assert np.array_equal(self.upconv_layer._db, np.array([10]))
        assert np.array_equal(dX, expected_dX)


    def test_backward_erroneous(self):
        A = np.zeros((1, 1, 256, 64))

        d_out = np.full((1, 1, 512, 128), np.nan)

        self.upconv_layer.forward(A)

        with pytest.raises(ValueError):
            self.upconv_layer.backward(d_out)