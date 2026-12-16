import numpy as np
from layers import conv
import pytest

class TestConv:

    def setup_method(self):
        self.conv_layer = conv(C_in=1, C_out=1, f=3, pad='same', stride=1)
        self.conv_layer._W = np.array([[[[1, 1, 1],
                                        [1, 1, 1],
                                        [1, 1, 1]]]])
        
        self.conv_layer._b = np.array([0])




    def test_forward_normal(self):
        A = np.array([[[[1, 2, 3, 4],
                        [5, 6, 7, 8],
                        [9, 10, 11, 12],
                        [13, 14, 15, 16]]]])

        out = self.conv_layer.forward(A)

        expected = np.array([[[[14, 24, 30, 22],
                    [33, 54, 63, 45],
                    [57, 90, 99, 69],
                    [46, 72, 78, 54]]]]) 

        assert out.shape == (1, 1, 4, 4)
        assert np.array_equal(out, expected)

    def test_forward_boundary(self):
            A = np.array([[[[1, 2, 3],
                            [4, 5, 6],
                            [7, 8, 9]]]])

            out = self.conv_layer.forward(A)

            expected = np.array([[[[12, 21, 16],
                                    [27, 45, 33],
                                    [24, 39, 28]]]])
    
            assert out.shape == (1, 1, 3, 3)
            assert np.array_equal(out, expected) 

    def test_forward_erroneous(self):
        A = np.zeros((1, 2, 512, 128)) 

        with pytest.raises(ValueError):
            self.conv_layer.forward(A)


    def test_backward_normal(self):
        A = np.array([[[[1, 2, 3],
                        [4, 5, 6],
                        [7, 8, 9]]]])


        d_out = np.array([[[[1, 1, 1],
                            [1, 1, 1],
                            [1, 1, 1]]]])


        out = self.conv_layer.forward(A)
        dX = self.conv_layer.backward(d_out)

        dW_expect = np.array([[[[12, 21, 16],
                                [27, 45, 33],
                                [24, 39, 28]]]])

        dX_expect = np.array([[[[4, 6, 4],
                                [6, 9, 6],
                                [4, 6, 4]]]])

        assert self.conv_layer._db == 9
        assert self.conv_layer._dW.shape == self.conv_layer._W.shape
        assert dX.shape == A.shape
        assert np.array_equal(self.conv_layer._dW, dW_expect)
        assert np.array_equal(dX, dX_expect)


    def test_backward_boundary(self):
        self.conv_layer = conv(C_in=1, C_out=1, f=1, pad='no', stride=1)
        self.conv_layer._W = np.array([[[[2]]]])
        self.conv_layer._b = np.array([0])


        A = np.array([[[[1, 2],
                        [3, 4]]]])

        d_out = np.array([[[[1, 2],
                            [3, 4]]]])

        out = self.conv_layer.forward(A)
        dX = self.conv_layer.backward(d_out)

        dW_expect = np.array([[[[30]]]])
        db_expect = 10
        dX_expect = np.array([[[[2, 4],
                                [6, 8]]]])


        assert self.conv_layer._db == db_expect
        assert self.conv_layer._dW.shape == self.conv_layer._W.shape
        assert dX.shape == A.shape
        assert np.array_equal(self.conv_layer._dW, dW_expect)
        assert np.array_equal(dX, dX_expect)



    def test_backward_erroneous(self):
        A = np.array([[[[1, 2, 3],
                        [4, 5, 6],
                        [7, 8, 9]]]])

        out = self.conv_layer.forward(A)
        d_out = np.full((1,1,3,3), np.nan)

        with pytest.raises(ValueError):
            self.conv_layer.backward(d_out)
        