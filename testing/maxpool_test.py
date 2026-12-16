import numpy as np
from layers import maxpool
import pytest

class TestMaxPool:

    def setup_method(self):
        self.maxpool_layer = maxpool(pool_size=2, stride=2)


    def test_forward_normal(self):
        A = np.array([[[[1, 2, 3, 4],
                        [5, 6, 7, 8],
                        [9, 10, 11, 12],
                        [13, 14, 15, 16]]]])

        out = self.maxpool_layer.forward(A)

        expected = np.array([[[[6, 8],
                               [14, 16]]]])

        assert out.shape == (1, 1, 2, 2)
        assert np.array_equal(out, expected)

    def test_forward_boundary(self):
        A = np.array([[[[1,2],
                        [3,4]]]])

        out = self.maxpool_layer.forward(A)

        expected = np.array([[[[4]]]])

        assert out.shape == (1, 1, 1, 1)
        assert np.array_equal(out, expected)



    def test_forward_erroneous(self):
        A = np.zeros((1, 1, 513, 128)) 

        with pytest.raises(ValueError):
            self.maxpool_layer.forward(A)




    def test_backward_normal(self):
        A = np.array([[[[1, 3, 2, 1],
                        [4, 2, 0, 5],
                        [7, 1, 3, 2],
                        [0, 6, 4, 8]]]])

        d_out = np.array([[[[1,2],
                            [3,4]]]])


        out = self.maxpool_layer.forward(A)
        dX = self.maxpool_layer.backward(d_out)

        dX_expected = np.array([[[[0, 0, 0, 0,],
                                    [1, 0, 0, 2],
                                    [3, 0, 0, 0],
                                    [0, 0, 0, 4]]]])

        assert dX.shape == dX_expected.shape
        assert np.array_equal(dX, dX_expected)


    def test_backward_boundary(self):
        A = np.zeros((1,1,2,2))
        d_out = np.array([[[[5]]]])

        out = self.maxpool_layer.forward(A)
        dX = self.maxpool_layer.backward(d_out)

        dX_expected = np.array([[[[5,0],
                                [0, 0]]]])

        
        assert dX.shape == dX_expected.shape
        assert np.array_equal(dX, dX_expected)


    def test_backward_erroneous(self):
        A = np.zeros((1,1,512,128))
        d_out = np.full((1,1,2,2), np.nan)

        out = self.maxpool_layer.forward(A)
                
        with pytest.raises(ValueError):
            self.maxpool_layer.backward(d_out)




    