import numpy as np
from layers import ReLU
import pytest



class TestReLU:
    def setup_method(self):
        self.relu_layer = ReLU()


    def test_forward_normal(self):
        A = np.array([[[[-5, -2, 10],
                        [0, 5, -6],
                        [12, -20, 15]]]])

        out = self.relu_layer.forward(A)

        expected = np.array([[[[0, 0, 10],
                                [0, 5, 0],
                                [12, 0, 15]]]])

        assert out.shape == (1, 1, 3, 3)
        assert np.array_equal(out, expected)




    def test_forward_boundary(self):
        A = np.array([[[[0, 0, 0],
                        [0, 0, 0],
                        [0, 0, 0]]]])

        out = self.relu_layer.forward(A)

        expected = np.array([[[[0, 0, 0],
                                [0, 0, 0],
                                [0, 0, 0]]]])

        assert out.shape == (1, 1, 3, 3)
        assert np.array_equal(out, expected)



    def test_forward_erroneous(self):
        A = np.full((1, 1, 512, 128), np.nan)

        with pytest.raises(ValueError):
            self.relu_layer.forward(A)