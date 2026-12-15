import numpy as np

def max(A):
    """
    takes the max value within a 2d array for a single step of max pooling
    INP:
    A = matrix
    OUT:
    out = scalar value
    """

    out = A[0][0]
    for row in range(np.shape(A)[0]):
        for col in range(np.shape(A)[1]):
            if A[row][col] > out:
                out = A[row][col]
    return out



def maxpool(map, window_size, stride):
    """
    assuming a 2x2 window with a stride of 1 
    INP:
    map = matrix
    stride = int of number of steps to move the window
    window_size = int of the size of the window
    OUT:
    out = scalar value
    """

    map_size = np.shape(map)[0]
    out_size = np.floor((map_size - window_size)/stride) + 1
    out = np.zeros((int(out_size), int(out_size)))


    for row in range(0, map_size - window_size + 1, stride):
        for col in range(0, map_size - window_size + 1, stride):
            window = map[row:row+window_size, col:col+window_size]
            out_row = row // stride
            out_col = col // stride
            out[out_row][out_col] = max(window)
    return out


A = np.array([[1, 2, 3, 4],
              [5, 6, 7, 8],
                [9, 10, 11, 12],
                [13, 14, 15, 16]])

B = np.array([[1, 2, 3],
              [4, 5, 6],
              [7, 8, 9]])



print(maxpool(A, 2, 2))