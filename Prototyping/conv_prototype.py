import numpy as np

def dot(A,B):
    """
    INP:
    A - matrix
    B - matrix
    both same size keeping to 2d
    OUT:
    C - scalar value
    """

    C = 0
    for row in range(np.shape(A)[0]):
        for col in range(np.shape(A)[1]):
            C += A[row][col] * B[row][col]
            
    return C


def convolution(map, filter, stride):
    """
    INP:
    map - 2d array
    filter - 2d array
    stride - int of number of steps to move the filter
    OUT:
    conv_map - 2d array
    """

    map_size = np.shape(map)[0]
    filter_size = np.shape(filter)[0]

    out_size = np.floor((map_size - filter_size)/stride) + 1
    out = np.zeros((int(out_size), int(out_size)))

    for row in range(0,map_size-filter_size+1,stride):
        for col in range(0,map_size-filter_size+1,stride):
            window = map[row:row+filter_size, col:col+filter_size]
            out[row//stride][col//stride] = dot(window, filter)

    return out





map = np.array([[1, 2, 3, 4],
                [5, 6, 7, 8], 
                [9, 10, 11, 12], 
                [13, 14, 15, 16]])

filter = np.array([[1, 0],
                [1, 0]])


map2 = np.array([[1, 2, 3],
                [4, 5, 6],
                [7, 8, 9]])

filter2 = np.array([[1, 0],
                [1, 0]])

print(convolution(map2, filter2, 2))