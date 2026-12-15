import numpy as np

def upconv(map, filter, stride):
    """
    INP:
    map - 2d array
    filter - 2d array
    stride - int of number of steps to move the filter in the output map
    OUT:
    out_map - 2d array
    """

    map_size = np.shape(map)[0]
    filter_size = np.shape(filter)[0]

    out_size = (map_size - 1) * stride + filter_size
    out_map = np.zeros((int(out_size), int(out_size)))         #initialising the output matrix 

    for row in range(map_size):
        for col in range(map_size):
            value = map[row][col]
            result = value * filter
            current_row = row * stride
            current_col = col * stride

            out_map[current_row:current_row + filter_size, current_col:current_col + filter_size] += result

    return out_map


B = np.array([[1, 2],
               [3, 4]])

filter = np.array([[0, 1],
                [0, 1]])


print(upconv(B, filter, 2))



