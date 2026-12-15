import numpy as np

def relu(map):
    """
    INP:
    map = matrix
    OUT:
    out = matrix
    """

    H = np.shape(map)[0]
    W = np.shape(map)[1]

    out = np.zeros(np.shape(map))     #initialising the output matrix as the same size as the input


    for row in range(H):
        for col in range(W): #looping through all values
            if map[row][col] < 0:
                out[row][col] = 0  #if negative set to 0
            else:
                out[row][col] = map[row][col] #else keep
    return out



A = np.array([[-1,2,-3],
                [4,-5,6],
                [-7,8,-9]])



B = np.array([[1, -2, 3, -4],
                [-5, 6, -7, 8],
                [9, -10, 11, -12],
                [-13, 14, -15, 16]])
print(relu(A))
print(relu(B))