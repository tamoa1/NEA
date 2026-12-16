import numpy as np
from abc import ABC, abstractmethod


class layer(ABC):
    @abstractmethod
    def forward(self, X):
        """
        INP:
        X = input tensor of feature maps, shape (b, C_in, H, W)
        """


        
    @abstractmethod
    def backward(self, d_out):
        """
        INP:
        d_out = gradient of the loss coming from the next layer with shape (b, C_out, H_out, W_out)
        """



class weighted_layer(layer):
    def __init__(self):
        """
                cached_output: the output of the layer after forward pass
                W: weights with shape (C_in, C_out, F_h, F_w)
                b: biases with shape (C_out,)
                dW: gradients of weights with shape (C_in, C_out, F_h, F_w)
                db: gradients of biases with shape (C_out,)
                """
        
        self._cached_input = None
        self._W = None
        self._b = None
        self._dW = None
        self._db  = None


    @abstractmethod
    def forward(self, X):
        """
        INP:
        X = input tensor of feature maps, shape (b, C_in, H, W)
        """


        
    @abstractmethod
    def backward(self, d_out):
        """
        INP:
        d_out = gradient of the loss coming from the next layer with shape (b, C_out, H_out, W_out)
        """



class conv(weighted_layer):
    def __init__(self, C_in, C_out, f, pad, stride = 1):
        """
        INP:
        C_in = number of input channels
        C_out = number of output channels and number of filters
        f = filter size                                                 #only going to use square filters so no need to define f_H and f_W
        pad = padding either "same" or "no"                             #only use same padding except for final 1x1 conv uses no padding
        stride = 1                                                      #only going to use stride of 1 
        """

        super().__init__()


        fan_in = C_in * f * f
        self._W = np.random.normal(0, np.sqrt(2 / fan_in), (C_out, C_in, f, f))
        self._b = np.zeros((C_out,))

        self._dW = np.zeros_like(self._W)
        self._db = np.zeros_like(self._b)

        
        if pad == "same":
            self._pad = (f - 1) // 2
        else:
            self._pad = 0

        
        self._stride = stride


    def forward(self, X):
        """
        INP:
        X = input tensor of feature maps with shape (b, C_in, H, W)
        OUT:
        Y = output tensor of feature maps after convolutionw with hape (b, C_out, H_out, W_out)
        """

        #input validation
        if X.shape[1] != self._W.shape[1]:  #if number of in channels does not match specified configuration
            raise ValueError(f"input channels {X.shape[1]} were not expected. expected: {self._W.shape[1]}")



        X_pad = np.pad(X, ((0, 0), (0, 0), (self._pad, self._pad), (self._pad, self._pad)), mode='constant', constant_values=0)

        B = X_pad.shape[0]
        C_in = X_pad.shape[1]
        H_pad = X_pad.shape[2]
        W_pad = X_pad.shape[3]

        C_out = self._W.shape[0]
        f_H = self._W.shape[2]
        f_W = self._W.shape[3]

        H_out = (H_pad - f_H) // self._stride + 1
        W_out = (W_pad - f_W) // self._stride + 1
        Y = np.zeros((B, C_out, H_out, W_out))

        for b in range(B):
            for c_out in range(C_out):
                for h in range(H_out):
                    for w in range(W_out):
                        h_start = h * self._stride
                        h_end = h_start + f_H
                        w_start = w * self._stride
                        w_end = w_start + f_W

                        window = X_pad[b, :, h_start:h_end, w_start:w_end]

                        Y[b, c_out, h, w] = np.sum(window * self._W[c_out]) + self._b[c_out]

        self._cached_input = X_pad
        return Y


    def backward(self, d_out):
        """
        INP:
            d_out = tensor of gradient of loss due to this layers output with shape (b, C_out, H_out, W_out)
        OUT:
            dX = tensor gradient of loss due to previous layers output with shape (b, C_in, H, W)
            also updates self._dW and self._db gradients
        """

        if np.isnan(d_out).any():
            raise ValueError("input contains undefined values")

        
        X_pad = self._cached_input

        B = X_pad.shape[0]
        C_in = X_pad.shape[1]
        H_pad = X_pad.shape[2]
        W_pad = X_pad.shape[3]

        C_out = self._W.shape[0]
        f = self._W.shape[2]

        H_out = d_out.shape[2]
        W_out = d_out.shape[3]

        dX_pad = np.zeros_like(X_pad)

        for b in range(B):
            for c_out in range(C_out):
                for h in range(H_out):
                    for w in range(W_out):
                        h_start = h * self._stride
                        h_end = h_start + f
                        w_start = w * self._stride
                        w_end = w_start + f

                        value = d_out[b, c_out, h, w]
                        window = X_pad[b, :, h_start:h_end, w_start:w_end]

                        self._dW[c_out] += value * window
                        self._db[c_out] += value

                        dX_pad[b, :, h_start:h_end, w_start: w_end] += value * self._W[c_out]

        padding = self._pad
        dX = dX_pad[:, :, padding:H_pad - padding, padding:W_pad - padding]
        return dX



class maxpool(layer):
    def __init__(self, pool_size = 2, stride = 2):
        """
        INP:
        pool_size = pool size
        stride = stride size
        """

        self._p = pool_size
        self._stride = stride

    def forward(self, X):
        """
        INP:
        X = input tensor of feature maps with shape (b, C_in, H, W)
        OUT:
        Y = output tensor of feature maps with shape (b, C_in, H_out, W_out)
        """

        b = X.shape[0]
        C_in = X.shape[1]
        H = X.shape[2]
        W = X.shape[3]

        if H % 2 != 0 or W % 2 != 0:
            raise ValueError(f"input dimensions {H} x {W} arent divisible by 2")
        else:
            H_out = H // 2
            W_out = W // 2

        Y = np.zeros((b, C_in, H_out, W_out))

        for h in range(H_out):
            for w in range(W_out):
                h_start = h * self._stride
                h_end = h_start + self._p
                w_start = w * self._stride
                w_end = w_start + self._p

                window = X[:, :, h_start:h_end, w_start:w_end]
                Y[:, :, h, w] = np.max(window, axis=(2, 3))

        self._cached_input = X
        return Y


    def backward(self, d_out):
        """
        INP:
            d_out = gradients of loss with respect to the outputs of this layer with shape (b, C_in, H_out, W_out)
        OUT:
            dX = gradients of loss with respect to the outputs of the previous layer with shape (b, C_in, H, W)
        """

        if np.isnan(d_out).any():
            raise ValueError("input contains undefined values")

        
        X = self._cached_input

        B = d_out.shape[0]
        C_in = d_out.shape[1]
        H_out = d_out.shape[2]
        W_out = d_out.shape[3]

        dX = np.zeros_like(X)

        for b in range(B):
            for c in range(C_in):
                for h in range(H_out):
                    for w in range(W_out):
                        h_start = h * self._stride
                        w_start = w * self._stride

                        local_max = 0       #no negatives because max pool comes after ReLU
                        max_h = h_start
                        max_w = w_start

                        for p_h in range(self._p):
                            for p_w in range(self._p):
                                value = X[b, c, h_start + p_h, w_start + p_w]
                                if  value > local_max:
                                    local_max = value
                                    max_h = h_start + p_h
                                    max_w = w_start + p_w


                        dX[b,c, max_h, max_w] += d_out[b, c, h, w]


        return dX

                            

class ReLU(layer):
    def forward(self, X):
        """
        INP:
        X = input tensor of feature maps with shape (b, C_in, H, W)
        OUT:
        Y = output tensor of feature maps with shape (b, C_in, H, W)
        """

        if np.isnan(X).any():
            raise ValueError("input contains undefined values")

    
        self._cached_input = X
        return np.maximum(0, X)



    def backward(self, d_out):
        """
        INP:
            d_out = tensor of the gradients with respect to the outputs of this layer with shape (b, C_in, H, W)

        OUT:
            dX = tensor of the gradients with respect to the outputs of the previous layer with shape (b, C_in, H, W)
        """

        if np.isnan(d_out).any():
            raise ValueError("input contains undefined values")

        X = self._cached_input
        dX = np.zeros_like(X)

        B = X.shape[0]
        C_in = X.shape[1]
        H = X.shape[2]
        W = X.shape[3]

        for b in range(B):
            for c in range(C_in):
                for h in range(H):
                    for w in range(W):
                        if X[b, c, h, w] > 0:
                            dX[b, c, h, w] = d_out[b, c, h, w]


        return dX



class upconv(weighted_layer):
    def __init__(self, C_in, C_out, f = 2, stride = 2):
        """
        INP:
        C_in = number of input channels
        C_out = number of output channels and number of filters
        f = filter size = 2                                             #only using 2x2 filters                                                 
        stride = 2                                                      
        """

        super().__init__()

        fan_in = C_in *f * f
        self._W = np.random.normal(0, np.sqrt(2 / fan_in), (C_out, C_in, f, f))
        self._b = np.zeros((C_out,))

        self._dW = np.zeros_like(self._W)
        self._db = np.zeros_like(self._b)

    def forward(self, X):
        """
        INP:
            X = input tensor of feature maps with shape (b, C_in, H, W)
        OUT:
            Y = output tensor of feature maps with hape (b, C_out, H_out, W_out)
        """

        if np.isnan(X).any():
            raise ValueError("input contains undefined values")

        B = X.shape[0]
        C_in = X.shape[1]
        H = X.shape[2]
        W = X.shape[3]

        C_out = self._W.shape[0]
        f = self._W.shape[3]

        H_out = H * 2
        W_out = W * 2

        Y = np.zeros((B, C_out, H_out, W_out))

        for b in range(B):
            for c_out in range(C_out):      #looping through every filter, doing every batch separately   
                    for h in range(H):
                        for w in range(W):              #looping through input values 
                            value = X[b, :, h, w]
                            new_window = (value[:, None, None] * self._W[c_out]).sum(axis = 0)
                            h_start = h * 2
                            w_start = w * 2
                            Y[b, c_out, h_start: h_start + 2, w_start: w_start + 2] += new_window
                    Y[b, c_out] += self._b[c_out]
        self._cached_input = X
        return Y

    def backward(self, d_out):
        """
        INP:
            d_out = gradient of the loss with respect to the output of the layer with shape (b, C_out, H_out, W_out)
        OUT:
            dX = gradient of the loss with respect to the input of the layer with shape (b, C_in, H, W)
        """

        if np.isnan(d_out).any():
            raise ValueError("input contains undefined values")
    
        X = self._cached_input
        B = X.shape[0]
        C_in = X.shape[1]
        H = X.shape[2]
        W = X.shape[3]

        C_out = self._W.shape[0]
        f = self._W.shape[3]

        H_out = H * 2
        W_out = W * 2

        dX = np.zeros_like(X)

        for b in range(B):
            for c_out in range(C_out):
                for h in range(H):
                    for w in range(W):
                        h_start = h * 2
                        w_start = w * 2
                        window = d_out[b, c_out, h_start: h_start + 2, w_start: w_start + 2]

                        dX[b, :, h, w] += (window * self._W[c_out]).sum(axis=(1, 2))
                        self._dW[c_out] += (window * X[b, :, h, w][:, None, None])
                        self._db[c_out] += window.sum()

        return dX


class sigmoid(layer):
    def forward(self, X):
        """
        INP:
            X = input to the layer with shape (B, C_in, H, W)
        OUT:
            Y = output of the sigmoid 
        """
        self._cached_input = X
        Y = 1 / (1 + np.exp(-X))
        return Y

    def backward(self, d_out):
        """
        INP:
            d_out = gradient of the loss with respect to the output of this layer
        OUT:
            dX = gradient of the loss with respect to the input of this layer
        """
        X = self._cached_input
        Y = 1 / (1 + np.exp(-X))
        dX = d_out * Y * (1 - Y)
        
        return dX