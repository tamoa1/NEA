from turtle import done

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

        self._cached_input = X_pad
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

        windows = np.lib.stride_tricks.sliding_window_view(X_pad, (f_H, f_W), axis=(2, 3))   #shape (b, C_in, H_out, W_out, f_H, f_W)
        Y = np.einsum('bihwkl,oikl->bohw', windows, self._W, optimize=True) + self._b[:, np.newaxis, np.newaxis]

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

        windows = np.lib.stride_tricks.sliding_window_view(X_pad, (f, f), axis=(2, 3))   #shape (b, C_in, H_out, W_out, f, f)

        self._dW += np.einsum('bohw,bihwkl->oikl', d_out, windows, optimize=True)
        self._db += d_out.sum(axis=(0, 2, 3))


        for k in range(f):
            for l in range(f):
                dX_pad[:, :, k:k + H_out, l:l + W_out] += np.einsum('bohw,oi->bihw', d_out, self._W[:, :, k, l], optimize=True)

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

        self._cached_input = X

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

        windows = np.lib.stride_tricks.sliding_window_view(X, (self._p, self._p), axis=(2, 3))[:, :, ::self._stride, ::self._stride]
        Y = np.max(windows, axis=(4, 5))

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


        windows = np.lib.stride_tricks.sliding_window_view(X, (self._p, self._p), axis=(2, 3))[:, :, ::self._stride, ::self._stride]
        window_max = windows.max(axis=(4, 5))
        done = np.zeros(window_max.shape, dtype=bool)   


        for k in range(self._p):
            for l in range(self._p):
                is_max = (windows[:, :, :, :, k, l] == window_max) & ~done
                dX[:, :, k::self._p, l::self._p] = d_out * is_max
                done |= is_max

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
        X = self._cached_input
        dX = np.zeros_like(X)

        if np.isnan(d_out).any():
            raise ValueError("input contains undefined values")

        dX[X > 0] = d_out[X > 0]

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

        self._cached_input = X
        B = X.shape[0]
        C_in = X.shape[1]
        H = X.shape[2]
        W = X.shape[3]

        C_out = self._W.shape[0]
        f = self._W.shape[3]

        H_out = H * 2
        W_out = W * 2

        Y = np.zeros((B, C_out, H_out, W_out))

        for k in range(2):
            for l in range(2):
                Y[:, :, k::2, l::2] += np.einsum('bihw,oi->bohw', X, self._W[:, :, k, l], optimize=True)



        Y += self._b[None, :, None, None]       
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

        for k in range(2):
            for l in range(2):
                self._dW[:, :, k, l] += np.einsum('bohw,bihw->oi', d_out[:, :, k::2, l::2], X, optimize=True)
                dX += np.einsum('bohw,oi->bihw', d_out[:, :, k::2, l::2], self._W[:, :, k, l], optimize=True)
        self._db += d_out.sum(axis=(0, 2, 3))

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