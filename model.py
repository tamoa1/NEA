import numpy as np
import layers


class conv_block:
    def __init__(self, C_in, C_out,f=3, stride=1, pad="same"):
        self.conv1 = layers.conv(C_in, C_out, f, pad, stride)
        self.relu1 = layers.ReLU()
        self.conv2 = layers.conv(C_out, C_out, f, pad, stride)
        self.relu2 = layers.ReLU()

    def forward(self, X):
        X = self.conv1.forward(X)
        X = self.relu1.forward(X)
        X = self.conv2.forward(X)
        X = self.relu2.forward(X)
        return X

    def backward(self, d_out):
        d_out = self.relu2.backward(d_out)
        d_out = self.conv2.backward(d_out)
        d_out = self.relu1.backward(d_out)
        d_out = self.conv1.backward(d_out)
        return d_out




class unet:
    def __init__(self):
        #contracting path
        self.conv1 = conv_block(1, 16, f=3, stride=1, pad="same")
        self.maxpool1 = layers.maxpool()

        self.conv2 = conv_block(16, 32, f=3, stride=1, pad="same")
        self.maxpool2 = layers.maxpool()

        self.conv3 = conv_block(32, 64, f=3, stride=1, pad="same")
        self.maxpool3 = layers.maxpool()

        self.conv4 = conv_block(64, 128, f=3, stride=1, pad="same")
        self.maxpool4 = layers.maxpool()


        #bottleneck
        self.conv5 = conv_block(128, 256, f=3, stride=1, pad="same")
        self.upconv1 = layers.upconv(256, 128, f=2, stride=2)


        #expanding path

        self.conv6 = conv_block(256, 128, f=3, stride=1, pad="same")
        self.upconv2 = layers.upconv(128, 64, f=2, stride=2)

        self.conv7 = conv_block(128, 64, f=3, stride=1, pad="same")
        self.upconv3 = layers.upconv(64, 32, f=2, stride=2)

        self.conv8 = conv_block(64, 32, f=3, stride=1, pad="same")
        self.upconv4 = layers.upconv(32, 16, f=2, stride=2)

        self.conv9 = conv_block(32, 16, f=3, stride=1, pad="same")

        #final 1x1 conv and sigmoid 
        self.conv1x1 = layers.conv(16, 1, f=1, stride=1, pad="none")
        self.sigmoid = layers.sigmoid()


    def get_param_layers(self):
        """
        OUT:
            list of every layer that has trainable parameters
        """
        
        param_layers = []
        blocks = [self.conv1, self.conv2, self.conv3, self.conv4, self.conv5,
                  self.conv6, self.conv7, self.conv8, self.conv9]               # all conv blocks have conv layers with trainable parameters

        for block in blocks:
            param_layers += [block.conv1, block.conv2]                             #adding every conv layer from the block

        param_layers += [self.upconv1, self.upconv2, self.upconv3, self.upconv4, self.conv1x1]      #adding all the up convs and final 1x1 conv
        return param_layers



    def forward(self, X):
        #contracting path
        c1 = self.conv1.forward(X)
        m1 = self.maxpool1.forward(c1)

        c2 = self.conv2.forward(m1)
        m2 = self.maxpool2.forward(c2)

        c3 = self.conv3.forward(m2)
        m3 = self.maxpool3.forward(c3)

        c4 = self.conv4.forward(m3)
        m4 = self.maxpool4.forward(c4)



        #bottleneck
        c5 = self.conv5.forward(m4)
        u1 = self.upconv1.forward(c5)



        #expanding path
        u1 = np.concatenate([u1, c4], axis=1)
        c6 = self.conv6.forward(u1)
        u2 = self.upconv2.forward(c6)

        u2 = np.concatenate([u2, c3], axis=1)
        c7 = self.conv7.forward(u2)
        u3 = self.upconv3.forward(c7)

        u3 = np.concatenate([u3, c2], axis=1)
        c8 = self.conv8.forward(u3)
        u4 = self.upconv4.forward(c8)

        u4 = np.concatenate([u4, c1], axis=1)
        c9 = self.conv9.forward(u4)


        #final 1x1 conv and sigmoid
        out = self.conv1x1.forward(c9)
        out = self.sigmoid.forward(out)

        return out

    def backward(self, d_out):
        d = self.sigmoid.backward(d_out)
        dc9 = self.conv1x1.backward(d)

        #expanding path
        ds4 = self.conv9.backward(dc9)
        du4, dc1 = np.split(ds4, [16], axis=1)

        dc8 = self.upconv4.backward(du4)
        ds3 = self.conv8.backward(dc8)
        du3, dc2 = np.split(ds3, [32], axis=1)

        dc7 = self.upconv3.backward(du3)
        ds2 = self.conv7.backward(dc7)
        du2, dc3 = np.split(ds2, [64], axis=1)

        dc6 = self.upconv2.backward(du2)
        ds1 = self.conv6.backward(dc6)
        du1, dc4 = np.split(ds1, [128], axis=1)

        dc5 = self.upconv1.backward(du1)

        #bottleneck
        dm4 = self.conv5.backward(dc5)
        
        #contracting path
        dc4 = self.maxpool4.backward(dm4)
        dm3 = self.conv4.backward(dc4)

        dc3 = self.maxpool3.backward(dm3)
        dm2 = self.conv3.backward(dc3)

        dc2 = self.maxpool2.backward(dm2)
        dm1 = self.conv2.backward(dc2)

        dc1 = self.maxpool1.backward(dm1)
        dX = self.conv1.backward(dc1)

        return dX






class unet_small:
    def __init__(self):
        #contracting path
        self.conv1 = conv_block(1, 16, f=3, stride=1, pad="same")
        self.maxpool1 = layers.maxpool()

        self.conv2 = conv_block(16, 32, f=3, stride=1, pad="same")
        self.maxpool2 = layers.maxpool()



        #bottleneck
        self.conv3 = conv_block(32, 64, f=3, stride=1, pad="same")
        self.upconv1 = layers.upconv(64, 32, f=2, stride=2)


        #expanding path

        self.conv4 = conv_block(64, 32, f=3, stride=1, pad="same")
        self.upconv2 = layers.upconv(32, 16, f=2, stride=2)

        self.conv5 = conv_block(32, 8, f=3, stride=1, pad="same")

        #final 1x1 conv and sigmoid 
        self.conv1x1 = layers.conv(8, 1, f=1, stride=1, pad="none")
        self.sigmoid = layers.sigmoid()


    def get_param_layers(self):
        """
        OUT:
            list of every layer that has trainable parameters
        """
        
        param_layers = []
        blocks = [self.conv1, self.conv2, self.conv3, self.conv4, self.conv5]               # all conv blocks have conv layers with trainable parameters

        for block in blocks:
            param_layers += [block.conv1, block.conv2]                             #adding every conv layer from the block

        param_layers += [self.upconv1, self.upconv2, self.conv1x1]      #adding all the up convs and final 1x1 conv
        return param_layers



    def forward(self, X):
        #contracting path
        c1 = self.conv1.forward(X)
        m1 = self.maxpool1.forward(c1)

        c2 = self.conv2.forward(m1)
        m2 = self.maxpool2.forward(c2)



        #bottleneck
        c3 = self.conv3.forward(m2)
        s1 = self.upconv1.forward(c3)



        #expanding path
        u1 = np.concatenate([s1, c2], axis=1)
        c4 = self.conv4.forward(u1)
        s2 = self.upconv2.forward(c4)


        u2 = np.concatenate([s2, c1], axis=1)
        c5 = self.conv5.forward(u2)


        #final 1x1 conv and sigmoid
        out = self.conv1x1.forward(c5)
        out = self.sigmoid.forward(out)

        return out

    def backward(self, d_out):
        d = self.sigmoid.backward(d_out)
        dc5 = self.conv1x1.backward(d)

        #expanding path
        du2 = self.conv5.backward(dc5)
        ds2, dc1_skip = np.split(du2, [16], axis=1)         

        dc4 = self.upconv2.backward(ds2)
        du1 = self.conv4.backward(dc4)
        ds1, dc2_skip = np.split(du1, [32], axis=1)         

        dc3 = self.upconv1.backward(ds1)

        #bottleneck
        dm2 = self.conv3.backward(dc3)

        #contracting path
        dc2 = self.maxpool2.backward(dm2) + dc2_skip
        dm1 = self.conv2.backward(dc2)

        dc1 = self.maxpool1.backward(dm1) + dc1_skip
        dX = self.conv1.backward(dc1)

        return dX






def save_weights(unet, file_path):
    """
    INP:
        unet: model
        file_path: path to save the weights
    """
    param_layers = unet.get_param_layers()
    weights = {}
    
    for i, layer in enumerate(param_layers):
        weights[f'layer_{i}_W'] = layer._W
        weights[f'layer_{i}_b'] = layer._b
    np.savez(file_path, **weights)


def load_weights(unet, file_path):
    """
    INP:
        unet: model
        file_path: path to load the weights from
    """
    param_layers = unet.get_param_layers()
    weights = np.load(file_path)
    
    for i, layer in enumerate(param_layers):
        layer._W = weights[f'layer_{i}_W']
        layer._b = weights[f'layer_{i}_b']
    weights.close()
    