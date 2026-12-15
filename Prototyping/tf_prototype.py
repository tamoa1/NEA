import numpy as np
import tensorflow as tf

class block:
    def __init__(self, n_filters):
        self.conv1 = tf.keras.layers.Conv2D(filters=n_filters, kernel_size=(3, 3), activation='relu', padding='same', kernel_initializer='he_normal')
        self.conv2 = tf.keras.layers.Conv2D(filters=n_filters, kernel_size=(3, 3), activation='relu', padding='same', kernel_initializer='he_normal')

    def forward(self, x):
        x = self.conv1(x)
        x = self.conv2(x)
        return x

    def backward(self, grad):
        grad = self.conv2.backward(grad)
        grad = self.conv1.backward(grad)
        return grad



class unet:
    def __init__(self):
        input_layer = tf.keras.layers.Input(shape=(512, 128, 1))

        #contracing path
        c1 = block(16).forward(input_layer)
        m1 = tf.keras.layers.MaxPooling2D(pool_size=(2, 2), strides=(2, 2))(c1)

        c2 = block(32).forward(m1)
        m2 = tf.keras.layers.MaxPooling2D(pool_size=(2, 2), strides=(2, 2))(c2)

        c3 = block(64).forward(m2)
        m3 = tf.keras.layers.MaxPooling2D(pool_size=(2, 2), strides=(2, 2))(c3)

        c4 = block(128).forward(m3)
        m4 = tf.keras.layers.MaxPooling2D(pool_size=(2, 2), strides=(2, 2))(c4)

        #bottleneck
        c5 = block(256).forward(m4)

        #expanding path
        u6 = tf.keras.layers.Conv2DTranspose(filters=128, kernel_size=(2, 2), strides=(2, 2), kernel_initializer='he_normal')(c5)
        s6 = tf.keras.layers.concatenate([u6, c4])
        c6 = block(128).forward(s6)

        u7 = tf.keras.layers.Conv2DTranspose(filters=64, kernel_size=(2, 2), strides=(2, 2), kernel_initializer='he_normal')(c6)
        s7 = tf.keras.layers.concatenate([u7, c3])
        c7 = block(64).forward(s7)

        u8 = tf.keras.layers.Conv2DTranspose(filters=32, kernel_size=(2, 2), strides=(2, 2), kernel_initializer='he_normal')(c7)
        s8 = tf.keras.layers.concatenate([u8, c2])
        c8 = block(32).forward(s8)

        u9 = tf.keras.layers.Conv2DTranspose(filters=16, kernel_size=(2, 2), strides=(2, 2), kernel_initializer='he_normal')(c8)
        s9 = tf.keras.layers.concatenate([u9, c1])
        c9 = block(16).forward(s9)

        output_layer = tf.keras.layers.Conv2D(filters=1, kernel_size=(1, 1), activation='sigmoid', kernel_initializer='he_normal')(c9)

        self.model = tf.keras.models.Model(inputs=input_layer, outputs=output_layer)


    def forward(self, x):
        return self.model(x)

    def compile(self, optimizer, loss):
        self.model.compile(optimizer=optimizer, loss=loss)

    def summary(self):
       return self.model.summary()



model = unet()
model.summary()


            
