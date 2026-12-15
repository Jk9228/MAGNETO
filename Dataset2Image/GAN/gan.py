'''GAN model builder and util functions

[1] Radford, Alec, Luke Metz, and Soumith Chintala.
"Unsupervised representation learning with deep convolutional
generative adversarial networks." arXiv preprint arXiv:1511.06434 (2015).
'''

import math
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from tensorflow.keras.layers import (
    Activation,
    BatchNormalization,
    Conv2D,
    Conv2DTranspose,
    Cropping2D,
    Dense,
    Flatten,
    Input,
    LeakyReLU,
    Reshape,
    concatenate,
)
from tensorflow.keras.models import Model


def _leaky_relu(x, slope=0.2):
    try:
        return LeakyReLU(negative_slope=slope)(x)
    except TypeError:
        return LeakyReLU(alpha=slope)(x)


def generator(inputs,
              image_size,
              activation='sigmoid',
              labels=None,
              codes=None):
    """Build a Generator Model

    Stack of BN-ReLU-Conv2DTranspose to generate fake images.
    Output activation is sigmoid instead of tanh in [1].
    """
    image_resize = math.ceil(image_size / 2)
    kernel_size = 5
    layer_filters = [256, 128, 64, 32, 1]

    if labels is not None:
        if codes is None:
            inputs = [inputs, labels]
        else:
            inputs = [inputs, labels] + codes
        x = concatenate(inputs, axis=1)
    elif codes is not None:
        inputs = [inputs, codes]
        x = concatenate(inputs, axis=1)
    else:
        x = inputs

    x = Dense(image_resize * image_resize * layer_filters[0])(x)
    x = Reshape((image_resize, image_resize, layer_filters[0]))(x)

    for filters in layer_filters:
        # First layer (256 > 128) uses strides=2 (5x5 -> 10x10), remaining use strides=1
        if filters > layer_filters[-4]:
            strides = 2
        else:
            strides = 1
        x = BatchNormalization()(x)
        x = Activation('relu')(x)
        x = Conv2DTranspose(
            filters=filters,
            kernel_size=kernel_size,
            strides=strides,
            padding='same',
        )(x)

    if image_resize * 2 > image_size:
        diff = image_resize * 2 - image_size
        x = Cropping2D(cropping=((0, diff), (0, diff)))(x)

    if activation is not None:
        x = Activation(activation)(x)

    return Model(inputs, x, name='generator')


def discriminator(inputs,
                  activation='sigmoid',
                  num_labels=None,
                  num_codes=None):
    """Build a Discriminator Model

    Stack of LeakyReLU-Conv2D to discriminate real from fake.
    """
    kernel_size = 5
    layer_filters = [32, 64, 128, 256]

    x = inputs
    for filters in layer_filters:
        if filters == layer_filters[-1]:
            strides = 1
        else:
            strides = 2
        x = _leaky_relu(x, slope=0.2)
        x = Conv2D(
            filters=filters,
            kernel_size=kernel_size,
            strides=strides,
            padding='same',
        )(x)

    x = Flatten()(x)
    outputs = Dense(1)(x)
    if activation is not None:
        outputs = Activation(activation, name='real_prob')(outputs)

    if num_labels:
        layer = Dense(layer_filters[-2])(x)
        labels = Dense(num_labels)(layer)
        labels = Activation('softmax', name='label')(labels)
        if num_codes is None:
            outputs = [outputs, labels]
        else:
            code1 = Dense(1)(layer)
            code1 = Activation('sigmoid', name='code1')(code1)
            code2 = Dense(1)(layer)
            code2 = Activation('sigmoid', name='code2')(code2)
            outputs = [outputs, labels, code1, code2]
    elif num_codes is not None:
        z0_recon = Dense(num_codes)(x)
        z0_recon = Activation('tanh', name='z0')(z0_recon)
        outputs = [outputs, z0_recon]

    return Model(inputs, outputs, name='discriminator')


def train(models, x_train, params):
    """Train the standard (unconditional) Discriminator and Adversarial Networks."""
    generator_model, discriminator_model, adversarial_model = models
    batch_size, latent_size, train_steps, model_name = params
    save_interval = 500
    noise_input = np.random.uniform(-1.0, 1.0, size=[16, latent_size])
    train_size = x_train.shape[0]

    for i in range(train_steps):
        rand_indexes = np.random.randint(0, train_size, size=batch_size)
        real_images = x_train[rand_indexes]
        noise = np.random.uniform(-1.0, 1.0, size=[batch_size, latent_size])
        fake_images = generator_model.predict(noise, verbose=0)
        x = np.concatenate((real_images, fake_images))
        y = np.ones([2 * batch_size, 1])
        y[batch_size:, :] = 0.0

        discriminator_model.trainable = True
        d_metrics = discriminator_model.train_on_batch(x, y)
        d_vals = [float(v) for v in np.atleast_1d(d_metrics)]
        log = f"{i}: [discriminator metrics: {d_vals}]"

        noise = np.random.uniform(-1.0, 1.0, size=[batch_size, latent_size])
        y = np.ones([batch_size, 1])
        discriminator_model.trainable = False
        a_metrics = adversarial_model.train_on_batch(noise, y)
        a_vals = [float(v) for v in np.atleast_1d(a_metrics)]
        log = f"{log} [adversarial metrics: {a_vals}]"
        print(log)

        if (i + 1) % save_interval == 0:
            plot_images(
                generator_model,
                noise_input=noise_input,
                show=False,
                step=(i + 1),
                model_name=model_name,
            )

    generator_model.save(model_name + ".h5")


def plot_images(generator_model,
                noise_input,
                noise_label=None,
                noise_codes=None,
                show=False,
                step=0,
                model_name="gan"):
    """Generate fake images and save them in a square grid."""
    os.makedirs(model_name, exist_ok=True)
    filename = os.path.join(model_name, "%05d.png" % step)
    rows = int(math.sqrt(noise_input.shape[0]))
    model_inputs = noise_input
    if noise_label is not None:
        model_inputs = [noise_input, noise_label]
        if noise_codes is not None:
            model_inputs += noise_codes

    images = generator_model.predict(model_inputs, verbose=0)
    plt.figure(figsize=(2.2, 2.2))
    num_images = images.shape[0]
    image_size = images.shape[1]
    for i in range(num_images):
        plt.subplot(rows, rows, i + 1)
        image = np.reshape(images[i], [image_size, image_size])
        plt.imshow(image, cmap='gray')
        plt.axis('off')
    plt.savefig(filename)
    plt.close('all')


def test_generator(generator_model):
    noise_input = np.random.uniform(-1.0, 1.0, size=[16, 100])
    plot_images(
        generator_model,
        noise_input=noise_input,
        show=False,
        model_name="test_outputs",
    )
