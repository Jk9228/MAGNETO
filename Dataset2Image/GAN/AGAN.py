'''Trains ACGAN on encoded network-flow images using TensorFlow / Keras.

Adapted from Kyanji/MAGNETO for modern Python (3.10+) and TensorFlow 2.15+ / Keras 3.
'''

import argparse
import os
import pickle
import sys

import numpy as np
import tensorflow as tf
from tensorflow.keras.layers import Input
from tensorflow.keras.models import Model, load_model
from tensorflow.keras.optimizers import RMSprop
from tensorflow.keras.optimizers.schedules import InverseTimeDecay
from tensorflow.keras.utils import to_categorical

for _gpu in tf.config.list_physical_devices("GPU"):
    try:
        tf.config.experimental.set_memory_growth(_gpu, True)
    except RuntimeError:
        pass

CURRENT_DIR = os.path.dirname(os.path.abspath(__file__))
DATASET2IMAGE_DIR = os.path.dirname(CURRENT_DIR)
if CURRENT_DIR not in sys.path:
    sys.path.insert(0, CURRENT_DIR)
if DATASET2IMAGE_DIR not in sys.path:
    sys.path.insert(0, DATASET2IMAGE_DIR)

import gan
try:
    from Dataset2Image.lib.io_utils import find_file_flexible, safe_load_pickle
except ImportError:
    from lib.io_utils import find_file_flexible, safe_load_pickle


def _format_metrics(prefix, step, metrics):
    vals = [float(v) for v in np.atleast_1d(metrics)]
    if len(vals) >= 5:
        return (
            f"{step}: [{prefix} loss: {vals[0]:.6f}, srcloss: {vals[1]:.6f}, "
            f"lblloss: {vals[2]:.6f}, srcacc: {vals[3]:.6f}, lblacc: {vals[4]:.6f}]"
        )
    formatted = ", ".join(f"{v:.6f}" for v in vals)
    return f"{step}: [{prefix} metrics: {formatted}]"


def train(models, data, params):
    """Alternately train ACGAN discriminator and adversarial networks by batch."""
    generator, discriminator, adversarial = models
    x_train, y_train = data
    batch_size, latent_size, train_steps, num_labels, model_name, output_dir = params
    save_interval = max(1, min(500, train_steps))

    noise_input = np.random.uniform(-1.0, 1.0, size=[16, latent_size])
    noise_label = np.eye(num_labels)[np.arange(0, 16) % num_labels]
    train_size = x_train.shape[0]
    print(model_name, "Labels for generated images:", np.argmax(noise_label, axis=1))

    for i in range(train_steps):
        rand_indexes = np.random.randint(0, train_size, size=batch_size)
        real_images = x_train[rand_indexes]
        real_labels = y_train[rand_indexes]

        noise = np.random.uniform(-1.0, 1.0, size=[batch_size, latent_size])
        fake_labels = np.eye(num_labels)[np.random.choice(num_labels, batch_size)]
        fake_images = generator.predict([noise, fake_labels], verbose=0)

        x = np.concatenate((real_images, fake_images))
        labels = np.concatenate((real_labels, fake_labels))

        y = np.ones([2 * batch_size, 1], dtype=np.float32)
        y[batch_size:, :] = 0.0

        discriminator.trainable = True
        d_metrics = discriminator.train_on_batch(x, [y, labels])
        d_log = _format_metrics("disc", i, d_metrics)

        noise = np.random.uniform(-1.0, 1.0, size=[batch_size, latent_size])
        fake_labels = np.eye(num_labels)[np.random.choice(num_labels, batch_size)]
        y = np.ones([batch_size, 1], dtype=np.float32)

        discriminator.trainable = False
        a_metrics = adversarial.train_on_batch([noise, fake_labels], [y, fake_labels])
        a_log = _format_metrics("advr", i, a_metrics)
        if i % 50 == 0 or i == train_steps - 1:
            print(f"{d_log} {a_log}")

        if (i + 1) % save_interval == 0:
            gan.plot_images(
                generator,
                noise_input=noise_input,
                noise_label=noise_label,
                show=False,
                step=(i + 1),
                model_name=os.path.join(output_dir, model_name + "_samples"),
            )

    save_path = os.path.join(output_dir, model_name + ".h5")
    generator.save(save_path)
    print("Saved trained ACGAN generator to:", save_path)
    return save_path


def build_and_train_models(
    dataset_dir=None,
    image_h=10,
    image_w=10,
    mutual_info=True,
    train_steps=40000,
    batch_size=64,
    model_name="acgan_generator",
):
    if dataset_dir is None:
        dataset_dir = os.path.join(DATASET2IMAGE_DIR, "dataset", "AAGM")
    elif not os.path.isabs(dataset_dir) and not os.path.exists(dataset_dir):
        candidate = os.path.join(DATASET2IMAGE_DIR, dataset_dir)
        if os.path.exists(candidate):
            dataset_dir = candidate

    method = 'MI' if mutual_info else 'Mean'
    x_pickle = find_file_flexible(dataset_dir, [f"train_{image_h}x{image_w}_{method}.pickle"], subdirs=("", "image", "images"))
    if x_pickle is None:
        raise FileNotFoundError(f"Could not find train_{image_h}x{image_w}_{method}.pickle in {dataset_dir}")
    dataset_dir = os.path.dirname(x_pickle)
    y_pickle = find_file_flexible(dataset_dir, ["YTrain.pickle", "Ytrain.pickle"], subdirs=("",))
    if y_pickle is None:
        raise FileNotFoundError(f"Could not find YTrain.pickle in {dataset_dir}")

    x_raw = safe_load_pickle(x_pickle)
    y_raw = safe_load_pickle(y_pickle)

    x_train = np.asarray(x_raw, dtype=np.float32)
    y_train = np.asarray(y_raw, dtype=int)

    image_size = x_train.shape[1]
    x_train = np.reshape(x_train, [-1, image_size, image_size, 1])

    # Only scale by 255 if pixel values are in [0, 255]; Cart2Pixel outputs [0, 1] floats.
    if np.max(x_train) > 1.0:
        x_train = x_train / 255.0

    num_labels = max(2, len(np.unique(y_train)))
    y_train = to_categorical(y_train, num_classes=num_labels)

    latent_size = 100
    lr = 2e-4
    decay = 6e-8
    input_shape = (image_size, image_size, 1)
    label_shape = (num_labels,)

    # Build Discriminator
    d_inputs = Input(shape=input_shape, name='discriminator_input')
    discriminator = gan.discriminator(d_inputs, num_labels=num_labels)
    d_lr_schedule = InverseTimeDecay(initial_learning_rate=lr, decay_steps=1, decay_rate=decay)
    d_optimizer = RMSprop(learning_rate=d_lr_schedule)
    loss = ['binary_crossentropy', 'categorical_crossentropy']
    discriminator.compile(
        loss=loss,
        optimizer=d_optimizer,
        metrics=[['accuracy'], ['accuracy']],
    )
    discriminator.summary()

    # Build Generator
    z_inputs = Input(shape=(latent_size,), name='z_input')
    labels = Input(shape=label_shape, name='labels')
    generator = gan.generator(z_inputs, image_size, labels=labels)
    generator.summary()

    # Build Adversarial Model = Generator + Frozen Discriminator
    a_lr_schedule = InverseTimeDecay(initial_learning_rate=lr * 0.5, decay_steps=1, decay_rate=decay * 0.5)
    a_optimizer = RMSprop(learning_rate=a_lr_schedule)
    discriminator.trainable = False
    adversarial = Model(
        [z_inputs, labels],
        discriminator(generator([z_inputs, labels])),
        name=model_name,
    )
    adversarial.compile(
        loss=loss,
        optimizer=a_optimizer,
        metrics=[['accuracy'], ['accuracy']],
    )

    models = (generator, discriminator, adversarial)
    data = (x_train, y_train)
    params = (batch_size, latent_size, train_steps, num_labels, model_name, dataset_dir)
    return train(models, data, params)


def test_generator(generator, class_label=None):
    noise_input = np.random.uniform(-1.0, 1.0, size=[16, 100])
    step = 0
    if class_label is None:
        num_labels = 2
        noise_label = np.eye(num_labels)[np.random.choice(num_labels, 16)]
    else:
        noise_label = np.zeros((16, 2))
        noise_label[:, class_label] = 1
        step = class_label

    gan.plot_images(
        generator,
        noise_input=noise_input,
        noise_label=noise_label,
        show=False,
        step=step,
        model_name="test_outputs",
    )


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description="Train or test MAGNETO ACGAN")
    parser.add_argument("-g", "--generator", help="Load generator .h5 model with trained weights")
    parser.add_argument("-d", "--digit", type=int, help="Specify class label (0 or 1) to generate")
    parser.add_argument("--dir", default=None, help="Dataset directory containing train_10x10_MI.pickle and YTrain.pickle")
    parser.add_argument("--steps", type=int, default=40000, help="Number of GAN training steps (default: 40000)")
    parser.add_argument("--batch-size", type=int, default=64, help="Batch size (default: 64)")
    parser.add_argument("--model-name", default="acgan_generator", help="Output generator model filename prefix")
    parser.add_argument("--mean-collision", action="store_true", help="Use Mean collision pickle instead of MI")
    args = parser.parse_args()

    if args.generator:
        gen_model = load_model(args.generator, compile=False)
        gen_model.summary()
        test_generator(gen_model, args.digit)
    else:
        build_and_train_models(
            dataset_dir=args.dir,
            mutual_info=not args.mean_collision,
            train_steps=args.steps,
            batch_size=args.batch_size,
            model_name=args.model_name,
        )
