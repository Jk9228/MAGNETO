import os
import numpy as np
from tensorflow.keras import Model, Input
from tensorflow.keras.callbacks import EarlyStopping, ModelCheckpoint
from tensorflow.keras.layers import (
    Conv2D,
    MaxPooling2D,
    Dense,
    Flatten,
    BatchNormalization,
    Activation,
    AveragePooling2D,
    Concatenate,
    Dropout,
)
from tensorflow.keras.optimizers import Adam
from sklearn.metrics import confusion_matrix, balanced_accuracy_score
from sklearn.model_selection import train_test_split


def CNN_Nature(images, y, param=None):
    print(param)
    y_labels = np.argmax(y, axis=1) if y.ndim > 1 else y
    x_train, x_test, y_train, y_test = train_test_split(
        images,
        y,
        test_size=0.2,
        stratify=y_labels,
        random_state=100,
    )
    x_train = np.array(x_train, dtype=np.float32)
    x_test = np.array(x_test, dtype=np.float32)

    image_size = x_train.shape[1]
    image_size2 = x_train.shape[2]

    x_train = np.reshape(x_train, [-1, image_size, image_size2, 1])
    x_test = np.reshape(x_test, [-1, image_size, image_size2, 1])

    num_filters = int(param["filter"])
    num_filters2 = int(param["filter2"])
    kernel = int(param["kernel"])

    inputs = Input(shape=(image_size, image_size2, 1))
    print(x_train.shape)
    out = Conv2D(filters=num_filters, kernel_size=(kernel, kernel), padding="same")(inputs)
    out = BatchNormalization()(out)
    out = Activation('relu')(out)
    out = MaxPooling2D(strides=2, pool_size=2)(out)

    out = Conv2D(filters=2 * num_filters, kernel_size=(kernel, kernel), padding="same")(out)
    out = BatchNormalization()(out)
    out = Activation('relu')(out)
    out = MaxPooling2D(strides=2, pool_size=2)(out)

    out = Conv2D(filters=4 * num_filters, kernel_size=(kernel, kernel), padding="same")(out)
    out = BatchNormalization()(out)
    out = Activation('relu')(out)

    # parallel branch 2
    out2 = Conv2D(filters=num_filters2, kernel_size=(kernel, kernel), padding="same")(inputs)
    out2 = BatchNormalization()(out2)
    out2 = Activation('relu')(out2)
    out2 = MaxPooling2D(strides=2, pool_size=2)(out2)

    out2 = Conv2D(filters=2 * num_filters2, kernel_size=(kernel, kernel), padding="same")(out2)
    out2 = BatchNormalization()(out2)
    out2 = Activation('relu')(out2)
    out2 = MaxPooling2D(strides=2, pool_size=2)(out2)

    out2 = Conv2D(filters=4 * num_filters2, kernel_size=(kernel, kernel), padding="same")(out2)
    out2 = BatchNormalization()(out2)
    out2 = Activation('relu')(out2)

    # final layer
    outf = Concatenate()([out, out2])
    out_f = AveragePooling2D(strides=2, pool_size=2)(outf)
    out_f = Flatten()(out_f)
    predictions = Dense(2, activation='softmax')(out_f)

    model = Model(inputs=inputs, outputs=predictions)
    adam = Adam(learning_rate=float(param["learning_rate"]))

    model.compile(
        optimizer=adam,
        loss='categorical_crossentropy',
        metrics=['accuracy'],
    )

    weights_path = 'best_model.weights.h5'
    if os.path.exists(weights_path):
        os.remove(weights_path)

    model.fit(
        x_train,
        y_train,
        epochs=int(param["epoch"]),
        verbose=2,
        validation_data=(x_test, y_test),
        batch_size=int(param["batch"]),
        callbacks=[
            EarlyStopping(monitor='val_loss', mode='min', patience=10, restore_best_weights=True),
            ModelCheckpoint(filepath=weights_path, monitor='val_loss', save_best_only=True, save_weights_only=True),
        ],
    )
    if os.path.exists(weights_path):
        model.load_weights(weights_path)

    y_test = np.argmax(y_test, axis=1)
    Y_predicted = model.predict(x_test, verbose=0)
    Y_predicted = np.argmax(Y_predicted, axis=1)

    cf = confusion_matrix(y_test, Y_predicted, labels=[0, 1])

    return model, {
        "balanced_accuracy_val": float(balanced_accuracy_score(y_test, Y_predicted) * 100),
        "TP_val": int(cf[0][0]),
        "FN_val": int(cf[0][1]),
        "FP_val": int(cf[1][0]),
        "TN_val": int(cf[1][1]),
    }


def CNN2(images, y, params=None):
    print(params)
    y_labels = np.argmax(y, axis=1) if y.ndim > 1 else y
    x_train, x_test, y_train, y_test = train_test_split(
        images,
        y,
        test_size=0.2,
        stratify=y_labels,
        random_state=100,
    )
    x_train = np.array(x_train, dtype=np.float32)
    x_test = np.array(x_test, dtype=np.float32)

    image_size = x_train.shape[1]
    image_size2 = x_train.shape[2]

    x_train = np.reshape(x_train, [-1, image_size, image_size2, 1])
    x_test = np.reshape(x_test, [-1, image_size, image_size2, 1])

    kernel = int(params["kernel"])
    inputs = Input(shape=(image_size, image_size2, 1))

    X = Conv2D(32, (kernel, kernel), activation='relu', name='conv0')(inputs)
    X = Dropout(rate=float(params['dropout1']))(X)
    X = Conv2D(64, (kernel, kernel), activation='relu', name='conv1')(X)
    X = Dropout(rate=float(params['dropout2']))(X)
    X = Conv2D(128, (kernel, kernel), activation='relu', name='conv2')(X)
    X = Flatten()(X)
    X = Dense(256, activation='relu', kernel_initializer='glorot_uniform')(X)
    X = Dense(1024, activation='relu', kernel_initializer='glorot_uniform')(X)
    X = Dense(2, activation='softmax', kernel_initializer='glorot_uniform')(X)

    model = Model(inputs, X)
    adam = Adam(learning_rate=float(params["learning_rate"]))

    model.compile(
        loss='binary_crossentropy',
        optimizer=adam,
        metrics=['accuracy'],
    )

    weights_path = 'best_model.weights.h5'
    if os.path.exists(weights_path):
        os.remove(weights_path)

    model.fit(
        x_train,
        y_train,
        epochs=int(params["epoch"]),
        verbose=2,
        validation_data=(x_test, y_test),
        batch_size=int(params["batch"]),
        callbacks=[
            EarlyStopping(monitor='val_loss', mode='min', patience=10, restore_best_weights=True),
            ModelCheckpoint(filepath=weights_path, monitor='val_loss', save_best_only=True, save_weights_only=True),
        ],
    )
    if os.path.exists(weights_path):
        model.load_weights(weights_path)

    y_test = np.argmax(y_test, axis=1)
    Y_predicted = model.predict(x_test, verbose=0)
    Y_predicted = np.argmax(Y_predicted, axis=1)

    cf = confusion_matrix(y_test, Y_predicted, labels=[0, 1])

    return model, {
        "balanced_accuracy_val": float(balanced_accuracy_score(y_test, Y_predicted) * 100),
        "TP_val": int(cf[0][0]),
        "FN_val": int(cf[0][1]),
        "FP_val": int(cf[1][0]),
        "TN_val": int(cf[1][1]),
    }
