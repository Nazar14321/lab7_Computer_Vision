import os
import glob
import random
from itertools import combinations

import numpy as np
from PIL import Image
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers

FVC_ROOT = os.path.join("74034_3_En_4_MOESM1_ESM", "FVC2000")

TRAIN_DB_DIR = os.path.join(FVC_ROOT, "Dbs", "Db4_a")
TEST_DB_DIR = os.path.join(FVC_ROOT, "Dbs", "Db4_b")

IMG_W = 240
IMG_H = 320

BATCH_SIZE = 32
EPOCHS = 3
SEED = 777

random.seed(SEED)
np.random.seed(SEED)
tf.random.set_seed(SEED)


def load_db_images(db_dir):
    filepaths = sorted(
        glob.glob(os.path.join(db_dir, "*.tif"))
        + glob.glob(os.path.join(db_dir, "*.tiff"))
    )

    images_dict = {}
    finger_to_imps = {}

    for fp in filepaths:
        fname = os.path.basename(fp)
        name_no_ext = os.path.splitext(fname)[0]
        parts = name_no_ext.split("_")

        finger_id = int(parts[0])
        imp_id = int(parts[1])

        img = Image.open(fp).convert("L")
        img = img.resize((IMG_W, IMG_H))

        img_arr = np.array(img, dtype=np.float32) / 255.0
        img_arr = np.expand_dims(img_arr, axis=-1)

        images_dict[(finger_id, imp_id)] = img_arr

        if finger_id not in finger_to_imps:
            finger_to_imps[finger_id] = []
        finger_to_imps[finger_id].append(imp_id)

    for f in finger_to_imps:
        finger_to_imps[f] = sorted(finger_to_imps[f])

    return images_dict, finger_to_imps


train_images, train_finger_to_imps = load_db_images(TRAIN_DB_DIR)
test_images, test_finger_to_imps = load_db_images(TEST_DB_DIR)


def make_pairs_fvc(images_dict, finger_to_imps):
    finger_ids = sorted(finger_to_imps.keys())

    pos_pairs_1 = []
    pos_pairs_2 = []

    neg_pairs_1 = []
    neg_pairs_2 = []

    for f in finger_ids:
        imps = finger_to_imps[f]
        for imp1, imp2 in combinations(imps, 2):
            pos_pairs_1.append(images_dict[(f, imp1)])
            pos_pairs_2.append(images_dict[(f, imp2)])

    for i in range(len(finger_ids) - 1):
        f1 = finger_ids[i]
        if 1 not in finger_to_imps[f1]:
            continue
        img1 = images_dict[(f1, 1)]

        for j in range(i + 1, len(finger_ids)):
            f2 = finger_ids[j]
            if 1 not in finger_to_imps[f2]:
                continue
            img2 = images_dict[(f2, 1)]

            neg_pairs_1.append(img1)
            neg_pairs_2.append(img2)

    pos_pairs_1 = np.stack(pos_pairs_1, axis=0)
    pos_pairs_2 = np.stack(pos_pairs_2, axis=0)
    neg_pairs_1 = np.stack(neg_pairs_1, axis=0)
    neg_pairs_2 = np.stack(neg_pairs_2, axis=0)

    n_pos = pos_pairs_1.shape[0]
    n_neg = neg_pairs_1.shape[0]

    print(f"Genuine пар: {n_pos}, impostor пар: {n_neg}")

    pair_1 = np.concatenate([pos_pairs_1, neg_pairs_1], axis=0)
    pair_2 = np.concatenate([pos_pairs_2, neg_pairs_2], axis=0)
    labels = np.concatenate(
        [np.ones(n_pos, dtype=np.float32), np.zeros(n_neg, dtype=np.float32)],
        axis=0,
    )

    rng = np.random.default_rng(SEED)
    indices = np.arange(len(labels))
    rng.shuffle(indices)

    pair_1 = pair_1[indices]
    pair_2 = pair_2[indices]
    labels = labels[indices]

    return pair_1, pair_2, labels


train_pair_1, train_pair_2, train_labels = make_pairs_fvc(
    train_images, train_finger_to_imps
)
test_pair_1, test_pair_2, test_labels = make_pairs_fvc(
    test_images, test_finger_to_imps
)

print("Train pairs:", train_pair_1.shape, train_pair_2.shape, train_labels.shape)
print("Test pairs:", test_pair_1.shape, test_pair_2.shape, test_labels.shape)


def make_tf_dataset(pair_1, pair_2, labels, batch_size, shuffle=True):
    ds = tf.data.Dataset.from_tensor_slices(((pair_1, pair_2), labels))
    if shuffle:
        ds = ds.shuffle(buffer_size=len(labels), seed=SEED)
    ds = ds.batch(batch_size).prefetch(tf.data.AUTOTUNE)
    return ds


train_ds = make_tf_dataset(
    train_pair_1, train_pair_2, train_labels, BATCH_SIZE, shuffle=True
)
test_ds = make_tf_dataset(
    test_pair_1, test_pair_2, test_labels, BATCH_SIZE, shuffle=False
)


def build_embedding_network(input_shape):
    inputs = layers.Input(shape=input_shape)

    x = layers.Conv2D(32, (3, 3), padding="same")(inputs)
    x = layers.BatchNormalization()(x)
    x = layers.Activation("relu")(x)
    x = layers.MaxPooling2D((2, 2))(x)

    x = layers.Conv2D(64, (3, 3), padding="same")(x)
    x = layers.BatchNormalization()(x)
    x = layers.Activation("relu")(x)
    x = layers.MaxPooling2D((2, 2))(x)

    x = layers.Conv2D(128, (3, 3), padding="same")(x)
    x = layers.BatchNormalization()(x)
    x = layers.Activation("relu")(x)
    x = layers.MaxPooling2D((2, 2))(x)

    x = layers.GlobalAveragePooling2D()(x)

    x = layers.Dense(256, activation="relu")(x)
    x = layers.Dropout(0.2)(x)
    outputs = layers.Dense(128, activation="relu")(x)

    model = keras.Model(inputs, outputs, name="embedding_network")
    return model


input_shape = (IMG_H, IMG_W, 1)

embedding_network = build_embedding_network(input_shape)

input_a = layers.Input(shape=input_shape, name="input_a")
input_b = layers.Input(shape=input_shape, name="input_b")

emb_a = embedding_network(input_a)
emb_b = embedding_network(input_b)

l1_distance = layers.Lambda(lambda tensors: tf.abs(tensors[0] - tensors[1]))(
    [emb_a, emb_b]
)

x = layers.Dense(128, activation="relu")(l1_distance)
x = layers.Dropout(0.3)(x)
x = layers.Dense(64, activation="relu")(x)
output = layers.Dense(1, activation="sigmoid")(x)

siamese_model = keras.Model(
    inputs=[input_a, input_b], outputs=output, name="siamese_network"
)

siamese_model.compile(
    optimizer=keras.optimizers.Adam(1e-3),
    loss="binary_crossentropy",
    metrics=["accuracy", keras.metrics.AUC(name="auc")],
)

siamese_model.summary()

callbacks = [
    keras.callbacks.EarlyStopping(
        monitor="val_loss",
        patience=5,
        restore_best_weights=True,
    )
]

history = siamese_model.fit(
    train_ds,
    epochs=EPOCHS,
    validation_data=test_ds,
    callbacks=callbacks,
    verbose=2,
)
print("Key history:", history.history.keys())

test_loss, test_acc, test_auc = siamese_model.evaluate(test_ds, verbose=2)
print(f"Test loss: {test_loss:.4f}")
print(f"Test accuracy: {test_acc:.4f}")
print(f"Test AUC: {test_auc:.4f}")

siamese_model.save("finger_siamese_fvc_db4_model.keras")
embedding_network.save("finger_embedding_fvc_db4_model.keras")
