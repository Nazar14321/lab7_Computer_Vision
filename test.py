import os
import glob
from itertools import combinations

import numpy as np
from PIL import Image
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers
import matplotlib.pyplot as plt

FVC_ROOT = os.path.join("74034_3_En_4_MOESM1_ESM", "FVC2000")
TEST_DB_DIR = os.path.join(FVC_ROOT, "Dbs", "Db4_b")

IMG_W = 240
IMG_H = 320
BATCH_SIZE = 32
SEED = 777

np.random.seed(SEED)
tf.random.set_seed(SEED)

LambdaLayer = layers.Lambda

def lambda_compute_output_shape(self, input_shape):
    if isinstance(input_shape, (list, tuple)) and len(input_shape) > 0:
        return input_shape[0]
    return input_shape

LambdaLayer.compute_output_shape = lambda_compute_output_shape

keras.config.enable_unsafe_deserialization()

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

    print(f"Genuine pair (test): {n_pos}, impostor pair (test): {n_neg}")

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

    print(
        f"All test-pairs: {len(labels)}, positive: {int(np.sum(labels==1))},"
        f" negative: {int(np.sum(labels==0))}"
    )

    return pair_1, pair_2, labels

def show_random_pairs(model, pair_1, pair_2, labels,
                      num_pos=4, num_neg=4, threshold=0.5):
    rng = np.random.default_rng(SEED)

    pos_idx = np.where(labels == 1)[0]
    neg_idx = np.where(labels == 0)[0]

    num_pos = min(num_pos, len(pos_idx))
    num_neg = min(num_neg, len(neg_idx))

    chosen_pos = rng.choice(pos_idx, size=num_pos, replace=False)
    chosen_neg = rng.choice(neg_idx, size=num_neg, replace=False)

    indices = list(chosen_pos) + list(chosen_neg)

    for k, idx in enumerate(indices, start=1):
        img1 = pair_1[idx]
        img2 = pair_2[idx]
        true_label = int(labels[idx])

        prob = model.predict(
            [np.expand_dims(img1, axis=0), np.expand_dims(img2, axis=0)],
            verbose=0
        )[0, 0]
        pred_label = 1 if prob >= threshold else 0


        fig, axes = plt.subplots(1, 2, figsize=(5, 3))

        axes[0].imshow(img1.squeeze(), cmap="gray")
        axes[0].set_title("Image 1")
        axes[0].axis("off")

        axes[1].imshow(img2.squeeze(), cmap="gray")
        axes[1].set_title("Image 2")
        axes[1].axis("off")

        fig.suptitle(
            f"True: {'same' if true_label==1 else 'diff'} | "
            f"Pred: {'same' if pred_label==1 else 'diff'} | "
            f"p_same={prob:.3f}"
        )

        plt.tight_layout()
        plt.show()

def main():
    model_path = "finger_siamese_fvc_db4_model.keras"
    siamese_model = keras.models.load_model(model_path, safe_mode=False)

    for layer in siamese_model.layers:
        if isinstance(layer, LambdaLayer) and hasattr(layer, "function"):
            func = layer.function
            if hasattr(func, "__globals__"):
                func.__globals__["tf"] = tf

    test_images, test_finger_to_imps = load_db_images(TEST_DB_DIR)

    test_pair_1, test_pair_2, test_labels = make_pairs_fvc(
        test_images, test_finger_to_imps
    )

    print("Test on test-pairs (Db4_b):")
    loss, acc, auc = siamese_model.evaluate(
        [test_pair_1, test_pair_2],
        test_labels,
        batch_size=BATCH_SIZE,
        verbose=2,
    )
    print(f"Test loss: {loss:.4f}")
    print(f"Test accuracy: {acc:.4f}")
    print(f"Test AUC: {auc:.4f}")

    show_random_pairs(
        siamese_model,
        test_pair_1,
        test_pair_2,
        test_labels,
        num_pos=4,
        num_neg=4,
        threshold=0.5,
    )

if __name__ == "__main__":
    main()
