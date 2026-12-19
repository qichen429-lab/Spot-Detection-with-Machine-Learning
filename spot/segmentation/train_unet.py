import tensorflow as tf
from keras.callbacks import EarlyStopping, ModelCheckpoint, ReduceLROnPlateau
from tensorflow.keras import backend as K
from tensorflow.keras.layers import (
    Activation,
    Add,
    BatchNormalization,
    Concatenate,
    Conv1D,
    Conv1DTranspose,
    Dense,
    Dropout,
    GlobalAveragePooling1D,
    Input,
    MaxPooling1D,
    Multiply,
    Reshape,
    UpSampling1D,
)
from tensorflow.keras.models import Model

from segmentation_data import (
    DATASET,
    PROJECT,
    FluxNoiseSequence,
    load_segmentation_data,
)

MODEL_OUT = PROJECT / "unet_model.keras"
MODEL_BACKUP = PROJECT / "unet_model_prev.keras"
MAX_LEVEL = 10
EPOCHS = 50
BATCH_SIZE = 32
VAL_FRAC = 0.15
SEED = 42

gpus = tf.config.list_physical_devices("GPU")
if gpus:
    tf.config.set_visible_devices(gpus[0], "GPU")
    print(f"device: GPU / Apple Metal ({gpus[0].name})")
else:
    print("device: CPU (no Metal GPU, use: conda activate tf-metal)")


def soft_jaccard_loss(y_true, y_pred, smooth=1e-6):
    y_true = K.cast(y_true, y_pred.dtype)
    y_true_f = K.flatten(y_true)
    y_pred_f = K.flatten(y_pred)
    intersection = K.sum(y_true_f * y_pred_f)
    union = K.sum(y_true_f) + K.sum(y_pred_f) - intersection
    return 1.0 - (intersection + smooth) / (union + smooth)


def tversky_loss(y_true, y_pred, alpha=0.2, beta=0.85, smooth=1e-6):
    """Penalize false negatives more — better for thin transit masks / recall."""
    y_true = K.cast(y_true, y_pred.dtype)
    y_true_f = K.flatten(y_true)
    y_pred_f = K.flatten(y_pred)
    tp = K.sum(y_true_f * y_pred_f)
    fp = K.sum((1.0 - y_true_f) * y_pred_f)
    fn = K.sum(y_true_f * (1.0 - y_pred_f))
    return 1.0 - (tp + smooth) / (tp + alpha * fp + beta * fn + smooth)


def focal_bce(y_true, y_pred, gamma=2.0):
    y_true = K.cast(y_true, y_pred.dtype)
    bce = K.binary_crossentropy(y_true, y_pred)
    p_t = y_true * y_pred + (1.0 - y_true) * (1.0 - y_pred)
    return K.mean(K.pow(1.0 - p_t, gamma) * bce)


def seg_loss(y_true, y_pred):
    return focal_bce(y_true, y_pred) + tversky_loss(y_true, y_pred) + soft_jaccard_loss(y_true, y_pred)


def soft_jaccard_metric(y_true, y_pred):
    return 1.0 - soft_jaccard_loss(y_true, y_pred)


def se_block(x, ratio=8):
    filters = int(x.shape[-1])
    s = GlobalAveragePooling1D()(x)
    s = Dense(max(filters // ratio, 4), activation="relu")(s)
    s = Dense(filters, activation="sigmoid")(s)
    s = Reshape((1, filters))(s)
    return Multiply()([x, s])


def conv_block(x, filters, dropout=0.0):
    """Multi-scale residual block (kernels 3/5/9) + SE."""
    in_ch = x.shape[-1]
    if in_ch is not None and in_ch == filters:
        shortcut = x
    else:
        shortcut = Conv1D(filters, 1, padding="same", use_bias=False)(x)
        shortcut = BatchNormalization()(shortcut)

    branches = []
    for k in (3, 5, 9):
        h = Conv1D(filters // 2, k, padding="same", use_bias=False)(x)
        h = BatchNormalization()(h)
        h = Activation("relu")(h)
        branches.append(h)
    h = Concatenate()(branches)
    h = Conv1D(filters, 1, padding="same", use_bias=False)(h)
    h = BatchNormalization()(h)
    if dropout > 0:
        h = Dropout(dropout)(h)
    h = se_block(h)
    h = Add()([h, shortcut])
    return Activation("relu")(h)


def attention_gate(x, g, filters):
    """Attention U-Net gate: use coarse decode signal to gate skip features."""
    x1 = Conv1D(filters, 1, padding="same", use_bias=False)(x)
    x1 = BatchNormalization()(x1)
    g1 = Conv1D(filters, 1, padding="same", use_bias=False)(g)
    g1 = BatchNormalization()(g1)
    a = Activation("relu")(Add()([x1, g1]))
    a = Conv1D(1, 1, padding="same", activation="sigmoid")(a)
    return Multiply()([x, a])


def aspp(x, filters):
    """Atrous Spatial Pyramid Pooling for multi-width dips (~9–33 samples)."""
    parts = [Conv1D(filters, 1, padding="same", use_bias=False)(x)]
    for d in (2, 4, 8):
        h = Conv1D(filters, 3, padding="same", dilation_rate=d, use_bias=False)(x)
        parts.append(h)
    gap = GlobalAveragePooling1D()(x)
    gap = Dense(filters, activation="relu")(gap)
    gap = Reshape((1, filters))(gap)
    gap = UpSampling1D(size=int(x.shape[1]))(gap)
    parts.append(gap)

    h = Concatenate()(parts)
    h = Conv1D(filters, 1, padding="same", use_bias=False)(h)
    h = BatchNormalization()(h)
    return Activation("relu")(h)


def up_block(x, skip, filters, dropout=0.0):
    x = Conv1DTranspose(filters, 2, strides=2, padding="same")(x)
    skip = attention_gate(skip, x, filters // 2)
    x = Concatenate()([x, skip])
    return conv_block(x, filters, dropout=dropout)


def build_unet(input_len=200, n_channels=2):
    # Three pool stages keep length aligned: 200→100→50→25→50→100→200.
    inp = Input(shape=(input_len, n_channels))

    c1 = conv_block(inp, 48)
    p1 = MaxPooling1D(2)(c1)

    c2 = conv_block(p1, 96)
    p2 = MaxPooling1D(2)(c2)

    c3 = conv_block(p2, 160, dropout=0.1)
    p3 = MaxPooling1D(2)(c3)

    x = conv_block(p3, 224, dropout=0.15)
    x = aspp(x, 256)
    x = Dropout(0.2)(x)

    x = up_block(x, c3, 160, dropout=0.1)
    x = up_block(x, c2, 96, dropout=0.1)
    x = up_block(x, c1, 48)

    out = Conv1D(1, 1, activation="sigmoid")(x)
    model = Model(inp, out, name="attention_unet_1d")
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=8e-4),
        loss=seg_loss,
        metrics=[soft_jaccard_metric],
    )
    return model


if __name__ == "__main__":
    import shutil

    from sklearn.model_selection import train_test_split

    if MODEL_OUT.exists():
        shutil.copy2(MODEL_OUT, MODEL_BACKUP)
        print(f"backed up {MODEL_OUT.name} -> {MODEL_BACKUP.name}")

    x, y, meta = load_segmentation_data(DATASET, max_level=MAX_LEVEL)
    print(f"training levels 0~{MAX_LEVEL}, samples={len(meta)}, X={x.shape}, Y={y.shape}")

    x_tr, x_va, y_tr, y_va = train_test_split(
        x, y, test_size=VAL_FRAC, random_state=SEED, shuffle=True
    )
    train_seq = FluxNoiseSequence(x_tr, y_tr, batch_size=BATCH_SIZE, shuffle=True, seed=SEED)

    model = build_unet(n_channels=x.shape[-1])
    model.summary()
    model.fit(
        train_seq,
        validation_data=(x_va, y_va),
        epochs=EPOCHS,
        callbacks=[
            EarlyStopping(
                monitor="val_soft_jaccard_metric",
                mode="max",
                patience=10,
                restore_best_weights=True,
            ),
            ReduceLROnPlateau(
                monitor="val_soft_jaccard_metric",
                mode="max",
                factor=0.5,
                patience=3,
                min_lr=1e-5,
            ),
            ModelCheckpoint(
                str(MODEL_OUT),
                monitor="val_soft_jaccard_metric",
                mode="max",
                save_best_only=True,
            ),
        ],
    )
    model.save(MODEL_OUT)
    print(f"Saved {MODEL_OUT}")
