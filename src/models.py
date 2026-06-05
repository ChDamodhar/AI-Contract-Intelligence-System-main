"""
Tasks 3 & 4 — Model Definitions
  Task 3: Baseline  → Embedding → GlobalAvgPool → Dense → Output
  Task 4: Attention → Embedding → MultiHeadAttention → GlobalAvgPool → Dense → Output
"""

import numpy as np
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers
from sklearn.metrics import (classification_report, accuracy_score,
                             precision_score, recall_score, f1_score)

# ── Reproducibility ──────────────────────────────────────────────────────────
tf.random.set_seed(42)
np.random.seed(42)


# ══════════════════════════════════════════════════════════════════════════════
# Task 3 — Baseline Model
# Architecture: Input → Embedding → GlobalAvgPool → Dense(64) → Dropout → Output
# ══════════════════════════════════════════════════════════════════════════════
def build_baseline_model(vocab_size: int, embed_dim: int = 64,
                         max_len: int = 64, num_classes: int = 5) -> keras.Model:
    """
    Baseline model: no attention mechanism.
    Embedding layer averages token vectors across sequence.
    """
    inputs = keras.Input(shape=(max_len,), name="token_ids")

    # ── Embedding: maps integer tokens to dense vectors
    x = layers.Embedding(input_dim=vocab_size, output_dim=embed_dim,
                         mask_zero=True, name="embedding")(inputs)

    # ── Global average pooling aggregates the sequence into one vector
    x = layers.GlobalAveragePooling1D(name="global_avg_pool")(x)

    # ── Dense hidden layer with batch-norm and dropout
    x = layers.Dense(128, activation="relu", name="dense_1")(x)
    x = layers.BatchNormalization()(x)
    x = layers.Dropout(0.3)(x)
    x = layers.Dense(64, activation="relu", name="dense_2")(x)
    x = layers.Dropout(0.2)(x)

    # ── Output: softmax over clause classes
    outputs = layers.Dense(num_classes, activation="softmax", name="output")(x)

    model = keras.Model(inputs, outputs, name="Baseline_Model")
    return model


# ══════════════════════════════════════════════════════════════════════════════
# Task 4 — Self-Attention Model (MultiHeadAttention)
# Architecture: Input → Embedding + PositionalEncoding →
#               MultiHeadAttention → Add+Norm → FFN → GlobalAvgPool → Output
# ══════════════════════════════════════════════════════════════════════════════
class TokenAndPositionEmbedding(layers.Layer):
    """Combines token embedding with learned positional embedding."""
    def __init__(self, max_len, vocab_size, embed_dim, **kwargs):
        super().__init__(**kwargs)
        self.token_emb = layers.Embedding(input_dim=vocab_size,
                                          output_dim=embed_dim, mask_zero=False)
        self.pos_emb   = layers.Embedding(input_dim=max_len,
                                          output_dim=embed_dim)
        self.max_len   = max_len

    def call(self, x):
        positions = tf.range(start=0, limit=self.max_len, delta=1)
        positions = self.pos_emb(positions)
        tokens    = self.token_emb(x)
        return tokens + positions

    def get_config(self):
        config = super().get_config()
        config.update({"max_len": self.max_len})
        return config


class TransformerBlock(layers.Layer):
    """Single Transformer encoder block (MultiHeadAttention + FFN)."""
    def __init__(self, embed_dim, num_heads, ff_dim, rate=0.1, **kwargs):
        super().__init__(**kwargs)
        self.att   = layers.MultiHeadAttention(num_heads=num_heads,
                                               key_dim=embed_dim // num_heads)
        self.ffn   = keras.Sequential([
            layers.Dense(ff_dim, activation="relu"),
            layers.Dense(embed_dim),
        ])
        self.norm1 = layers.LayerNormalization(epsilon=1e-6)
        self.norm2 = layers.LayerNormalization(epsilon=1e-6)
        self.drop1 = layers.Dropout(rate)
        self.drop2 = layers.Dropout(rate)
        self.embed_dim = embed_dim
        self.num_heads = num_heads
        self.ff_dim    = ff_dim

    def call(self, inputs, training=False):
        # Self-attention with residual connection
        attn_output, attn_weights = self.att(
            inputs, inputs, return_attention_scores=True)
        attn_output = self.drop1(attn_output, training=training)
        out1 = self.norm1(inputs + attn_output)
        # Feed-forward with residual connection
        ffn_output = self.ffn(out1)
        ffn_output = self.drop2(ffn_output, training=training)
        return self.norm2(out1 + ffn_output), attn_weights

    def get_config(self):
        config = super().get_config()
        config.update({"embed_dim": self.embed_dim,
                       "num_heads": self.num_heads,
                       "ff_dim":    self.ff_dim})
        return config


class AttentionModel(keras.Model):
    """
    Full attention-based contract classifier.
    Exposes attention weights for interpretability (Task 7).
    """
    def __init__(self, vocab_size, max_len=64, embed_dim=64,
                 num_heads=4, ff_dim=128, num_classes=5, **kwargs):
        super().__init__(**kwargs)
        self.embedding  = TokenAndPositionEmbedding(max_len, vocab_size, embed_dim)
        self.transformer = TransformerBlock(embed_dim, num_heads, ff_dim)
        self.pool       = layers.GlobalAveragePooling1D()
        self.drop1      = layers.Dropout(0.2)
        self.dense1     = layers.Dense(64, activation="relu")
        self.drop2      = layers.Dropout(0.15)
        self.output_layer = layers.Dense(num_classes, activation="softmax")

        # Store attention weights from last forward pass
        self.last_attention_weights = None

    def call(self, inputs, training=False):
        x = self.embedding(inputs)
        x, attn_weights = self.transformer(x, training=training)
        self.last_attention_weights = attn_weights
        x = self.pool(x)
        x = self.drop1(x, training=training)
        x = self.dense1(x)
        x = self.drop2(x, training=training)
        return self.output_layer(x)

    def get_attention_weights(self, inputs):
        """Run a forward pass and return raw attention weight tensor."""
        _ = self(inputs, training=False)
        return self.last_attention_weights.numpy()


# ══════════════════════════════════════════════════════════════════════════════
# Training helpers
# ══════════════════════════════════════════════════════════════════════════════
def compile_and_train(model, X_train, y_train, X_val, y_val,
                      epochs=25, batch_size=32, label_names=None):
    """Compile, train, and return history + evaluation metrics."""
    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=1e-3),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )
    callbacks = [
        keras.callbacks.EarlyStopping(patience=5, restore_best_weights=True,
                                      monitor="val_accuracy"),
        keras.callbacks.ReduceLROnPlateau(factor=0.5, patience=3,
                                          monitor="val_loss"),
    ]
    history = model.fit(
        X_train, y_train,
        validation_data=(X_val, y_val),
        epochs=epochs,
        batch_size=batch_size,
        callbacks=callbacks,
        verbose=1,
    )
    return history


def evaluate_model(model, X_test, y_test, label_names=None):
    """Return a dict of Accuracy / Precision / Recall / F1."""
    y_pred = np.argmax(model.predict(X_test, verbose=0), axis=1)
    metrics = {
        "accuracy":  round(accuracy_score(y_test, y_pred), 4),
        "precision": round(precision_score(y_test, y_pred,
                                           average="weighted", zero_division=0), 4),
        "recall":    round(recall_score(y_test, y_pred,
                                        average="weighted", zero_division=0), 4),
        "f1":        round(f1_score(y_test, y_pred,
                                    average="weighted", zero_division=0), 4),
        "report":    classification_report(y_test, y_pred,
                                           target_names=label_names or None,
                                           zero_division=0),
    }
    return metrics, y_pred
