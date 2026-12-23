# -*- coding: utf-8 -*-
"""LipNet — Visual Speech Recognition (Google Colab)

FIXED VERSION
- DATA_DIR now points to MyDrive/data/data (your dataset is nested one level deeper)
- Test video path corrected
- Webcam cell fixed (was calling undefined preprocess_video)
- Duplicate tf.py_function wrapper removed
- GPU check cell added

Run cells top to bottom. Runtime -> Change runtime type -> T4 GPU -> Save -> Restart.
"""

# ============================================================
# CELL 1 — GPU check
# ============================================================
import subprocess, os
print(subprocess.run(["nvidia-smi", "--query-gpu=name,memory.total",
                      "--format=csv,noheader"],
                     capture_output=True, text=True).stdout
      or "⚠️ No GPU visible to this runtime (training will still run on CPU, just slower)")

import tensorflow as tf
print("TF version:", tf.__version__)
print("GPUs visible to TF:", tf.config.list_physical_devices("GPU") or "NONE (CPU only)")


# ============================================================
# CELL 2 — Mount Drive & set dataset path
# ============================================================
from google.colab import drive

drive.mount('/content/drive', force_remount=False)

# Your actual layout is:  MyDrive/data/data/s1/*.mpg
DATA_DIR = "/content/drive/MyDrive/data/data"

# Safety net: if that changes, auto-detect the folder that actually holds s1/*.mpg
if not os.path.isdir(os.path.join(DATA_DIR, "s1")):
    for base, dirs, files in os.walk("/content/drive/MyDrive/data"):
        s1 = os.path.join(base, "s1")
        if os.path.isdir(s1) and any(f.lower().endswith(".mpg") for f in os.listdir(s1)):
            DATA_DIR = base
            print("⚠️ Auto-detected DATA_DIR:", DATA_DIR)
            break

assert os.path.isdir(os.path.join(DATA_DIR, "s1")), \
    f"❌ No 's1' folder with videos found at {DATA_DIR}"

print("✅ Using DATA_DIR =", DATA_DIR)
print("   videos     :", len([f for f in os.listdir(os.path.join(DATA_DIR, "s1"))
                               if f.lower().endswith(".mpg")]))
_align_dir = os.path.join(DATA_DIR, "alignments", "s1")
print("   alignments :", len(os.listdir(_align_dir)) if os.path.isdir(_align_dir) else "❌ missing")


# ============================================================
# CELL 3 — Install & import dependencies
# ============================================================
!pip install -q opencv-python-headless matplotlib imageio tensorflow

import os, glob, cv2, random, csv, numpy as np, tensorflow as tf
from matplotlib import pyplot as plt
import imageio

tf.random.set_seed(42)
np.random.seed(42)
random.seed(42)

gpus = tf.config.list_physical_devices('GPU')
if gpus:
    try:
        tf.config.experimental.set_memory_growth(gpus[0], True)
        print("✅ GPU memory growth enabled")
    except Exception as e:
        print("⚠️ Could not set memory growth:", e)


# ============================================================
# CELL 4 — Vocabulary + data loaders
# ============================================================
vocab = [x for x in "abcdefghijklmnopqrstuvwxyz'?!123456789 "]
char_to_num = tf.keras.layers.StringLookup(vocabulary=vocab, oov_token="")
num_to_char = tf.keras.layers.StringLookup(
    vocabulary=char_to_num.get_vocabulary(), oov_token="", invert=True
)
print(f"✅ Vocabulary size: {char_to_num.vocabulary_size()}")


def load_video(path, crop_center=False):
    """Load .mpg -> tensor (75, 46, 140, 1), normalized.

    crop_center=True crops the middle of the frame instead of the GRID
    fixed coordinates (190:236, 80:220) — use it for webcam clips.
    """
    p = path.decode('utf-8') if isinstance(path, (bytes, bytearray)) else str(path)
    cap = cv2.VideoCapture(p)
    frames = []

    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) or 0
    for _ in range(total):
        ret, frame = cap.read()
        if not ret:
            break
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        if crop_center:
            h, w = gray.shape
            crop = gray[max(0, h//2-23):min(h, h//2+23),
                        max(0, w//2-70):min(w, w//2+70)]
        else:
            crop = gray[190:236, 80:220]
            if crop.size == 0:                      # fallback for non-GRID sizes
                h, w = gray.shape
                crop = gray[max(0, h//2-23):min(h, h//2+23),
                            max(0, w//2-70):min(w, w//2+70)]
        crop = cv2.resize(crop, (140, 46))
        frames.append(crop.astype(np.float32))
    cap.release()

    if len(frames) == 0:
        frames = np.zeros((75, 46, 140), dtype=np.float32)
    else:
        frames = np.stack(frames, axis=0)

    if frames.shape[0] < 75:
        pad_len = 75 - frames.shape[0]
        frames = np.concatenate(
            [frames, np.zeros((pad_len, 46, 140), dtype=np.float32)], axis=0)
    elif frames.shape[0] > 75:
        frames = frames[:75]

    mean, std = np.mean(frames), np.std(frames)
    frames = np.clip((frames - mean) / (std + 1e-8), -3, 3)
    return tf.expand_dims(tf.convert_to_tensor(frames, dtype=tf.float32), -1)


def load_alignments(path):
    """Load .align -> int64 numpy array. Never raises.

    Drops 'sil' (silence) AND 'sp' (short pause) — both are aligner
    markers, not spoken words. Unknown characters are dropped rather
    than mapped to id 0, which would inject phantom blanks.
    """
    try:
        p = path.decode('utf-8') if isinstance(path, (bytes, bytearray)) else str(path)
        with open(p, 'r', encoding='utf-8', errors='ignore') as f:
            words = []
            for line in f:
                parts = line.strip().split()
                if len(parts) >= 3:
                    w = parts[2].lower()
                    if w not in ('sil', 'sp'):
                        words.append(w)
        sentence = " ".join(words).strip()
        ids = [_CHAR2ID[ch] for ch in sentence if ch in _CHAR2ID]
        return np.array(ids, dtype=np.int64)
    except FileNotFoundError:
        return np.zeros((0,), dtype=np.int64)      # silently skip missing pairs
    except Exception:
        return np.zeros((0,), dtype=np.int64)


def load_data(path: tf.Tensor):
    """Load one video + its matching alignment (matched by file name)."""
    video_path = path.numpy().decode('utf-8')
    fname = os.path.splitext(os.path.basename(video_path))[0]
    align_path = os.path.join(DATA_DIR, 'alignments', 's1', f'{fname}.align')
    return load_video(video_path), load_alignments(align_path)

print("✅ Data loading functions ready.")


# ============================================================
# CELL 5 — tf.data pipeline
# ============================================================
video_files = sorted(tf.io.gfile.glob(os.path.join(DATA_DIR, 's1', '*.mpg')))
print(f"Found {len(video_files)} video files")
assert len(video_files) > 0, "❌ No .mpg files found — check DATA_DIR above"


def tf_load_data(path):
    frames, aligns = tf.py_function(func=load_data, inp=[path],
                                    Tout=(tf.float32, tf.int64))
    frames.set_shape([None, 46, 140, 1])
    aligns.set_shape([None])
    return frames, aligns


dataset = tf.data.Dataset.from_tensor_slices(video_files)
dataset = dataset.map(tf_load_data, num_parallel_calls=tf.data.AUTOTUNE)
dataset = dataset.filter(lambda x, y: tf.shape(y)[0] > 0)
dataset = dataset.cache()
dataset = dataset.shuffle(500, seed=42)

total = len(video_files)
train_size = int(0.8 * total)
train = dataset.take(train_size).padded_batch(2, padded_shapes=([75, 46, 140, 1], [40]))
test = dataset.skip(train_size).padded_batch(2, padded_shapes=([75, 46, 140, 1], [40]))
train = train.prefetch(tf.data.AUTOTUNE)
test = test.prefetch(tf.data.AUTOTUNE)

print("✅ Dataset ready")
for f, l in train.take(1):
    print("frames batch:", f.shape, "labels:", l.shape)


# ============================================================
# CELL 6 — Visual sanity check
# ============================================================
it = train.as_numpy_iterator()
frames_batch, align_batch = next(it)

vid = np.squeeze(frames_batch[0], -1)
vid = ((vid - np.min(vid)) / (np.ptp(vid) + 1e-8) * 255).astype(np.uint8)
gif_path = "/content/sample.gif"
imageio.mimsave(gif_path, vid, fps=10)
print("🎞️ Saved sample clip as", gif_path)

plt.imshow(vid[35], cmap='gray')
plt.title("Frame 35 (first video)")
plt.axis('off')
plt.show()


def align_ids_to_string(ids_np):
    ids_nonzero = ids_np[ids_np != 0]
    if ids_nonzero.size == 0:
        return ""
    return tf.strings.reduce_join(num_to_char(ids_nonzero)).numpy().decode('utf-8')


print("Sentence 1:", align_ids_to_string(align_batch[0]))


# ============================================================
# CELL 7 — Build model
# ============================================================
from tensorflow.keras.layers import (Conv3D, MaxPool3D, BatchNormalization,
    GlobalAveragePooling2D, TimeDistributed, Bidirectional, GRU, Dense,
    Dropout, Input, LayerNormalization)
from tensorflow.keras.models import Model

vocab_size = char_to_num.vocabulary_size() + 1   # +1 for CTC blank


def build_light_lipnet(input_shape=(75, 46, 140, 1), output_dim=vocab_size):
    inp = Input(name="input", shape=input_shape)
    x = Conv3D(16, 3, padding="same", activation="relu", kernel_initializer="he_normal")(inp)
    x = MaxPool3D((1, 2, 2))(x); x = BatchNormalization()(x)
    x = Conv3D(32, 3, padding="same", activation="relu", kernel_initializer="he_normal")(x)
    x = MaxPool3D((1, 2, 2))(x); x = BatchNormalization()(x)
    x = Conv3D(64, 3, padding="same", activation="relu", kernel_initializer="he_normal")(x)
    x = MaxPool3D((1, 2, 2))(x); x = BatchNormalization()(x)
    x = TimeDistributed(GlobalAveragePooling2D())(x)

    x = Bidirectional(GRU(128, return_sequences=True))(x)
    x = LayerNormalization()(x); x = Dropout(0.5)(x)
    x = Bidirectional(GRU(128, return_sequences=True))(x)
    x = LayerNormalization()(x); x = Dropout(0.5)(x)

    x = Dense(128, activation="relu")(x)
    out = Dense(output_dim, activation="softmax", name="output")(x)
    return Model(inp, out, name="LipNetLight")


model = build_light_lipnet()
model.summary()


# ============================================================
# CELL 8 — CTC loss, callbacks, compile
# ============================================================
from tensorflow.keras.callbacks import ModelCheckpoint, ReduceLROnPlateau
from tensorflow.keras.optimizers import Adam


def ctc_loss(y_true, y_pred):
    batch = tf.shape(y_true)[0]
    time_steps = tf.shape(y_pred)[1]
    label_steps = tf.shape(y_true)[1]
    input_len = tf.ones((batch, 1), dtype=tf.int32) * time_steps
    label_len = tf.ones((batch, 1), dtype=tf.int32) * label_steps
    return tf.keras.backend.ctc_batch_cost(y_true, y_pred, input_len, label_len)


# Saved to Drive — Colab's local disk is wiped when the session ends
checkpoint_path = "/content/drive/MyDrive/models/best_model.weights.h5"
os.makedirs(os.path.dirname(checkpoint_path), exist_ok=True)

checkpoint_cb = ModelCheckpoint(
    filepath=checkpoint_path,          # only once now
    monitor="val_loss",
    save_best_only=True,
    save_weights_only=True,
    verbose=1)
lr_cb = ReduceLROnPlateau(monitor='val_loss', factor=0.5, patience=3, verbose=1, min_lr=1e-6)

model.compile(optimizer=Adam(1e-4), loss=ctc_loss)
print("✅ Model compiled and ready for training.")


# ============================================================
# CELL 9 — Train
# ============================================================
EPOCHS = 5   # raise to 30-50 once you confirm the pipeline works

history = model.fit(
    train,
    validation_data=test,
    epochs=EPOCHS,
    callbacks=[checkpoint_cb, lr_cb]
)
print("✅ Training complete!")


# ============================================================
# CELL 10 — Save model & test on one video
# ============================================================
save_path = "/content/drive/MyDrive/lipnet_model.keras"
model.save(save_path)
print("✅ Model saved at:", save_path)

test_path = os.path.join(DATA_DIR, "s1", "bbal6n.mpg")   # from your dataset
if os.path.exists(test_path):
    test_video = tf.expand_dims(load_video(test_path), 0)
    pred = model.predict(test_video, verbose=0)
    decoded = tf.keras.backend.ctc_decode(
        pred, input_length=np.ones(pred.shape[0]) * pred.shape[1], greedy=True
    )[0][0].numpy()
    decoded_text = tf.strings.reduce_join(num_to_char(decoded)).numpy().decode('utf-8')
    decoded_text = "".join([c for c in decoded_text if c.isalnum() or c == " "])
    print("🗣️ Predicted text:", decoded_text)
else:
    print("⚠️ Test file not found:", test_path)


# ============================================================
# CELL 11 — Loss curve
# ============================================================
plt.figure(figsize=(8, 5))
plt.plot(history.history['loss'], label='Training Loss')
plt.plot(history.history['val_loss'], label='Validation Loss')
plt.title('LipNet Training & Validation Loss')
plt.xlabel('Epoch')
plt.ylabel('CTC Loss')
plt.legend()
plt.grid(True)
plt.show()


# ============================================================
# CELL 12 — Full test-set evaluation (CER / WER / exact match)
# ============================================================
def levenshtein(a, b):
    """Edit distance between two strings or two token lists."""
    if len(a) == 0: return len(b)
    if len(b) == 0: return len(a)
    a_seq, b_seq = list(a), list(b)
    n, m = len(a_seq), len(b_seq)
    dp = [[0] * (m + 1) for _ in range(n + 1)]
    for i in range(n + 1): dp[i][0] = i
    for j in range(m + 1): dp[0][j] = j
    for i in range(1, n + 1):
        for j in range(1, m + 1):
            cost = 0 if a_seq[i-1] == b_seq[j-1] else 1
            dp[i][j] = min(dp[i-1][j] + 1, dp[i][j-1] + 1, dp[i-1][j-1] + cost)
    return dp[n][m]


def ids_to_text(ids_np):
    ids = ids_np[ids_np != 0]
    if ids.size == 0:
        return ""
    chars = num_to_char(tf.constant(ids, dtype=tf.int64))
    return tf.strings.reduce_join(chars).numpy().decode('utf-8')


def decoded_row_to_text(decoded_row):
    arr = np.array(decoded_row, dtype=np.int64)
    arr = arr[arr >= 0]
    if arr.size == 0:
        return ""
    chars = num_to_char(tf.constant(arr, dtype=tf.int64))
    return tf.strings.reduce_join(chars).numpy().decode('utf-8')


print("Running evaluation over test set...")
results = []
total_cer = total_wer = 0.0
count = exact_match_count = 0
batch_idx = 0

for batch in test:
    frames_batch, aligns_batch = batch[0].numpy(), batch[1].numpy()
    B = frames_batch.shape[0]

    preds = model.predict(frames_batch, verbose=0)
    input_lengths = np.ones(preds.shape[0], dtype=np.int32) * preds.shape[1]
    decoded = tf.keras.backend.ctc_decode(preds, input_length=input_lengths,
                                          greedy=True)[0][0].numpy()

    for i in range(B):
        true_text = ids_to_text(aligns_batch[i])
        pred_text = decoded_row_to_text(decoded[i])

        cer = None if len(true_text) == 0 else \
            levenshtein(true_text, pred_text) / max(1, len(true_text))
        true_words, pred_words = true_text.split(), pred_text.split()
        wer = None if len(true_words) == 0 else \
            levenshtein(true_words, pred_words) / max(1, len(true_words))

        is_exact = (true_text.strip() == pred_text.strip())
        if cer is not None:
            total_cer += cer
            total_wer += (0.0 if wer is None else wer)
            count += 1
            exact_match_count += int(is_exact)

        results.append({
            "batch_idx": int(batch_idx), "sample_in_batch": int(i),
            "true": true_text, "pred": pred_text,
            "cer": "" if cer is None else float(cer),
            "wer": "" if wer is None else float(wer),
            "exact": bool(is_exact)
        })
    batch_idx += 1

mean_cer = (total_cer / count) * 100 if count else None
mean_wer = (total_wer / count) * 100 if count else None
exact_pct = (exact_match_count / count) * 100 if count else None

print("------- EVALUATION SUMMARY -------")
print(f"Samples evaluated : {count}")
print(f"Mean CER          : {mean_cer:.2f}%" if mean_cer is not None else "Mean CER: N/A")
print(f"Mean WER          : {mean_wer:.2f}%" if mean_wer is not None else "Mean WER: N/A")
print(f"Exact match       : {exact_pct:.2f}%" if exact_pct is not None else "Exact match: N/A")

worst = sorted([r for r in results if r["cer"] != ""],
               key=lambda r: -float(r["cer"]))[:15]
print("\nTop 15 worst predictions (by CER):")
for r in worst:
    print("-" * 80)
    print(f"Batch {r['batch_idx']} sample {r['sample_in_batch']}")
    print(" True:", r['true'])
    print(" Pred:", r['pred'])
    print(f" CER: {float(r['cer']):.3f}  WER: {float(r['wer']):.3f}  Exact: {r['exact']}")

out_csv = "/content/drive/MyDrive/lipnet_eval_results.csv"
with open(out_csv, "w", newline='', encoding='utf-8') as f:
    writer = csv.DictWriter(f, fieldnames=["batch_idx", "sample_in_batch",
                                           "true", "pred", "cer", "wer", "exact"])
    writer.writeheader()
    for r in results:
        writer.writerow(r)
print("\nSaved per-sample results to:", out_csv)


# ============================================================
# CELL 13 — Live webcam test (optional)
# ============================================================
from IPython.display import display, Javascript
from google.colab import output


def record_video(filename='webcam.mp4', duration=5):
    js = Javascript('''
    async function recordVideo(duration){
        const stream = await navigator.mediaDevices.getUserMedia({video: true});
        const recorder = new MediaRecorder(stream);
        let data = [];
        recorder.ondataavailable = event => data.push(event.data);
        recorder.start();
        await new Promise(r => setTimeout(r, duration * 1000));
        recorder.stop();
        await new Promise(r => recorder.onstop = r);
        const blob = new Blob(data, {type: 'video/mp4'});
        const arrayBuffer = await blob.arrayBuffer();
        return Array.from(new Uint8Array(arrayBuffer));
    }
    ''')
    display(js)
    data = output.eval_js('recordVideo({})'.format(duration))
    with open(filename, 'wb') as f:
        f.write(bytes(data))
    print("✅ Saved:", filename)


record_video('webcam.mp4', duration=5)

# crop_center=True because a webcam frame is not the GRID 720x288 layout
webcam = tf.expand_dims(load_video("webcam.mp4", crop_center=True), 0)
pred = model.predict(webcam, verbose=0)
decoded = tf.keras.backend.ctc_decode(
    pred, input_length=[pred.shape[1]], greedy=True)[0][0]
print("🗣️ Predicted text:",
      tf.strings.reduce_join(num_to_char(decoded[0])).numpy().decode())
