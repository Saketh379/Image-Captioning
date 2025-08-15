import pickle
import numpy as np
import tensorflow as tf
from tensorflow.keras.utils import to_categorical
from tensorflow.keras.models import Model
from tensorflow.keras.layers import Input, Dense, LSTM, Embedding, Dropout, add
from tensorflow.keras.preprocessing.sequence import pad_sequences
from configs import TrainerConfig

class Trainer:

    def __init__(self, cfg: TrainerConfig):
        self.cfg = cfg
        self.model = self.define_captioning_model()

    def define_captioning_model(self):
        input_features = Input(shape = (2048,), name = "image_features")
        fe_dropout = Dropout(0.5)(input_features)
        fe_dense = Dense(256, activation = 'relu')(fe_dropout)
        input_sequence = Input(shape = (self.cfg.preprocessor.max_length,), name = "text_sequence")
        seq_embedding = Embedding(self.cfg.preprocessor.vocab_size, 256, mask_zero = True)(input_sequence)
        seq_dropout = Dropout(0.5)(seq_embedding)
        seq_lstm = LSTM(256)(seq_dropout)
        decoder_combined = add([fe_dense, seq_lstm])
        decoder_dense = Dense(256, activation = 'relu')(decoder_combined)
        output = Dense(self.cfg.preprocessor.vocab_size, activation = 'softmax')(decoder_dense)
        model = Model(inputs = [input_features, input_sequence], outputs = output)
        model.compile(loss = 'categorical_crossentropy', optimizer = 'adam')
        model.summary()
        return model

    def load_preprocessed_data(self):
        with open(self.cfg.preprocessor.train_IDs, 'r') as f:
            train_image_ids = {line.strip().split('.')[0] for line in f if line.strip()}
        with open(self.cfg.preprocessor.cleaned_captions_path, 'rb') as f:
            captions = pickle.load(f)
        with open(self.cfg.preprocessor.tokenizer_path, 'rb') as f:
            tokenizer = pickle.load(f)
        with open(self.cfg.encoder.features_path, 'rb') as f:
            features = pickle.load(f)

        return train_image_ids, features, captions, tokenizer

    def data_generator(self, image_ids, features, captions, tokenizer, max_length, vocab_size, batch_size):
        X1, X2, y = [], [], []
        n = 0
        while True:
            for image_id in image_ids:
                n += 1
                image_feature = features[image_id][0]
                caption_list = captions[image_id]
                for caption in caption_list:
                    seq = tokenizer.texts_to_sequences([caption])[0]
                    for i in range(1, len(seq)):
                        in_seq, out_seq = seq[:i], seq[i]
                        in_seq = pad_sequences([in_seq], maxlen = max_length)[0]
                        out_seq = to_categorical([out_seq], num_classes = vocab_size)[0]
                        X1.append(image_feature)
                        X2.append(in_seq)
                        y.append(out_seq)
                
                if n == batch_size:
                    yield ((np.array(X1), np.array(X2)), np.array(y))
                    X1, X2, y = [], [], []
                    n = 0

    def train(self):
        train_ids, features, captions, tokenizer = self.load_preprocessed_data()
        generator_callable = lambda: self.data_generator(
            train_ids, features, captions, tokenizer, self.cfg.preprocessor.max_length,
            self.cfg.preprocessor.vocab_size, self.cfg.batch_size
        )
        output_signature = (
            (
                tf.TensorSpec(shape = (None, 2048), dtype = tf.float32),  
                tf.TensorSpec(shape = (None, self.cfg.preprocessor.max_length), dtype = tf.int32) 
            ),
            tf.TensorSpec(shape = (None, self.cfg.preprocessor.vocab_size), dtype = tf.float32)
        )
        train_dataset = tf.data.Dataset.from_generator(
            generator_callable,
            output_signature = output_signature
        )
        steps_per_epoch = len(train_ids) // self.cfg.batch_size
        print("Starting training...")
        self.model.fit(train_dataset, epochs = self.cfg.epochs, steps_per_epoch = steps_per_epoch, verbose = 1)
        self.model.save(self.cfg.model_path)
        print(f"Training completed. Model saved to {self.cfg.model_path}")

if __name__ == "__main__":
    config = TrainerConfig()
    trainer = Trainer(config)
    trainer.train()