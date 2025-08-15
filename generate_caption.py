import pickle
import numpy as np
import tensorflow as tf
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing.sequence import pad_sequences
from nltk.translate.bleu_score import corpus_bleu
from keras.utils import custom_object_scope
from keras.layers import Layer
from tqdm import tqdm
from encoder import Encoder
from configs import CaptionGenConfig, EncoderConfig

class CaptionGenerator(Encoder):

    def __init__(self, cfg: CaptionGenConfig):
        Encoder.__init__(self, EncoderConfig())
        self.cfg = cfg
        self.caption_model = load_model(cfg.pretrained_model_path)
        with open(cfg.tokenizer_path, 'rb') as f:
            self.tokenizer = pickle.load(f)

    def word_for_id(self, integer, tokenizer):
        for word, index in tokenizer.word_index.items():
            if index == integer:
                return word
        return None

    def generate_caption(self, feature, max_length):
        in_text = '<start>'
        for _ in range(max_length):
            sequence = self.tokenizer.texts_to_sequences([in_text])[0]
            sequence = pad_sequences([sequence], maxlen = max_length)
            yhat = self.caption_model.predict([feature, sequence], verbose = 0)
            yhat = np.argmax(yhat)
            word = self.word_for_id(yhat, self.tokenizer)
            if word is None:
                break
            in_text += ' ' + word
            if word == '<end>':
                break
        final_caption = in_text.replace('<start>', '').replace('<end>', '').strip()
        return final_caption

    def evaluate(self):
        if self.cfg.custom_image_path is None:
            with open(self.cfg.features_path, 'rb') as f:
                features = pickle.load(f)
            with open(self.cfg.captions_path, 'rb') as f:
                captions = pickle.load(f)
            with open(self.cfg.test_IDs, 'r') as f:
                test_image_ids = {line.strip().split('.')[0] for line in f if line.strip()}
            actual, predicted = [], []
            for image_id in tqdm(test_image_ids, desc = "Evaluating BLEU Score"):
                actual.append([caption.split() for caption in captions[image_id]])
                generated_caption = self.generate_caption(features[image_id], self.cfg.max_length)
                predicted.append(generated_caption.split())
            print('BLEU-1: %f' % corpus_bleu(actual, predicted, weights = (1.0, 0, 0, 0)))
            print('BLEU-2: %f' % corpus_bleu(actual, predicted, weights = (0.5, 0.5, 0, 0)))
            print('BLEU-3: %f' % corpus_bleu(actual, predicted, weights = (0.33, 0.33, 0.33, 0)))
            print('BLEU-4: %f' % corpus_bleu(actual, predicted, weights = (0.25, 0.25, 0.25, 0.25)))
        else:
            img_path = self.cfg.custom_image_path
            feature = self.extract_single_feature(img_path)
            caption = self.generate_caption(feature, self.cfg.max_length)
            print(f"Generated Caption: {caption}")

if __name__ == "__main__":
    config = CaptionGenConfig()
    cap_gen = CaptionGenerator(config)
    cap_gen.evaluate()
    '''
    BLEU-1: 0.089083
    BLEU-2: 0.044357
    BLEU-3: 0.021506
    BLEU-4: 0.008918
    '''