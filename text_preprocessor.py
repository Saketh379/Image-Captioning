import string
import pickle
import nltk
import pandas as pd
from nltk.tokenize.treebank import TreebankWordTokenizer
from nltk.stem import WordNetLemmatizer
from wordcloud import STOPWORDS
from tensorflow.keras.preprocessing.text import Tokenizer
from configs import TextPreprocessorConfig

class TextPreprocessor:

    def __init__(self, cfg: TextPreprocessorConfig):
        self.cfg = cfg
        self.tokenizer = TreebankWordTokenizer()
        self.inflectionReducer = WordNetLemmatizer()
        
    def load_captions(self, file_path):
        captions_map = {}
        df = pd.read_csv(file_path)
        df['image'] = df['image'].str.replace('.jpg', '', regex = False)
        for _, row in df.iterrows():
            if row['image'] not in captions_map: captions_map[row['image']] = []
            captions_map[row['image']].append(self.clean_caption(row['caption']))
        return captions_map

    def clean_caption(self, caption):
        cleaned_caption = caption.lower()
        cleaned_caption = self.tokenizer.tokenize(cleaned_caption)
        cleaned_caption = [
            token for token in cleaned_caption if token not in STOPWORDS and token not in string.punctuation
        ]
        cleaned_caption = [
            self.inflectionReducer.lemmatize(token) for token in cleaned_caption
        ]
        cleaned_caption = " ".join(cleaned_caption)
        return f"<start> {cleaned_caption} <end>"

    def prepare_text_data(self):
        captions_map = self.load_captions(self.cfg.captions_path)

        train_img_IDs = []
        with open(self.cfg.train_IDs, 'r') as f:
            for line in f:
                train_img_IDs.append(line[:-5])

        train_captions = []
        for img_id, caption_list in captions_map.items():
            if img_id in train_img_IDs: train_captions.extend(caption_list)
        print(f"Total training captions: {len(train_captions)}")

        tokenizer = Tokenizer()
        tokenizer.fit_on_texts(train_captions)

        self.cfg.vocab_size = len(tokenizer.word_index) + 1
        all_sequences = tokenizer.texts_to_sequences(train_captions)
        self.cfg.max_length = max(len(seq) for seq in all_sequences)

        print(f"Vocabulary Size: {self.cfg.vocab_size}")
        print(f"Maximum Caption Length: {self.cfg.max_length}")

        with open(self.cfg.tokenizer_path, "wb") as f:
            pickle.dump(tokenizer, f)
        
        with open(self.cfg.cleaned_captions_path, "wb") as f:
            pickle.dump(captions_map, f)

        print(f"Tokenizer saved to {self.cfg.tokenizer_path}")
        print(f"Cleaned captions saved to {self.cfg.cleaned_captions_path}")

if __name__ == "__main__":
    config = TextPreprocessorConfig()
    txt_processor = TextPreprocessor(config)
    txt_processor.prepare_text_data()