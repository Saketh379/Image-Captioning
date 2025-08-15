import tensorflow as tf
from tensorflow.keras.applications.inception_v3 import InceptionV3, preprocess_input
from tensorflow.keras.models import Model
from tensorflow.keras.preprocessing.image import load_img, img_to_array
import pickle
import os
from tqdm import tqdm
from configs import EncoderConfig

class Encoder:

    def __init__(self, cfg: EncoderConfig):
        self.cfg = cfg
        self.image_size = cfg.image_size
        if cfg.model_name.lower() == "inception-v3":
            base = InceptionV3(weights = 'imagenet')
            self.model = Model(inputs = base.input, outputs = base.get_layer('avg_pool').output)

    def extract_features(self):
        imgs_path = self.cfg.images_path
        features = {}
        for img_name in tqdm(os.listdir(imgs_path), desc = "Extracting Features"):
            img_path = os.path.join(imgs_path, img_name)
            feature = self.extract_single_feature(img_path)
            image_id = os.path.splitext(img_name)[0]
            features[image_id] = feature

        with open(self.cfg.features_path, "wb") as f:
            pickle.dump(features, f)

        print(f"\nFeatures extracted and saved to {self.cfg.features_path}")

    def extract_single_feature(self, img_path):
        image = load_img(img_path, target_size = self.image_size)
        image = img_to_array(image)
        image = image.reshape((1, image.shape[0], image.shape[1], image.shape[2]))
        image = preprocess_input(image)
        feature = self.model.predict(image, verbose = 0)
        return feature

if __name__ == "__main__":
    config = EncoderConfig()
    encoder = Encoder(config)
    encoder.extract_features()