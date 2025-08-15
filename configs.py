from dataclasses import dataclass, field

@dataclass
class TextPreprocessorConfig:
    captions_path: str = "Flicker8k_Dataset\captions.csv"
    train_IDs: str = "Flicker8k_Dataset\\train_ids.txt"
    tokenizer_path: str = "outputs\\tokenizer.pkl"
    cleaned_captions_path: str = "outputs\\cleaned_captions.pkl"
    vocab_size: int = 6247
    max_length: int = 24

@dataclass
class EncoderConfig:
    images_path: str = "Flicker8k_Dataset\Images"
    features_path: str = "outputs\\features.pkl"
    image_size: tuple = (299, 299)
    model_name: str = "inception-v3"

@dataclass
class TrainerConfig:
    preprocessor: TextPreprocessorConfig = field(default_factory = TextPreprocessorConfig)
    encoder: EncoderConfig = field(default_factory = EncoderConfig)
    epochs: int = 20
    batch_size: int = 64
    model_path: str = "outputs\\caption_model.keras"

@dataclass
class CaptionGenConfig:
    pretrained_model_path: str = "outputs\\caption_model.keras"
    tokenizer_path: str = "outputs\\tokenizer.pkl"
    features_path: str = "outputs\\features.pkl"
    captions_path: str = "outputs\\cleaned_captions.pkl"
    test_IDs: str = "Flicker8k_Dataset\\test_ids.txt"
    max_length: int = 24
    custom_image_path: str = None