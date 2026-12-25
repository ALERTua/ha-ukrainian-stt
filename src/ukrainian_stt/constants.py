"""Facts about the models that the main process needs without loading the models."""

SAMPLE_RATE = 16000
LANGUAGES = ("uk", "ru", "en")
PROGRAM_NAME = "ukrainian-stt"
# the name of the installed package, which differs from the Wyoming program name
DISTRIBUTION_NAME = "ha-ukrainian-stt"
MODEL_NAME = "w2v-bert-v6"
MODEL_OWNER = "speech-uk"
MODEL_URL = f"https://huggingface.co/{MODEL_OWNER}/{MODEL_NAME}"
# the models of the worker, in the order of a warm-up
MODEL_PARTS = ("detector", "acoustic", "language")
