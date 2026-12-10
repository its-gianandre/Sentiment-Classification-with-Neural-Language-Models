# Assignment 2
# Gian Fernandez

"""Learned word embeddings, mean review vectors, and a small sentiment classifier."""

from collections import Counter
from pathlib import Path
import re

import torch
from torch import nn


# Split a review into lowercase words.
def tokenize(text):
    return re.findall(r"[a-z]+(?:'[a-z]+)?", text.lower())


# Assign IDs to common training words and reserve ID 0 for unknown words.
def build_vocabulary(texts, max_words=8000, min_count=2):
    counts = Counter(word for text in texts for word in tokenize(text))
    words = sorted((word for word, count in counts.items() if count >= min_count),
                   key=lambda word: (-counts[word], word))[:max_words - 1]
    return {word: index for index, word in enumerate(['<unk>'] + words)}


# Convert each review into word IDs, using 0 for unfamiliar words.
def encode_reviews(texts, vocabulary):
    return [[vocabulary.get(word, 0) for word in tokenize(text)] or [0] for text in texts]


# Combine word IDs into one tensor and mark where each review starts and ends.
def make_batch(reviews):
    tokens, offsets = [], [0]
    for review in reviews:
        tokens.extend(review)
        offsets.append(len(tokens))
    return torch.tensor(tokens, dtype=torch.long), torch.tensor(offsets, dtype=torch.long)


class ReviewClassifier(nn.Module):
    """Word embeddings -> mean -> 16 ReLU units -> negative/positive scores."""

    # Create the word embeddings and the two-layer sentiment classifier.
    def __init__(self, vocabulary_size, embedding_dim=32):
        super().__init__()
        self.embedding = nn.EmbeddingBag(vocabulary_size, embedding_dim, mode='mean',
                                         include_last_offset=True)
        self.output = nn.Sequential(nn.Linear(embedding_dim, 16), nn.ReLU(), nn.Linear(16, 2))
        nn.init.normal_(self.embedding.weight, mean=0, std=0.1)

    # Average each review's embeddings and calculate its two sentiment scores.
    def forward(self, tokens, offsets):
        return self.output(self.embedding(tokens, offsets))


# Calculate positive-review probabilities in batches without updating the model.
def positive_probabilities(network, reviews, batch_size=32):
    network.eval()
    probabilities = []
    with torch.no_grad():
        for start in range(0, len(reviews), batch_size):
            tokens, offsets = make_batch(reviews[start:start + batch_size])
            probabilities.extend(network(tokens, offsets).softmax(dim=1)[:, 1].tolist())
    return probabilities


class SavedModel:
    """Reload the trained network, vocabulary, and selected decision threshold."""

    # Load the saved vocabulary, decision threshold, and trained network weights.
    def __init__(self, folder):
        self.checkpoint = torch.load(Path(folder) / 'model.pt', map_location='cpu', weights_only=True)
        self.vocabulary = self.checkpoint['vocabulary']
        self.threshold = self.checkpoint['threshold']
        self.network = ReviewClassifier(len(self.vocabulary), self.checkpoint['embedding_dim'])
        self.network.load_state_dict(self.checkpoint['state_dict'])
        self.network.eval()

    # Encode new reviews and return their positive-class probabilities.
    def predict_proba(self, texts):
        return positive_probabilities(self.network, encode_reviews(texts, self.vocabulary))

    # Apply the saved threshold to produce negative (0) or positive (1) labels.
    def predict(self, texts):
        return [int(probability >= self.threshold) for probability in self.predict_proba(texts)]


if __name__ == '__main__':
    import argparse
    import pandas as pd

    parser = argparse.ArgumentParser(description='Predict with the saved embedding classifier.')
    parser.add_argument('input_csv')
    parser.add_argument('output_csv')
    args = parser.parse_args()
    data = pd.read_csv(args.input_csv)
    if not {'id', 'text'}.issubset(data.columns):
        parser.error('The input CSV must contain id and text columns.')
    model = SavedModel(Path(__file__).resolve().parent)
    pd.DataFrame({'id': data.id, 'predicted_label': model.predict(data.text.tolist())}).to_csv(
        args.output_csv, index=False)
    print(f'Saved {len(data)} predictions.')
