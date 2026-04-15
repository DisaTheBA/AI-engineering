# %% imports
from gensim.models import Word2Vec
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.manifold import TSNE
from sklearn.cluster import KMeans
from sklearn.metrics import accuracy_score
from sklearn.metrics import confusion_matrix
import matplotlib.pyplot as plt
import pandas as pd
import numpy as np
import string

# %% load data
from datasets import load_dataset

dataset = load_dataset("stanfordnlp/imdb")
train_data = dataset["train"]
test_data = dataset["test"]

# %% data retrieval test
print(train_data[0])

# Task 1: Data preprocessing
# %% data preprocessing


def preprocess(text):
    # 1. Lowercase
    text = text.lower()

    # 2. Remove punctuation
    text = text.translate(str.maketrans('', '', string.punctuation))

    # 3. Split into words
    words = text.split()

    return words


processed_train = [preprocess(example["text"]) for example in train_data]

# %% check the processed data
print(processed_train[0][:20])

# Task 2: Train CBOW and Skip-gram models using gensim
# %% Train CBOW model

cbow_model = Word2Vec(
    sentences=processed_train,
    vector_size=100,
    window=5,
    min_count=5,
    workers=4,
    sg=0   # CBOW
)

# %% Train Skip-gram model
skipgram_model = Word2Vec(
    sentences=processed_train,
    vector_size=100,
    window=5,
    min_count=5,
    workers=4,
    sg=1   # Skip-gram
)

# Task 3 top 10 words most similar to "love" using cosine similarity
# %% cbow model
cbow_model.wv.most_similar("love", topn=10)

# %% skip-gram model
skipgram_model.wv.most_similar("love", topn=10)

# Task 4: Cosine similarity of two sentences, using cbow
# %%
# preprocess the sentences
s1 = preprocess("I love horror movies")
s2 = preprocess("Romantic comedies are so boring")

# compute sentence vectors by averaging word vectors


def sentence_vector(model, sentence):
    vectors = [model.wv[word] for word in sentence if word in model.wv]
    return np.mean(vectors, axis=0)


# compute sentence vectors
vec1 = sentence_vector(cbow_model, s1)
vec2 = sentence_vector(cbow_model, s2)

# compute cosine similarity
similarity = cosine_similarity([vec1], [vec2])
print(similarity)

# Task 5: why/why not two sentences have the same vector embeddings
# %%
# Yes, two sentences have the same vector embeddings
# This is because both sentences contain the same words: ['the','bit', 'man', 'dog']
# The word vectors for these words will be the same in both sentences.
# Leading to identical sentence vectors when averaged.

# Task 6: visualize  first 200 words embeddings using t-SNE
# %% get the first 200 words and their vectors from the cbow model
words = list(cbow_model.wv.index_to_key)[:200]
word_vectors = [cbow_model.wv[word] for word in words]

# Convert to NumPy array
word_vectors = np.array([cbow_model.wv[word] for word in words])

# apply t-SNE to reduce dimensions to 2D
tsne = TSNE(n_components=2, random_state=42, perplexity=30)
reduced = tsne.fit_transform(word_vectors)

# visualize the reduced embeddings
plt.figure(figsize=(12, 10))

# plot each word in the reduced space
for i, word in enumerate(words):
    x, y = reduced[i]
    plt.scatter(x, y)
    plt.text(x+0.01, y+0.01, word, fontsize=9)

plt.show()

# Task 7: Cluster two clusters using KMeans clustering
#  Then calculate the classification accuracy on the test set (positive and negative sentiment)
# %%
# preprocess the test data
processed_test = [preprocess(example["text"]) for example in test_data]

# compute sentence vectors for the test set
test_vectors = [
    sentence_vector(cbow_model, review)
    for review in processed_test
]

# apply KMeans clustering to the test vectors
kmeans = KMeans(n_clusters=2, random_state=42)
clusters = kmeans.fit_predict(test_vectors)

# get true labels from the test data
true_labels = [example["label"] for example in test_data]

# calculate accuracy by comparing clusters with true labels
accuracy1 = accuracy_score(true_labels, clusters)
accuracy2 = accuracy_score(true_labels, 1 - clusters)

print("Accuracy option 1:", accuracy1)
print("Accuracy option 2:", accuracy2)
print("Final Accuracy:", max(accuracy1, accuracy2))

# confusion matrix, does it make sense
# %%
best_clusters = clusters if accuracy1 > accuracy2 else 1 - clusters

cm = confusion_matrix(true_labels, best_clusters)
print(cm)
