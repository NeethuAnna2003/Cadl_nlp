# CADL4: Topic Modeling with LDA
import gensim
from gensim import corpora
from nltk.corpus import stopwords
import nltk
nltk.download('stopwords')

# Sample text corpus
corpus = [
    "Apple is developing new chips to improve performance in future iPhones.",
    "Amazon has launched a fresh grocery delivery service in New York.",
    "Google researchers are working on breakthroughs in quantum computing.",
    "Tesla is building more charging stations to support electric vehicles.",
    "Netflix is investing heavily in original movies and series production."
]


# Preprocessing
stop_words = stopwords.words('english')
texts = [[word.lower() for word in doc.split() if word.lower() not in stop_words] for doc in corpus]

# Dictionary and Corpus
dictionary = corpora.Dictionary(texts)
doc_term_matrix = [dictionary.doc2bow(text) for text in texts]

# LDA Model
lda_model = gensim.models.LdaModel(doc_term_matrix, num_topics=3, id2word=dictionary, passes=15)

# Print topics
print("🔹 Topics Identified")
for idx, topic in lda_model.print_topics(num_words=5):
    print(f"Topic {idx}: {topic}")

# Visualization with pyLDAvis
import pyLDAvis.gensim_models as gensimvis
import pyLDAvis

# Prepare visualization
vis = gensimvis.prepare(lda_model, doc_term_matrix, dictionary)

# Save to HTML file
pyLDAvis.save_html(vis, "lda_topics.html")
print("✅ LDA visualization saved to lda_topics.html. Open it in your browser.")
