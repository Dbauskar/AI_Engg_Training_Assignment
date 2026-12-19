"""Two SEPARATE lexical indexes (policy vs case notes), precision-first cutoff. Policy = one clause per chunk."""
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

MIN_SCORE, REL_CUTOFF = 0.12, 0.6


class Index:
    def __init__(self, docs):
        self.docs = docs
        self.vec = TfidfVectorizer(stop_words="english", ngram_range=(1, 2), sublinear_tf=True)
        self.mat = self.vec.fit_transform([t for _, t in docs])

    def search(self, query, k=3, allowed_ids=None):
        s = cosine_similarity(self.vec.transform([query]), self.mat)[0]
        hits = sorted(((float(s[i]), self.docs[i][0]) for i in range(len(self.docs))
                       if allowed_ids is None or self.docs[i][0] in allowed_ids), reverse=True)[:k]
        if not hits or hits[0][0] < MIN_SCORE: return []
        return [(i, round(sc, 3)) for sc, i in hits if sc >= MIN_SCORE and sc >= REL_CUTOFF * hits[0][0]]
