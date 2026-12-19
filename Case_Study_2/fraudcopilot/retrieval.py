"""Two SEPARATE lexical indexes (policy vs case notes), precision-first cutoff. Policy = one clause per chunk."""
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

MIN_SCORE, REL_CUTOFF = 0.12, 0.6


class Index:
    """mode='word' (default, used by the agent) or 'hybrid' = 0.5 * word TF-IDF + 0.5 * character n-gram TF-IDF
    (robust to morphology/typos: 'overseas'/'abroad' still miss, which is what the optional query rewrite is for)."""
    def __init__(self, docs, mode="word", min_score=MIN_SCORE):
        self.docs, self.mode, self.min_score = docs, mode, min_score
        self.vec = TfidfVectorizer(stop_words="english", ngram_range=(1, 2), sublinear_tf=True)
        self.mat = self.vec.fit_transform([t for _, t in docs])
        if mode == "hybrid":
            self.cvec = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), sublinear_tf=True)
            self.cmat = self.cvec.fit_transform([t for _, t in docs])

    def _scores(self, query):
        s = cosine_similarity(self.vec.transform([query]), self.mat)[0]
        if self.mode == "hybrid": s = 0.5 * s + 0.5 * cosine_similarity(self.cvec.transform([query]), self.cmat)[0]
        return s

    def search(self, query, k=3, allowed_ids=None):
        s = self._scores(query); MIN_SCORE = self.min_score
        hits = sorted(((float(s[i]), self.docs[i][0]) for i in range(len(self.docs))
                       if allowed_ids is None or self.docs[i][0] in allowed_ids), reverse=True)[:k]
        if not hits or hits[0][0] < MIN_SCORE: return []
        return [(i, round(sc, 3)) for sc, i in hits if sc >= MIN_SCORE and sc >= REL_CUTOFF * hits[0][0]]
