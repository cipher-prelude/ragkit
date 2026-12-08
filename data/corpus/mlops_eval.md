# Evaluating RAG Systems

Evaluating a RAG system requires a golden dataset of questions paired with expected
answers and the identifiers of the documents that should be retrieved for each question.

Retrieval quality is measured with metrics such as hit at k, which checks whether a
relevant document appears in the top k results, and context precision, which measures the
fraction of retrieved chunks that are actually relevant. Answer quality is measured for
faithfulness, meaning the answer is grounded in the retrieved context, and for relevance
to the original question.

An LLM as a judge can score faithfulness and relevance, ideally backed by a deterministic
heuristic fallback so that the evaluation stays reproducible offline. A regression gate
fails the build when aggregate scores drop below configured thresholds, preventing quality
regressions from shipping to production.
