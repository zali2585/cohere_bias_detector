Political Headline Semantic Search + Framing Classifier

A small NLP project using Cohere's Embed v3 API to explore two things:

Semantic search over political headlines — finding results by meaning, not keyword overlap
Framing classification — flagging whether a headline uses loaded/emotionally charged language vs. neutral language, built manually on top of raw embeddings

This project connects to my broader interest in bias detection in political text, an area I've also worked in through Poliquicks (NLP-based political transparency analysis).

What it does

Semantic search: Given a query like "campaign finance controversy", the script embeds both the query and a set of sample headlines using Cohere's embed-english-v3.0 model, then ranks headlines by cosine similarity. This surfaces relevant results even when there's no direct keyword overlap between the query and the headline.

Framing classifier: Cohere's dedicated Classify endpoint was retired in September 2025, so instead of calling a pre-built classifier, this project reproduces the same idea manually:

Embed a small set of labeled example headlines ("loaded" vs. "neutral")
Average each group into a class "centroid" vector
Classify new headlines by whichever centroid they're closer to (cosine similarity)
Why Cohere specifically

Cohere's Embed v3 API uses an input_type parameter (search_document, search_query, classification) that changes how the model weights an embedding depending on its role. This is what makes short-query-to-long-document semantic matching work well — it's a retrieval-first design choice that reflects Cohere's focus on enterprise search and RAG, rather than embeddings as a byproduct of a general chat model.

Setup
bash
pip3 install cohere numpy
export CO_API_KEY="your-key-here"   # free trial key: https://dashboard.cohere.com/api-keys
python3 headline_bias_search.py
Example output
=== Semantic search for: 'campaign finance controversy' ===
  0.495  Whistleblower exposes shady campaign finance dealings in city hall
  0.474  Senator accused of taking secret donations from lobbyists
  0.370  Congressman slammed by critics over controversial vote on healthcare

=== Framing classification on all headlines ===
  [loaded  0.46]  Senator accused of taking secret donations from lobbyists
  [neutral 0.35]  City council approves new affordable housing budget
  [loaded  0.34]  Governor blasted for 'reckless' handling of wildfire response
  [neutral 0.30]  Local election sees record voter turnout among young adults
  [loaded  0.20]  Mayor's office quietly rewrites zoning rules to favor developers
  [neutral 0.28]  State legislature passes bipartisan infrastructure bill
  [loaded  0.35]  Congressman slammed by critics over controversial vote on healthcare
  [neutral 0.39]  New policy aims to expand access to public transportation
  [loaded  0.34]  Whistleblower exposes shady campaign finance dealings in city hall
  [neutral 0.40]  School board votes to increase funding for after-school programs

All 10 headlines were classified correctly (10/10) using only a nearest-centroid comparison over Cohere Embed vectors — no dedicated classification model or fine-tuning involved.

Notes / next steps
Not deployed; built as a focused exploration of Cohere's Embed API
Potential extension: swap in Cohere's Rerank endpoint to re-score the initial search results
