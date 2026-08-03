import os
import numpy as np
import cohere
 
API_KEY = os.environ.get("CO_API_KEY")
if not API_KEY:
    raise SystemExit(
        "Set your Cohere API key first: export CO_API_KEY='your-key-here'\n"
        "Get one free at https://dashboard.cohere.com/api-keys"
    )
 
co = cohere.Client(API_KEY)
 
# --- Sample dataset (swap in real headlines / Poliquicks-style data later) ---
HEADLINES = [
    "Senator accused of taking secret donations from lobbyists",
    "City council approves new affordable housing budget",
    "Governor blasted for 'reckless' handling of wildfire response",
    "Local election sees record voter turnout among young adults",
    "Mayor's office quietly rewrites zoning rules to favor developers",
    "State legislature passes bipartisan infrastructure bill",
    "Congressman slammed by critics over controversial vote on healthcare",
    "New policy aims to expand access to public transportation",
    "Whistleblower exposes shady campaign finance dealings in city hall",
    "School board votes to increase funding for after-school programs",
]
 
# small labeled set for the classifier: "loaded" (charged language) vs "neutral"
# NOTE: Cohere's Classify endpoint was retired Sept 2025, so instead of calling
# co.classify(), we build a lightweight nearest-centroid classifier ourselves
# directly on top of the raw Embed vectors.
LOADED_EXAMPLES = [
    "Senator accused of taking secret donations from lobbyists",
    "Governor blasted for 'reckless' handling of wildfire response",
    "Mayor's office quietly rewrites zoning rules to favor developers",
    "Whistleblower exposes shady campaign finance dealings in city hall",
    "Congressman slammed by critics over controversial vote on healthcare",
]
NEUTRAL_EXAMPLES = [
    "City council approves new affordable housing budget",
    "Local election sees record voter turnout among young adults",
    "State legislature passes bipartisan infrastructure bill",
    "New policy aims to expand access to public transportation",
    "School board votes to increase funding for after-school programs",
]
 
 
def cosine_sim(a, b):
    a, b = np.array(a), np.array(b)
    return np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b))
 
 
def semantic_search(query, top_k=3):
    # embed the query and all headlines using Cohere's embed-english-v3.0
    doc_embeds = co.embed(
        texts=HEADLINES,
        model="embed-english-v3.0",
        input_type="search_document",
    ).embeddings
 
    query_embed = co.embed(
        texts=[query],
        model="embed-english-v3.0",
        input_type="search_query",
    ).embeddings[0]
 
    scores = [cosine_sim(query_embed, doc) for doc in doc_embeds]
    ranked = sorted(zip(HEADLINES, scores), key=lambda x: x[1], reverse=True)
    return ranked[:top_k]
 
 
def classify_framing(headlines):
    """Nearest-centroid classifier built directly on Cohere Embed vectors.
 
    Cohere's Classify endpoint was retired in Sept 2025, so this recreates
    the same idea manually: embed a few labeled examples per class, average
    them into a "centroid" vector for that class, then label each new
    headline by whichever centroid it's closer to (cosine similarity).
    """
    loaded_embeds = co.embed(
        texts=LOADED_EXAMPLES, model="embed-english-v3.0", input_type="classification"
    ).embeddings
    neutral_embeds = co.embed(
        texts=NEUTRAL_EXAMPLES, model="embed-english-v3.0", input_type="classification"
    ).embeddings
 
    loaded_centroid = np.mean(loaded_embeds, axis=0)
    neutral_centroid = np.mean(neutral_embeds, axis=0)
 
    headline_embeds = co.embed(
        texts=headlines, model="embed-english-v3.0", input_type="classification"
    ).embeddings
 
    results = []
    for headline, embed in zip(headlines, headline_embeds):
        sim_loaded = cosine_sim(embed, loaded_centroid)
        sim_neutral = cosine_sim(embed, neutral_centroid)
        label = "loaded" if sim_loaded > sim_neutral else "neutral"
        confidence = round(abs(sim_loaded - sim_neutral), 3)
        results.append((headline, label, confidence))
    return results
 
 
if __name__ == "__main__":
    query = "campaign finance controversy"
    print(f"\n=== Semantic search for: '{query}' ===")
    for headline, score in semantic_search(query):
        print(f"  {score:.3f}  {headline}")
 
    print("\n=== Framing classification on all headlines ===")
    for headline, label, confidence in classify_framing(HEADLINES):
        print(f"  [{label:7s} {confidence:.2f}]  {headline}")
 