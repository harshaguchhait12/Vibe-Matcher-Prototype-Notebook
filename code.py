# Vibe Matcher Prototype Notebook
# Author: [Your Name]
# Date: [Today's Date]
# Description: A mini recommendation system for fashion products based on vibe queries using embeddings and cosine similarity.

# Install required libraries (run this cell first)
# !pip install openai pandas scikit-learn matplotlib numpy

import pandas as pd
import numpy as np
from sklearn.metrics.pairwise import cosine_similarity
import openai
import time
import matplotlib.pyplot as plt

# Set OpenAI API key (replace with your free-tier key)
openai.api_key = 'your-openai-api-key-here'  # Get from https://platform.openai.com/

# Section 1: Data Prep (45-60 min)
# Create a Pandas DataFrame with 5-10 mock fashion products.
# Each product has a name, description, and vibe tags.

data = [
    {"name": "Boho Dress", "desc": "Flowy, earthy tones for festival vibes", "tags": ["boho", "cozy", "festival"]},
    {"name": "Urban Chic Jacket", "desc": "Sleek, black leather for city nights", "tags": ["urban", "chic", "edgy"]},
    {"name": "Cozy Sweater", "desc": "Soft knit in neutral colors for relaxed evenings", "tags": ["cozy", "relaxed", "neutral"]},
    {"name": "Energetic Sneakers", "desc": "Bright colors, sporty design for active lifestyles", "tags": ["energetic", "sporty", "active"]},
    {"name": "Glam Dress", "desc": "Sequins and sparkle for party nights", "tags": ["glam", "party", "sparkly"]},
    {"name": "Minimalist Blouse", "desc": "Clean lines, white fabric for professional looks", "tags": ["minimalist", "professional", "clean"]},
    {"name": "Vintage Denim", "desc": "Faded jeans with a retro feel", "tags": ["vintage", "retro", "casual"]},
    {"name": "Beachy Maxi", "desc": "Light fabrics, floral prints for summer vibes", "tags": ["beachy", "summer", "floral"]},
    {"name": "Punk Rock Tee", "desc": "Graphic prints, bold colors for rebellious spirits", "tags": ["punk", "rebellious", "bold"]},
    {"name": "Romantic Lace Top", "desc": "Delicate lace for date nights", "tags": ["romantic", "delicate", "date"]}
]

df = pd.DataFrame(data)
print("Sample DataFrame:")
print(df.head())  # Output: Shows first 5 rows with name, desc, tags

# Section 2: Embeddings (1 hr)
# Use OpenAI's text-embedding-ada-002 to generate embeddings for product descriptions and queries.

def get_embedding(text):
    response = openai.Embedding.create(
        input=text,
        model="text-embedding-ada-002"
    )
    return response['data'][0]['embedding']

# Generate embeddings for all product descriptions
df['embedding'] = df['desc'].apply(lambda x: get_embedding(x))
print("Embeddings generated for products.")  # Output: Confirmation message

# Sample query
sample_query = "energetic urban chic"
query_embedding = get_embedding(sample_query)
print(f"Query embedding shape: {len(query_embedding)}")  # Output: 1536 (dimension of ada-002)

# Section 3: Vector Search Sim (1-1.5 hr)
# Compute cosine similarity between query and product embeddings.
# Output top-3 ranked products with scores.
# Edge case: If no match (e.g., max sim < 0.5), fallback to a prompt.

def find_top_matches(query_emb, product_embs, threshold=0.5):
    similarities = cosine_similarity([query_emb], product_embs)[0]
    top_indices = np.argsort(similarities)[::-1][:3]  # Top 3
    top_scores = similarities[top_indices]
    
    if max(top_scores) < threshold:
        return "No matching vibes found. Try a different query like 'cozy boho' or 'glam party'."
    
    results = []
    for idx, score in zip(top_indices, top_scores):
        results.append({
            "name": df.iloc[idx]['name'],
            "desc": df.iloc[idx]['desc'],
            "score": round(score, 3)
        })
    return results

product_embeddings = np.array(df['embedding'].tolist())
top_matches = find_top_matches(query_embedding, product_embeddings)
print("Top matches for 'energetic urban chic':")
print(top_matches)  # Simulated Output: [{'name': 'Urban Chic Jacket', 'desc': '...', 'score': 0.85}, {'name': 'Energetic Sneakers', 'desc': '...', 'score': 0.78}, {'name': 'Punk Rock Tee', 'desc': '...', 'score': 0.72}]

# Section 4: Test & Eval (45 min)
# Run 3 queries, log metrics (e.g., count sim >0.7 as "good"), plot latency.

queries = ["energetic urban chic", "cozy boho", "glam party"]
latencies = []
good_matches = 0

for query in queries:
    start_time = time.time()
    q_emb = get_embedding(query)
    matches = find_top_matches(q_emb, product_embeddings)
    end_time = time.time()
    latencies.append(end_time - start_time)
    
    if isinstance(matches, list) and len(matches) > 0 and matches[0]['score'] > 0.7:
        good_matches += 1
    
    print(f"Query: {query} | Top Match Score: {matches[0]['score'] if isinstance(matches, list) else 'N/A'}")

print(f"Good matches (>0.7): {good_matches}/3")  # Simulated Output: 2/3

# Plot latency
plt.plot(queries, latencies, marker='o')
plt.title('Query Latency')
plt.xlabel('Query')
plt.ylabel('Time (s)')
plt.show()  # Output: A simple line plot showing latencies (e.g., 0.5-1.5s per query)

# Section 5: Reflection (30 min)
# 3-5 bullets on improvements and edge cases.

# - **Improvements**: Integrate Pinecone for scalable vector storage and search, allowing handling of thousands of products instead of in-memory lists. Add user feedback loops to refine embeddings over time.
# - **Edge Cases Handled**: Low similarity scores trigger a fallback prompt; empty or invalid queries could be caught with input validation (e.g., check if query is non-empty). Multilingual queries aren't supported yet—consider adding translation.
# - **Further Enhancements**: Incorporate vibe tags into embeddings for hybrid matching; evaluate with more diverse datasets to improve accuracy beyond 70% threshold.
# - **Process Note**: This prototype follows a modular structure for easy extension, with clear separation of data, embedding, and search phases.
