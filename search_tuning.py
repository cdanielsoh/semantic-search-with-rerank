"""
Search tuning utilities for improving semantic search results.
"""

import re
import os
import boto3
from typing import List, Dict, Any, Tuple
from embeddings import generate_text_embeddings, generate_cohere_query_embedding

# Minimal core synonym mappings (only essential cross-language terms)
CORE_SYNONYMS = {
    # Only the most essential Korean-English translations
    '검은': 'black',
    '검정': 'black', 
    '검은색': 'black',
    '블랙': 'black',
    '흰색': 'white',
    '화이트': 'white',
    '하얀': 'white',
    '신발': 'shoes',
    '스니커즈': 'sneakers'
}

def normalize_query(query: str) -> str:
    """Normalize query text for consistent processing."""
    # Remove extra whitespace
    query = re.sub(r'\s+', ' ', query.strip())
    
    # Convert to lowercase for English parts (preserve Korean)
    normalized_parts = []
    for word in query.split():
        if re.match(r'^[a-zA-Z]+$', word):  # English word
            normalized_parts.append(word.lower())
        else:  # Korean or mixed
            normalized_parts.append(word)
    
    return ' '.join(normalized_parts)

def expand_query_with_synonyms(query: str) -> List[str]:
    """Minimal query expansion with only essential Korean-English translations."""
    expanded_queries = [query]
    
    # Only expand with core Korean-English translations
    words = query.split()
    
    for word in words:
        if word in CORE_SYNONYMS:
            synonym = CORE_SYNONYMS[word]
            new_query = query.replace(word, synonym)
            if new_query != query:
                expanded_queries.append(new_query)
    
    return expanded_queries

def calculate_attribute_match_score(query: str, metadata: Dict[str, Any]) -> float:
    """Calculate how well product attributes match the query using simple keyword matching."""
    query_lower = query.lower()
    score = 0.0
    
    # Get product text for matching
    product_text = (metadata.get('name', '') + ' ' + metadata.get('description', '')).lower()
    
    # Extract query words and expand with core synonyms
    query_words = set(query.split())
    expanded_words = set()
    
    for word in query_words:
        expanded_words.add(word.lower())
        if word in CORE_SYNONYMS:
            expanded_words.add(CORE_SYNONYMS[word].lower())
    
    # Simple direct text matching
    direct_matches = sum(1 for word in expanded_words if word in product_text)
    
    if direct_matches > 0:
        score = min(direct_matches * 0.2, 1.0)  # Each match worth 0.2, max 1.0
    
    return score

def _rerank_documents(query: str, documents: List[str], top_n: int, region: str = 'us-west-2') -> Dict:
    """Rerank documents using Cohere Rerank model via Bedrock"""
    bedrock_agent_runtime = boto3.client('bedrock-agent-runtime', region_name=region)
    model_package_arn = "arn:aws:bedrock:us-west-2::foundation-model/cohere.rerank-v3-5:0"
    
    # Prepare text sources for reranking
    text_sources = []
    for doc in documents:
        text_sources.append({
            "type": "INLINE",
            "inlineDocumentSource": {
                "type": "TEXT",
                "textDocument": {
                    "text": doc,
                }
            }
        })

    try:
        response = bedrock_agent_runtime.rerank(
            queries=[
                {
                    "type": "TEXT",
                    "textQuery": {
                        "text": query
                    }
                }
            ],
            sources=text_sources,
            rerankingConfiguration={
                "type": "BEDROCK_RERANKING_MODEL",
                "bedrockRerankingConfiguration": {
                    "numberOfResults": top_n,
                    "modelConfiguration": {
                        "modelArn": model_package_arn,
                    }
                }
            }
        )

        results = {
            "results": [
                {
                    "index": result['index'],
                    "relevance_score": result['relevanceScore'],
                } for result in response['results']
            ]
        }
        return results

    except Exception as e:
        print(f"Reranking error: {str(e)}")
        return {"results": []}

def hybrid_search_with_reranking(query: str, databases: Dict, embedding_model: str, n_results: int = 10, use_reranker: bool = False) -> Dict:
    """
    Perform hybrid search combining semantic similarity with attribute matching.
    """
    results = {}
    
    # Normalize query
    normalized_query = normalize_query(query)
    
    # Expand query with synonyms
    expanded_queries = expand_query_with_synonyms(normalized_query)
    
    try:
        # Generate embeddings for expanded queries
        query_embeddings = []
        for exp_query in expanded_queries[:3]:  # Use top 3 expanded queries
            if 'cohere' in embedding_model.lower():
                embedding = generate_cohere_query_embedding(exp_query, model_id=embedding_model)
            else:
                embedding = generate_text_embeddings(exp_query, model_id=embedding_model)
            query_embeddings.append(embedding)
        
        for metric, db in databases.items():
            all_candidates = {}
            
            # Search with each expanded query
            for i, query_embedding in enumerate(query_embeddings):
                db_results = db.query_similar(query_embedding, n_results=n_results * 2)
                
                if db_results.get("ids") and db_results["ids"][0]:
                    for j, (doc_id, metadata, distance) in enumerate(zip(
                        db_results["ids"][0], 
                        db_results["metadatas"][0], 
                        db_results["distances"][0]
                    )):
                        # Calculate base similarity score
                        if metric.lower() == "cosine":
                            similarity_score = 1 - distance
                        else:  # Euclidean
                            similarity_score = 1 / (1 + distance)
                        
                        # Calculate attribute match bonus
                        attribute_score = calculate_attribute_match_score(normalized_query, metadata)
                        
                        # Combine scores (weighted)
                        combined_score = (similarity_score * 0.6) + (attribute_score * 0.4)
                        
                        # Query expansion penalty (later queries get slight penalty)
                        combined_score *= (1.0 - i * 0.05)
                        
                        # Keep best score for each document
                        if doc_id not in all_candidates or combined_score > all_candidates[doc_id]['score']:
                            all_candidates[doc_id] = {
                                'metadata': metadata,
                                'score': combined_score,
                                'similarity_score': similarity_score,
                                'attribute_score': attribute_score,
                                'distance': distance
                            }
            
            # Sort by combined score and get more candidates for reranking
            rerank_candidates = n_results * 3 if use_reranker else n_results
            sorted_candidates = sorted(all_candidates.items(), key=lambda x: x[1]['score'], reverse=True)[:rerank_candidates]
            
            if sorted_candidates and use_reranker:
                # Apply Cohere reranker for final ranking
                documents = [f"{item[1]['metadata']['name']} {item[1]['metadata']['description']}" for item in sorted_candidates]
                rerank_results = _rerank_documents(normalized_query, documents, n_results)
                
                if rerank_results.get("results"):
                    # Reorder candidates based on reranker scores
                    reranked_candidates = []
                    for rerank_item in rerank_results["results"]:
                        original_idx = rerank_item["index"]
                        if original_idx < len(sorted_candidates):
                            candidate = sorted_candidates[original_idx]
                            # Update with reranker score
                            candidate[1]['reranker_score'] = rerank_item["relevance_score"]
                            # Combine original score with reranker score
                            candidate[1]['final_score'] = (candidate[1]['score'] * 0.5) + (rerank_item["relevance_score"] * 0.5)
                            reranked_candidates.append(candidate)
                    
                    final_candidates = reranked_candidates[:n_results]
                else:
                    # Fallback to original ranking if reranker fails
                    final_candidates = sorted_candidates[:n_results]
            else:
                final_candidates = sorted_candidates[:n_results]
            
            if final_candidates:
                results[metric] = {
                    'ids': [[item[0] for item in final_candidates]],
                    'metadatas': [[item[1]['metadata'] for item in final_candidates]],
                    'distances': [[item[1]['distance'] for item in final_candidates]],
                    'combined_scores': [[item[1].get('final_score', item[1]['score']) for item in final_candidates]],
                    'attribute_scores': [[item[1]['attribute_score'] for item in final_candidates]],
                    'reranker_scores': [[item[1].get('reranker_score', 0.0) for item in final_candidates]] if use_reranker else None
                }
            else:
                results[metric] = {'ids': [[]], 'metadatas': [[]], 'distances': [[]]}
                
    except Exception as e:
        print(f"Hybrid search error: {e}")
        return None
    
    return results