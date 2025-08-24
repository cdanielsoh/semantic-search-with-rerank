#!/usr/bin/env python3
"""
Streamlit interface for multilingual semantic search demonstration.
"""

import streamlit as st
import pandas as pd
from embeddings import generate_text_embeddings, generate_cohere_query_embedding
from vector_db import VectorDatabase
from demo import (
    COLORS, FABRICS, BRANDS, PRODUCT_TYPES, 
    generate_product_catalog
)
from search_tuning import hybrid_search_with_reranking

# Configure Streamlit page
st.set_page_config(
    page_title="Multilingual Semantic Search Demo",
    page_icon="🔍",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Configure Streamlit page styling
st.markdown("""
<style>
    .stExpander > div:first-child {
        background-color: #f8f9fa;
    }
</style>
""", unsafe_allow_html=True)

def initialize_databases(embedding_model="amazon.titan-embed-text-v2:0"):
    """Initialize both cosine and Euclidean databases."""
    products = generate_product_catalog()
    
    databases = {}
    
    # Clear any existing ChromaDB cache
    if 'databases' in st.session_state:
        del st.session_state['databases']
    
    # Create model-specific collection name (ChromaDB compatible)
    model_suffix = embedding_model.replace('.', '_').replace(':', '_').replace('-', '_')
    
    for metric in ["cosine", "euclidean"]:
        try:
            db = VectorDatabase(
                collection_name=f"multilingual_products_{model_suffix}",
                similarity_metric=metric
            )
            
            # Only reset if collection has no data or force refresh
            force_rebuild = st.session_state.get('force_rebuild', False)
            if db.collection.count() == 0 or force_rebuild:
                st.info(f"Populating {metric} database with {embedding_model}...")
                
                # Add products to database
                for i, product in enumerate(products):
                    searchable_text = f"{product['name']} {product['description']}"
                    
                    try:
                        # Use the selected embedding model
                        embedding = generate_text_embeddings(searchable_text, model_id=embedding_model)
                        metadata = {
                            "product_id": product["id"],
                            "name": product["name"],
                            "description": product["description"],
                            "color": product["attributes"]["color"],
                            "fabric": product["attributes"]["fabric"],
                            "brand": product["attributes"]["brand"],
                            "type": product["attributes"]["type"],
                            "embedding_model": embedding_model
                        }
                        db.add_embedding(embedding, metadata, doc_id=product["id"])
                        
                        # Show progress
                        if (i + 1) % 5 == 0:
                            st.info(f"Added {i + 1}/{len(products)} products to {metric} database")
                            
                    except Exception as e:
                        st.error(f"Error processing {product['id']} in {metric} database: {e}")
            else:
                st.info(f"{metric.title()} database already populated with {db.collection.count()} products")
            
            databases[metric] = db
            
        except Exception as e:
            st.error(f"Error initializing {metric} database: {e}")
            continue
    
    # Clear force rebuild flag after use
    if 'force_rebuild' in st.session_state:
        del st.session_state['force_rebuild']
    
    return databases, products

def search_products(query, databases, embedding_model, n_results=5, use_reranker=False):
    """Search products using both similarity metrics with optional reranking."""
    results = {}
    
    try:
        # Use appropriate query embedding function based on model
        if 'cohere' in embedding_model.lower():
            query_embedding = generate_cohere_query_embedding(query, model_id=embedding_model)
        else:
            query_embedding = generate_text_embeddings(query, model_id=embedding_model)
        
        for metric, db in databases.items():
            # Get more results if we're going to rerank
            search_count = n_results * 3 if use_reranker else n_results
            db_results = db.query_similar(query_embedding, n_results=search_count)
            
            if use_reranker and db_results.get("ids") and db_results["ids"][0]:
                # Apply reranker to basic semantic search results
                from search_tuning import _rerank_documents
                
                # Prepare documents for reranking
                documents = []
                for metadata in db_results["metadatas"][0]:
                    doc_text = f"{metadata['name']} {metadata['description']}"
                    documents.append(doc_text)
                
                # Get reranked results
                rerank_results = _rerank_documents(query, documents, n_results)
                
                if rerank_results.get("results"):
                    # Reorder based on reranker scores
                    reranked_data = {"ids": [[]], "metadatas": [[]], "distances": [[]], "reranker_scores": [[]]}
                    
                    for rerank_item in rerank_results["results"]:
                        original_idx = rerank_item["index"]
                        if original_idx < len(db_results["ids"][0]):
                            reranked_data["ids"][0].append(db_results["ids"][0][original_idx])
                            reranked_data["metadatas"][0].append(db_results["metadatas"][0][original_idx])
                            reranked_data["distances"][0].append(db_results["distances"][0][original_idx])
                            reranked_data["reranker_scores"][0].append(rerank_item["relevance_score"])
                    
                    results[metric] = reranked_data
                else:
                    # Fallback to original results if reranker fails
                    results[metric] = db_results
            else:
                results[metric] = db_results
            
    except Exception as e:
        st.error(f"Search error: {e}")
        return None
    
    return results

def display_search_results(results, metric_name, is_hybrid=False):
    """Display search results for a specific metric."""
    if not results or not results.get("ids") or not results["ids"][0]:
        st.write("No results found.")
        return
    
    # Check if we have enhanced scores from hybrid search
    has_combined_scores = "combined_scores" in results and results["combined_scores"][0]
    has_attribute_scores = "attribute_scores" in results and results["attribute_scores"][0]
    has_reranker_scores = "reranker_scores" in results and results["reranker_scores"] and results["reranker_scores"][0]
    
    for i in range(min(len(results["ids"][0]), len(results["metadatas"][0]), len(results["distances"][0]))):
        doc_id = results["ids"][0][i]
        metadata = results["metadatas"][0][i]
        distance = results["distances"][0][i]
        
        # Calculate similarity score
        if metric_name.lower() == "cosine":
            similarity_score = 1 - distance
        else:  # Euclidean
            similarity_score = 1 / (1 + distance)
        
        # Get enhanced scores if available
        combined_score = results["combined_scores"][0][i] if has_combined_scores else similarity_score
        attribute_score = results["attribute_scores"][0][i] if has_attribute_scores else 0.0
        reranker_score = results["reranker_scores"][0][i] if has_reranker_scores else 0.0
        
        # Create expandable result card with appropriate score
        display_score = combined_score if is_hybrid and has_combined_scores else similarity_score
        score_type = "Combined" if is_hybrid and has_combined_scores else "Similarity"
        
        # Show reranker score in title if available (for basic semantic search with reranker)
        if has_reranker_scores and reranker_score > 0 and not is_hybrid:
            score_type = "Reranked"
            display_score = reranker_score
        
        with st.expander(f"#{i+1} - {metadata['name']} ({score_type}: {display_score:.3f})"):
            col1, col2 = st.columns([3, 1])
            
            with col1:
                st.write(f"**Description:** {metadata['description']}")
                st.write(f"**Product ID:** {metadata['product_id']}")
                
                # Show query relevance explanation for hybrid search
                if is_hybrid and has_attribute_scores:
                    if attribute_score > 0.3:
                        st.success(f"🎯 Strong attribute match (Score: {attribute_score:.3f})")
                    elif attribute_score > 0.1:
                        st.info(f"🔍 Partial attribute match (Score: {attribute_score:.3f})")
                    else:
                        st.caption(f"📝 Semantic similarity only (Attribute: {attribute_score:.3f})")
            
            with col2:
                if is_hybrid and has_combined_scores:
                    st.metric("Combined Score", f"{combined_score:.3f}")
                    st.caption(f"Semantic: {similarity_score:.3f}")
                    st.caption(f"Attribute: {attribute_score:.3f}")
                    if has_reranker_scores and reranker_score > 0:
                        st.caption(f"🎯 Reranker: {reranker_score:.3f}")
                elif has_reranker_scores and reranker_score > 0:
                    st.metric("Reranker Score", f"{reranker_score:.3f}")
                    st.caption(f"Original Similarity: {similarity_score:.3f}")
                else:
                    st.metric("Similarity", f"{similarity_score:.3f}")
                
                # Display attributes as colored badges
                attrs = [
                    f"🎨 {metadata.get('color', 'unknown')}",
                    f"🧵 {metadata.get('fabric', 'unknown')}",
                    f"🏷️ {metadata.get('brand', 'unknown')}",
                    f"👕 {metadata.get('type', 'unknown')}"
                ]
                for attr in attrs:
                    st.caption(attr)

def main():
    """Main Streamlit application."""
    
    # Header
    st.title("🔍 Multilingual Semantic Search Demo")
    st.markdown("""
    Demonstrate semantic search across **5 colors**, **5 fabrics**, **5 brands**, and **5 product types** 
    with multilingual aliases in Korean and English. Compare **Cosine Similarity** vs **Euclidean Distance**.
    """)
    
    # Sidebar configuration
    st.sidebar.header("🛠️ Configuration")
    
    # Embedding model selection
    embedding_models = {
        "Amazon Titan v2": "amazon.titan-embed-text-v2:0",
        "Cohere Multilingual v3": "cohere.embed-multilingual-v3"
    }
    
    selected_model_name = st.sidebar.selectbox(
        "🤖 Embedding Model", 
        options=list(embedding_models.keys()),
        help="Choose the embedding model for semantic search"
    )
    selected_model = embedding_models[selected_model_name]
    
    # Model info
    if 'cohere' in selected_model.lower():
        st.sidebar.info("🌍 Cohere Multilingual v3: Optimized for multilingual semantic search")
    else:
        st.sidebar.info("⚡ Amazon Titan v2: Fast, high-quality text embeddings")
    
    # Reset databases button
    if st.sidebar.button("🔄 Reset Databases", help="Clear and rebuild vector databases"):
        # Clear ChromaDB data and session state
        import shutil
        try:
            # Clear the physical database files
            shutil.rmtree("./chroma_db", ignore_errors=True)
            
            # Clear Streamlit session state
            for key in list(st.session_state.keys()):
                del st.session_state[key]
            
            # Clear any cached functions
            st.cache_data.clear()
            st.cache_resource.clear()
            
            st.sidebar.success("Databases cleared! Page will refresh...")
            st.rerun()
        except Exception as e:
            st.sidebar.error(f"Error clearing databases: {e}")
    
    # Force rebuild button (alternative)
    if st.sidebar.button("🔨 Force Rebuild", help="Force rebuild databases even if they exist"):
        st.session_state['force_rebuild'] = True
        st.rerun()
    
    # Number of results
    n_results = st.sidebar.slider("Number of results", 1, 10, 5)
    
    # Similarity metrics to compare
    compare_metrics = st.sidebar.checkbox("Compare both metrics", value=True)
    
    # Search method selection
    st.sidebar.header("🔍 Search Method")
    search_method = st.sidebar.radio(
        "Choose search approach:",
        ["Basic Semantic Search", "Enhanced Hybrid Search", "Hybrid + Reranker Comparison"],
        index=1,
        help="Compare different search approaches including Cohere's reranker"
    )
    
    # Reranker option for Basic and Hybrid search
    if search_method in ["Basic Semantic Search", "Enhanced Hybrid Search"]:
        use_reranker = st.sidebar.checkbox("🎯 Enable Cohere Reranker", value=False, 
                                         help="Apply Cohere's reranker for improved result ordering")
    else:
        use_reranker = False
    
    # Initialize databases
    with st.spinner(f"🔧 Initializing databases with {selected_model_name}..."):
        databases, products = initialize_databases(embedding_model=selected_model)
    
    # Display product statistics
    col1, col2, col3, col4, col5 = st.columns(5)
    with col1:
        st.metric("Total Products", len(products))
    with col2:
        st.metric("Colors", len(COLORS))
    with col3:
        st.metric("Fabrics", len(FABRICS))
    with col4:
        st.metric("Languages", "2 (KO/EN)")
    with col5:
        st.metric("Model", selected_model_name.split()[0])
    
    # Search interface
    st.header("🔍 Search Products")
    
    # Search input
    query = st.text_input(
        "Enter your search query:", 
        value="",
        placeholder="Try: 흰색, White, silk dress, 레더 자켓, premium..."
    )
    
    if query:
        # Show query info for enhanced search methods
        if search_method in ["Enhanced Hybrid Search", "Hybrid + Reranker Comparison"]:              
            with st.expander("🔍 Search Method Info", expanded=False):
                if search_method == "Enhanced Hybrid Search":
                    st.info("🔍 **Enhanced Hybrid Search** combines semantic similarity with simple attribute matching for better results.")
                else:
                    st.info("🎯 **Reranker Comparison** shows results with and without Cohere's reranker applied.")
        
        # Execute search based on method
        if search_method == "Hybrid + Reranker Comparison":
            with st.spinner(f"🔍 Searching '{query}' - comparing with and without reranker..."):
                # Get results without reranker
                search_results_no_rerank = hybrid_search_with_reranking(query, databases, selected_model, n_results, use_reranker=False)
                # Get results with reranker
                search_results_with_rerank = hybrid_search_with_reranking(query, databases, selected_model, n_results, use_reranker=True)
        else:
            with st.spinner(f"🔍 Searching for '{query}' using {selected_model_name} ({search_method})..."):
                if search_method == "Enhanced Hybrid Search":
                    search_results = hybrid_search_with_reranking(query, databases, selected_model, n_results, use_reranker)
                else:
                    search_results = search_products(query, databases, selected_model, n_results, use_reranker)
        
        # Handle different search method results
        if search_method == "Hybrid + Reranker Comparison":
            # Reranker comparison view
            if search_results_no_rerank and search_results_with_rerank:
                st.header("🎯 Reranker Comparison Results")
                
                # Choose metric for comparison
                metric_for_comparison = st.selectbox("Choose metric for reranker comparison:", ["cosine", "euclidean"])
                
                col1, col2 = st.columns(2)
                
                with col1:
                    st.subheader("🔍 Without Reranker")
                    st.caption("Hybrid search with semantic + attribute matching")
                    display_search_results(search_results_no_rerank.get(metric_for_comparison), metric_for_comparison, True)
                
                with col2:
                    st.subheader("🎯 With Cohere Reranker")
                    st.caption("Hybrid search + Cohere Rerank v3.5")
                    display_search_results(search_results_with_rerank.get(metric_for_comparison), metric_for_comparison, True)
                
                # Reranker impact analysis
                st.header("📊 Reranker Impact Analysis")
                
                no_rerank_results = search_results_no_rerank.get(metric_for_comparison, {})
                with_rerank_results = search_results_with_rerank.get(metric_for_comparison, {})
                
                if (no_rerank_results.get("ids") and no_rerank_results["ids"][0] and
                    with_rerank_results.get("ids") and with_rerank_results["ids"][0]):
                    
                    # Create comparison DataFrame
                    comparison_data = []
                    
                    for i in range(min(len(no_rerank_results["ids"][0]), len(with_rerank_results["ids"][0]))):
                        no_rerank_id = no_rerank_results["ids"][0][i]
                        with_rerank_id = with_rerank_results["ids"][0][i]
                        
                        no_rerank_score = no_rerank_results["combined_scores"][0][i] if "combined_scores" in no_rerank_results else 0
                        with_rerank_score = with_rerank_results["combined_scores"][0][i] if "combined_scores" in with_rerank_results else 0
                        reranker_score = with_rerank_results["reranker_scores"][0][i] if "reranker_scores" in with_rerank_results and with_rerank_results["reranker_scores"] else 0
                        
                        comparison_data.append({
                            "Rank": i + 1,
                            "Without Reranker": no_rerank_results["metadatas"][0][i]["name"],
                            "No-Rerank Score": f"{no_rerank_score:.3f}",
                            "With Reranker": with_rerank_results["metadatas"][0][i]["name"],
                            "Final Score": f"{with_rerank_score:.3f}",
                            "Reranker Score": f"{reranker_score:.3f}",
                            "Same Result": "✅" if no_rerank_id == with_rerank_id else "❌"
                        })
                    
                    df = pd.DataFrame(comparison_data)
                    st.dataframe(df, use_container_width=True)
                    
                    # Calculate reranker effectiveness
                    same_results = sum(1 for row in comparison_data if row["Same Result"] == "✅")
                    agreement_pct = (same_results / len(comparison_data)) * 100
                    st.metric("Result Agreement", f"{agreement_pct:.1f}%")
                    
                    if agreement_pct < 80:
                        st.success("🎯 Reranker significantly changed result ordering!")
                    else:
                        st.info("🔍 Reranker made minor adjustments to ranking.")
        
        elif 'search_results' in locals() and search_results:
            if compare_metrics:
                # Side-by-side comparison
                col1, col2 = st.columns(2)
                
                is_hybrid = search_method == "Enhanced Hybrid Search"
                
                with col1:
                    st.subheader("📐 Cosine Similarity")
                    caption = "Enhanced with attribute matching" if is_hybrid else "Measures angle between vectors (0-1, higher = more similar)"
                    st.caption(caption)
                    display_search_results(search_results.get("cosine"), "cosine", is_hybrid)
                
                with col2:
                    st.subheader("📏 Euclidean Distance")
                    caption = "Enhanced with attribute matching" if is_hybrid else "Measures straight-line distance (lower distance = more similar)"
                    st.caption(caption)
                    display_search_results(search_results.get("euclidean"), "euclidean", is_hybrid)
                
                # Comparison analysis
                st.header("📊 Metric Comparison Analysis")
                
                cosine_results = search_results.get("cosine")
                euclidean_results = search_results.get("euclidean")
                
                if (cosine_results and cosine_results.get("ids") and cosine_results["ids"][0] and
                    euclidean_results and euclidean_results.get("ids") and euclidean_results["ids"][0]):
                    
                    # Create comparison DataFrame
                    comparison_data = []
                    
                    for i in range(min(len(cosine_results["ids"][0]), len(euclidean_results["ids"][0]))):
                        cosine_id = cosine_results["ids"][0][i]
                        euclidean_id = euclidean_results["ids"][0][i]
                        
                        cosine_score = 1 - cosine_results["distances"][0][i]
                        euclidean_score = 1 / (1 + euclidean_results["distances"][0][i])
                        
                        comparison_data.append({
                            "Rank": i + 1,
                            "Cosine Product": cosine_results["metadatas"][0][i]["name"],
                            "Cosine Score": f"{cosine_score:.3f}",
                            "Euclidean Product": euclidean_results["metadatas"][0][i]["name"],
                            "Euclidean Score": f"{euclidean_score:.3f}",
                            "Same Result": "✅" if cosine_id == euclidean_id else "❌"
                        })
                    
                    df = pd.DataFrame(comparison_data)
                    st.dataframe(df, use_container_width=True)
                    
                    # Calculate agreement percentage
                    same_results = sum(1 for row in comparison_data if row["Same Result"] == "✅")
                    agreement_pct = (same_results / len(comparison_data)) * 100
                    st.metric("Result Agreement", f"{agreement_pct:.1f}%")
            
            else:
                # Single metric view
                metric = st.selectbox("Choose similarity metric:", ["cosine", "euclidean"])
                is_hybrid = search_method == "Enhanced Hybrid Search"
                method_desc = "Enhanced with attribute matching" if is_hybrid else "Similarity" if metric == 'cosine' else 'Distance'
                st.subheader(f"Results using {metric.title()} {method_desc}")
                display_search_results(search_results.get(metric), metric, is_hybrid)
    
    # Product catalog viewer
    with st.expander("📋 View Complete Product Catalog"):
        df_products = pd.DataFrame([
            {
                "ID": p["id"],
                "Name": p["name"],
                "Description": p["description"],
                "Color": p["attributes"]["color"],
                "Fabric": p["attributes"]["fabric"],
                "Brand": p["attributes"]["brand"],
                "Type": p["attributes"]["type"]
            }
            for p in products
        ])
        st.dataframe(df_products, use_container_width=True)
    
    # Information section
    st.header("ℹ️ About This Demo")
    st.markdown(f"""
    This demo showcases semantic search capabilities using **{selected_model_name}** with:
    
    - **25 diverse products** generated from combinations of attributes
    - **Multilingual support** for Korean and English terms
    - **Two embedding models** for comparison:
        - **Amazon Titan v2**: Fast, high-quality text embeddings (1024 dimensions)
        - **Cohere Multilingual v3**: Specialized for multilingual semantic search (1024 dimensions)
    - **Two similarity metrics** for comparison:
        - **Cosine Similarity**: Measures the angle between vectors (good for high-dimensional data)
        - **Euclidean Distance**: Measures straight-line distance between points
    - **ChromaDB** for efficient vector storage and retrieval
    
    **Try searching for:**
    - Colors: `흰색`, `White`, `화이트`, `navy blue`
    - Fabrics: `면`, `silk`, `데님`, `leather`  
    - Mixed queries: `white shirt`, `silk dress`, `레더 자켓`
    
    **Model Comparison:**
    - Switch between models to see how **Titan** vs **Cohere** handle multilingual queries
    - **Cohere Multilingual v3** may perform better on cross-language semantic similarity
    - **Amazon Titan v2** offers faster inference and good general performance
    """)

if __name__ == "__main__":
    main()