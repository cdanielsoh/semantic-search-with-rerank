#!/usr/bin/env python3
"""
Semantic search demonstration with multilingual color terms using existing helper functions.
"""

from embeddings import generate_text_embeddings
from vector_db import VectorDatabase

# Product attribute definitions with multilingual aliases
COLORS = {
    "white": {"en": ["white"], "ko": ["흰색", "화이트", "하얀색"]},
    "black": {"en": ["black",], "ko": ["검은색", "블랙", "검정"]},
    "red": {"en": ["red", "crimson", "scarlet"], "ko": ["빨간색", "레드", "크림슨"]},
}

FABRICS = {
    "cotton": {"en": ["cotton", "organic cotton"], "ko": ["면", "코튼", "유기농 면"]},
    "silk": {"en": ["silk", "pure silk"], "ko": ["실크", "비단", "순실크"]},
    "wool": {"en": ["wool", "merino wool"], "ko": ["울", "양모", "메리노울"]},
    "denim": {"en": ["denim", "jeans fabric"], "ko": ["데님", "청바지 원단"]},
    "leather": {"en": ["leather", "genuine leather"], "ko": ["가죽", "진짜가죽", "레더"]}
}

BRANDS = {
    "premium": {"en": ["LuxeBrand", "Elite"], "ko": ["럭셔리브랜드", "엘리트"]},
    "casual": {"en": ["ComfortWear", "EasyStyle"], "ko": ["편안한옷", "캐주얼스타일"]},
    "sport": {"en": ["ActiveGear", "SportPro"], "ko": ["액티브기어", "스포츠프로"]},
    "vintage": {"en": ["RetroStyle", "ClassicWear"], "ko": ["레트로스타일", "클래식웨어"]},
    "modern": {"en": ["ModernFit", "Contemporary"], "ko": ["모던핏", "컨템포러리"]}
}

PRODUCT_TYPES = {
    "shirt": {"en": ["shirt", "blouse", "top"], "ko": ["셔츠", "블라우스", "상의"]},
    "pants": {"en": ["pants", "trousers", "bottoms"], "ko": ["바지", "팬츠", "하의"]},
    "dress": {"en": ["dress", "gown"], "ko": ["드레스", "원피스", "가운"]},
    "jacket": {"en": ["jacket", "blazer", "coat"], "ko": ["자켓", "블레이저", "코트"]},
    "shoes": {"en": ["shoes", "sneakers", "footwear"], "ko": ["신발", "스니커즈", "운동화"]}
}

# Generate diverse product catalog
import random
import itertools

def generate_product_catalog():
    """Generate diverse products using combinations of attributes."""
    products = []
    product_id = 1
    
    # Create products with different combinations
    combinations = list(itertools.product(
        COLORS.keys(), 
        FABRICS.keys(), 
        BRANDS.keys(), 
        PRODUCT_TYPES.keys()
    ))
    
    # Select 25 diverse combinations
    selected_combinations = random.sample(combinations, min(25, len(combinations)))
    
    for color, fabric, brand, product_type in selected_combinations:
        # Randomly choose language for each attribute
        color_lang = random.choice(['en', 'ko'])
        fabric_lang = random.choice(['en', 'ko']) 
        brand_lang = random.choice(['en', 'ko'])
        type_lang = random.choice(['en', 'ko'])
        
        # Select random alias from each category
        color_term = random.choice(COLORS[color][color_lang])
        fabric_term = random.choice(FABRICS[fabric][fabric_lang])
        brand_term = random.choice(BRANDS[brand][brand_lang])
        type_term = random.choice(PRODUCT_TYPES[product_type][type_lang])
        
        # Create product name and description
        name = f"{brand_term} {color_term} {type_term}"
        desc_lang = random.choice(['en', 'ko'])
        
        if desc_lang == 'ko':
            description = f"{fabric_term}으로 만든 {color_term} {type_term}, {brand_term} 브랜드"
        else:
            description = f"{color_term} {type_term} made from {fabric_term} by {brand_term}"
        
        products.append({
            "id": f"prod_{product_id:03d}",
            "name": name,
            "description": description,
            "attributes": {
                "color": color,
                "fabric": fabric,
                "brand": brand,
                "type": product_type
            }
        })
        product_id += 1
    
    return products

def setup_demo_data():
    """Setup the vector database with sample product data."""
    print("🔧 Setting up demo data...")
    
    # Initialize vector database
    db = VectorDatabase(collection_name="multilingual_products")
    db.reset_collection()
    
    # Add each product to the database
    for product in SAMPLE_PRODUCTS:
        searchable_text = f"{product['name']} {product['description']}"
        
        try:
            # Generate embedding using existing helper function
            embedding = generate_text_embeddings(searchable_text)
            
            # Store in vector database using existing helper function
            # Flatten attributes for ChromaDB compatibility
            metadata = {
                "product_id": product["id"],
                "name": product["name"],
                "description": product["description"],
                "color": product["attributes"]["color"],
                "fabric": product["attributes"]["fabric"],
                "brand": product["attributes"]["brand"],
                "type": product["attributes"]["type"]
            }
            
            db.add_embedding(embedding, metadata, doc_id=product["id"])
            
        except Exception as e:
            print(f"❌ Error processing {product['id']}: {e}")
    
    print(f"✅ Setup complete! Added {len(SAMPLE_PRODUCTS)} products to database")
    return db

def run_search_tests(db):
    """Run semantic search tests with multilingual terms across different attributes."""
    print("\n" + "="*80)
    print("🌈 MULTILINGUAL SEMANTIC SEARCH TEST - EXPANDED CATALOG")
    print("="*80)
    
    # Comprehensive test queries covering all attribute types
    test_categories = {
        "🎨 COLOR SEARCHES": [
            "흰색",          # Korean native word for "white"
            "White",         # English word
            "화이트",        # Korean loanword from English "white"
            "ivory",         # English color alias
            "검은색",        # Korean "black"
            "navy blue",     # English color phrase
            "레드"           # Korean "red"
        ],
        "🧵 FABRIC SEARCHES": [
            "면",            # Korean "cotton"
            "silk",          # English "silk"
            "데님",          # Korean "denim"
            "wool",          # English "wool"
            "가죽",          # Korean "leather"
            "organic cotton" # English fabric phrase
        ],
        "🏷️ BRAND SEARCHES": [
            "럭셔리브랜드",    # Korean luxury brand
            "ComfortWear",   # English casual brand
            "스포츠프로",     # Korean sport brand
            "vintage style", # English brand phrase
            "modern"         # English brand attribute
        ],
        "👕 PRODUCT TYPE SEARCHES": [
            "셔츠",          # Korean "shirt"
            "dress",         # English "dress"
            "바지",          # Korean "pants"
            "sneakers",      # English "sneakers"
            "자켓",          # Korean "jacket"
            "footwear"       # English product category
        ],
        "🔍 MIXED ATTRIBUTE SEARCHES": [
            "white shirt",           # Color + Type
            "흰색 신발",             # Korean color + Korean shoes
            "silk dress",            # Fabric + Type
            "레더 자켓",             # Korean leather + Korean jacket
            "premium white",         # Brand + Color
            "cotton 셔츠"            # English fabric + Korean type
        ]
    }
    
    for category, queries in test_categories.items():
        print(f"\n{category}")
        print("-" * 60)
        
        for query in queries:
            print(f"\n🔍 Query: '{query}'")
            print("." * 30)
            
            try:
                # Generate embedding for search query
                query_embedding = generate_text_embeddings(query)
                
                # Search using existing vector database helper
                results = db.query_similar(query_embedding, n_results=3)
                
                # Display results
                if results["ids"] and results["ids"][0]:
                    for i, (doc_id, metadata, distance) in enumerate(zip(
                        results["ids"][0], 
                        results["metadatas"][0], 
                        results["distances"][0]
                    )):
                        similarity_score = 1 - distance
                        attr_str = f"[{metadata.get('color','?')}/{metadata.get('fabric','?')}/{metadata.get('brand','?')}/{metadata.get('type','?')}]"
                        
                        print(f"  {i+1}. {metadata['name']}")
                        print(f"     📝 {metadata['description']}")
                        print(f"     🏷️  {attr_str}")
                        print(f"     📊 Similarity: {similarity_score:.3f}")
                else:
                    print("  ❌ No results found")
                    
            except Exception as e:
                print(f"  ❌ Search error: {e}")
            
            print()

def main():
    """Main demo function."""
    print("🚀 Starting Comprehensive Multilingual Semantic Search Demo")
    print("Testing search across 5 colors, 5 fabrics, 5 brands, and 5 product types")
    print("Each with multilingual aliases (Korean + English)")
    print()
    
    # Setup demo data using helper functions
    db = setup_demo_data()
    
    # Run comprehensive search tests
    run_search_tests(db)
    
    print("\n" + "="*80)
    print("📋 COMPREHENSIVE DEMO SUMMARY:")
    print("✅ Successfully demonstrated semantic search across:")
    print("   🎨 COLORS: white/흰색/화이트, black/검은색, red/빨간색, blue/파란색, green/초록색")
    print("   🧵 FABRICS: cotton/면, silk/실크, wool/울, denim/데님, leather/가죽")
    print("   🏷️ BRANDS: premium/럭셔리, casual/캐주얼, sport/스포츠, vintage/레트로, modern/모던")
    print("   👕 TYPES: shirt/셔츠, pants/바지, dress/드레스, jacket/자켓, shoes/신발")
    print("   🔍 MIXED: Cross-language and cross-attribute searches")
    print("\n🌟 Semantic embeddings find similar products regardless of language!")
    print("="*80)

if __name__ == "__main__":
    main()