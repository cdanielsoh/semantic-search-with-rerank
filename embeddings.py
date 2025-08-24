"""
Image embedding module using Amazon Titan Multimodal Embeddings.
"""

import base64
import json
import logging
import boto3
import os
from botocore.exceptions import ClientError

class EmbedError(Exception):
    """Custom exception for errors returned by Amazon Titan Multimodal Embeddings G1"""
    def __init__(self, message):
        self.message = message

logger = logging.getLogger(__name__)
logging.basicConfig(level=logging.INFO)

def generate_text_embeddings(text, model_id='amazon.titan-embed-text-v2:0', output_embedding_length=1024, region='us-west-2'):
    """
    Generate embeddings for text using various embedding models.
    
    Args:
        text (str): Input text to embed
        model_id (str): The embedding model ID (Titan or Cohere)
        output_embedding_length (int): Length of output embeddings (for Titan: 256, 384, 1024)
        region (str): AWS region
        
    Returns:
        list: The embedding vector
    """
    
    bedrock = boto3.client(service_name='bedrock-runtime', region_name=region)
    
    # Handle different model types
    if 'cohere' in model_id.lower():
        return _generate_cohere_embeddings(text, model_id, bedrock)
    else:
        return _generate_titan_embeddings(text, model_id, output_embedding_length, bedrock)

def _generate_titan_embeddings(text, model_id, output_embedding_length, bedrock):
    """Generate embeddings using Amazon Titan models."""
    # Create request body for Titan
    body = json.dumps({
        "inputText": text,
        "dimensions": output_embedding_length,
        "normalize": True
    })
    
    logger.info(f"Generating Titan embeddings for text: '{text[:50]}...' with length {output_embedding_length}")
    
    try:
        response = bedrock.invoke_model(
            body=body,
            modelId=model_id,
            accept="application/json",
            contentType="application/json"
        )
        
        response_body = json.loads(response.get('body').read())
        
        # Check for errors
        finish_reason = response_body.get("message")
        if finish_reason is not None:
            raise EmbedError(f"Titan embeddings generation error: {finish_reason}")
        
        embedding = response_body.get('embedding')
        if not embedding:
            raise EmbedError("No embedding returned from Titan model")
        
        logger.info(f"Successfully generated {len(embedding)}-dimensional Titan embedding")
        return embedding
        
    except ClientError as err:
        message = err.response["Error"]["Message"]
        logger.error("A client error occurred: %s", message)
        raise EmbedError(f"Titan client error: {message}")

def _generate_cohere_embeddings(text, model_id, bedrock):
    """Generate embeddings using Cohere models for documents."""
    # Create request body for Cohere with proper format
    body = json.dumps({
        "texts": [text],
        "input_type": "search_document",
        "embedding_types": ["float"]
    })
    
    logger.info(f"Generating Cohere document embeddings for text: '{text[:50]}...'")
    
    try:
        response = bedrock.invoke_model(
            body=body,
            modelId=model_id,
            accept="application/json",
            contentType="application/json"
        )
        
        response_body = json.loads(response.get('body').read())
        
        # Check for errors
        if 'message' in response_body:
            raise EmbedError(f"Cohere embeddings generation error: {response_body['message']}")
        
        embeddings = response_body.get('embeddings')
        if not embeddings or len(embeddings) == 0:
            raise EmbedError("No embeddings returned from Cohere model")
        
        # Cohere returns embeddings by type, get the float embeddings
        if isinstance(embeddings, dict) and 'float' in embeddings:
            embedding = embeddings['float'][0]  # Get first float embedding
        elif isinstance(embeddings, list) and len(embeddings) > 0:
            embedding = embeddings[0]  # Fallback to first embedding
        else:
            raise EmbedError("Unexpected Cohere embeddings format")
        
        logger.info(f"Successfully generated {len(embedding)}-dimensional Cohere document embedding")
        return embedding
        
    except ClientError as err:
        message = err.response["Error"]["Message"]
        logger.error("A client error occurred: %s", message)
        raise EmbedError(f"Cohere client error: {message}")

def generate_cohere_query_embedding(text, model_id='cohere.embed-multilingual-v3', region='us-west-2'):
    """
    Generate query embeddings using Cohere models (optimized for search queries).
    
    Args:
        text (str): Query text to embed
        model_id (str): The Cohere embedding model ID
        region (str): AWS region
        
    Returns:
        list: The embedding vector
    """
    bedrock = boto3.client(service_name='bedrock-runtime', region_name=region)
    
    # Create request body for Cohere query with proper format
    body = json.dumps({
        "texts": [text],
        "input_type": "search_query",
        "embedding_types": ["float"]
    })
    
    logger.info(f"Generating Cohere query embeddings for: '{text[:50]}...'")
    
    try:
        response = bedrock.invoke_model(
            body=body,
            modelId=model_id,
            accept="application/json",
            contentType="application/json"
        )
        
        response_body = json.loads(response.get('body').read())
        
        # Check for errors
        if 'message' in response_body:
            raise EmbedError(f"Cohere query embeddings error: {response_body['message']}")
        
        embeddings = response_body.get('embeddings')
        if not embeddings or len(embeddings) == 0:
            raise EmbedError("No query embeddings returned from Cohere model")
        
        # Cohere returns embeddings by type, get the float embeddings
        if isinstance(embeddings, dict) and 'float' in embeddings:
            embedding = embeddings['float'][0]  # Get first float embedding
        elif isinstance(embeddings, list) and len(embeddings) > 0:
            embedding = embeddings[0]  # Fallback to first embedding
        else:
            raise EmbedError("Unexpected Cohere query embeddings format")
        
        logger.info(f"Successfully generated {len(embedding)}-dimensional Cohere query embedding")
        return embedding
        
    except ClientError as err:
        message = err.response["Error"]["Message"]
        logger.error("A client error occurred: %s", message)
        raise EmbedError(f"Cohere query client error: {message}")

def generate_image_embeddings(image_path, model_id='amazon.titan-embed-text-v2:0', output_embedding_length=1024, region='us-west-2'):
    """
    Generate embeddings for an image using Amazon Titan Text Embeddings.
    
    Args:
        image_path (str): Path to the image file
        model_id (str): The Titan embedding model ID
        output_embedding_length (int): Length of output embeddings (256, 384, 1024)
        region (str): AWS region
        
    Returns:
        list: The embedding vector
    """
    
    if not os.path.exists(image_path):
        raise FileNotFoundError(f"Image file not found: {image_path}")
    
    # Read and encode image
    with open(image_path, "rb") as image_file:
        input_image = base64.b64encode(image_file.read()).decode('utf8')
    
    # Create request body
    body = json.dumps({
        "inputImage": input_image,
        "embeddingConfig": {
            "outputEmbeddingLength": output_embedding_length
        }
    })
    
    logger.info(f"Generating embeddings for {os.path.basename(image_path)} with length {output_embedding_length}")
    
    bedrock = boto3.client(service_name='bedrock-runtime', region_name=region)
    
    try:
        response = bedrock.invoke_model(
            body=body,
            modelId=model_id,
            accept="application/json",
            contentType="application/json"
        )
        
        response_body = json.loads(response.get('body').read())
        
        # Check for errors
        finish_reason = response_body.get("message")
        if finish_reason is not None:
            raise EmbedError(f"Embeddings generation error: {finish_reason}")
        
        embedding = response_body.get('embedding')
        if not embedding:
            raise EmbedError("No embedding returned from the model")
        
        logger.info(f"Successfully generated {len(embedding)}-dimensional embedding")
        return embedding
        
    except ClientError as err:
        message = err.response["Error"]["Message"]
        logger.error("A client error occurred: %s", message)
        raise EmbedError(f"Client error: {message}")

def save_embeddings(embeddings_dict, output_path):
    """
    Save embeddings dictionary to JSON file.
    
    Args:
        embeddings_dict (dict): Dictionary with image info and embeddings
        output_path (str): Path to save the JSON file
    """
    with open(output_path, 'w') as f:
        json.dump(embeddings_dict, f, indent=2)
    print(f"Embeddings saved to: {output_path}")