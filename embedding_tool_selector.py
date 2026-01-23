"""
Embedding-based Tool Selector

This module demonstrates how to use embedding models (embeddinggemma-300m) and
cosine similarity to intelligently select the most appropriate tool based on
a user query and tool descriptions.

The approach:
1. Encode the user query into a vector using an embedding model
2. Encode each tool description into vectors
3. Calculate cosine similarity between query and each tool description
4. Select the tool with the highest similarity score (if above threshold)
"""

from sentence_transformers import SentenceTransformer
from typing import Dict, Optional, List, Tuple
import numpy as np


class EmbeddingToolSelector:
    """
    A tool selector that uses semantic similarity to match user queries
    to available tools based on their descriptions.
    """

    def __init__(
        self,
        embedding_model_name: str = "google/embeddinggemma-300m",
        similarity_threshold: float = 0.4,
        probability_threshold: float = 0.3,
        debug: bool = False
    ):
        """
        Initialize the tool selector.

        Args:
            embedding_model_name: Name of the SentenceTransformer model to use
            similarity_threshold: Minimum cosine similarity score to select a tool
            probability_threshold: Minimum softmax probability to select a tool (alternative to similarity)
            debug: Whether to print debug information
        """
        self.embedding_model = SentenceTransformer(embedding_model_name)
        self.similarity_threshold = similarity_threshold
        self.probability_threshold = probability_threshold
        self.debug = debug

        # Cache for precomputed tool embeddings
        self._tool_embedding_matrix: Optional[np.ndarray] = None
        self._tool_names: Optional[List[str]] = None
        self._tool_descriptions: Optional[Dict[str, str]] = None

    def encode(self, text: str) -> np.ndarray:
        """
        Convert text into a vector embedding.

        Args:
            text: Input text to encode

        Returns:
            Numpy array representing the text embedding
        """
        return self.embedding_model.encode(text)

    @staticmethod
    def cosine_similarity(vec_1: np.ndarray, vec_2: np.ndarray) -> float:
        """
        Compute cosine similarity between two vectors.

        Formula: cos(θ) = (A·B) / (||A|| * ||B||)

        Args:
            vec_1: First vector
            vec_2: Second vector

        Returns:
            Cosine similarity score between -1 and 1
        """
        dot_product = np.dot(vec_1, vec_2)

        norm_vec_1 = np.linalg.norm(vec_1)
        norm_vec_2 = np.linalg.norm(vec_2)

        if norm_vec_1 == 0 or norm_vec_2 == 0:
            return 0.0

        similarity = dot_product / (norm_vec_1 * norm_vec_2)

        return float(similarity)

    def precompute_tool_embeddings(self, tool_descriptions: Dict[str, str]) -> None:
        """
        Precompute and cache tool embeddings for fast inference.

        This method:
        1. Computes embeddings for all tool descriptions
        2. Stacks them into a matrix for vectorized operations
        3. Caches tool names and descriptions for mapping

        Args:
            tool_descriptions: Dictionary mapping tool names to their descriptions
        """
        if not tool_descriptions:
            self._tool_embedding_matrix = None
            self._tool_names = None
            self._tool_descriptions = None
            return

        # Store tool names in consistent order
        self._tool_names = list(tool_descriptions.keys())
        self._tool_descriptions = tool_descriptions.copy()

        # Compute embeddings for all tools
        descriptions = [tool_descriptions[name] for name in self._tool_names]
        embeddings = self.embedding_model.encode(descriptions)

        # Stack into matrix: shape (num_tools, embedding_dim)
        self._tool_embedding_matrix = np.array(embeddings)

        # Normalize rows for efficient cosine similarity
        norms = np.linalg.norm(self._tool_embedding_matrix, axis=1, keepdims=True)
        self._tool_embedding_matrix = self._tool_embedding_matrix / norms

        if self.debug:
            print(f".... Precomputed embeddings for {len(self._tool_names)} tools")
            print(f".... Embedding matrix shape: {self._tool_embedding_matrix.shape}")

    def select_tool(
        self,
        query: str,
        tool_descriptions: Dict[str, str] = None
    ) -> Optional[str]:
        """
        Select the most appropriate tool based on semantic similarity.

        Uses precomputed embeddings if available (via precompute_tool_embeddings),
        otherwise computes embeddings on-the-fly.

        Args:
            query: User's query or request
            tool_descriptions: Dictionary mapping tool names to their descriptions.
                              Optional if precomputed embeddings are available.

        Returns:
            Name of the selected tool, or None if no tool exceeds the threshold
        """
        # Use precomputed embeddings if available
        if self._tool_embedding_matrix is not None:
            return self._select_tool_fast(query)

        # Fall back to on-the-fly computation
        if not tool_descriptions:
            return None

        best_score = float("-inf")
        best_tool = None

        # Encode the user query once
        query_embed = self.encode(query)

        # Compare query to each tool description
        for tool_name, description in tool_descriptions.items():
            description_embed = self.encode(description)
            score = self.cosine_similarity(query_embed, description_embed)

            if self.debug:
                print(f"Tool: {tool_name:<30} | Score: {score:.4f}")

            if score > best_score:
                best_score = score
                best_tool = tool_name

        # Only return a tool if it exceeds the threshold
        if best_score > self.similarity_threshold:
            if self.debug:
                print(f"\n.... Selected: {best_tool} (score: {best_score:.4f})")
            return best_tool

        if self.debug:
            print(f"\n.... No tool selected (best score: {best_score:.4f} < threshold: {self.similarity_threshold})")

        return None

    def _select_tool_fast(self, query: str) -> Optional[str]:
        """
        Fast tool selection using precomputed embedding matrix.

        Uses vectorized dot product for efficiency:
        scores = query_embedding @ tool_embeddings.T

        Args:
            query: User's query or request

        Returns:
            Name of the selected tool, or None if no tool exceeds the threshold
        """
        # Encode and normalize query
        query_embed = self.encode(query)
        query_embed = query_embed / np.linalg.norm(query_embed)

        # Vectorized cosine similarity: (1, D) @ (N, D).T = (1, N)
        scores = np.dot(query_embed, self._tool_embedding_matrix.T)

        # Find best match
        best_idx = np.argmax(scores)
        best_score = scores[best_idx]
        best_tool = self._tool_names[best_idx]

        if self.debug:
            # Show all scores
            for name, score in zip(self._tool_names, scores):
                print(f"Tool: {name:<30} | Score: {score:.4f}")

        # Only return a tool if it exceeds the threshold
        if best_score > self.similarity_threshold:
            if self.debug:
                print(f"\n.... Selected: {best_tool} (score: {best_score:.4f})")
            return best_tool

        if self.debug:
            print(f"\n.... No tool selected (best score: {best_score:.4f} < threshold: {self.similarity_threshold})")

        return None

    @staticmethod
    def softmax(scores: np.ndarray, temperature: float = 1.0) -> np.ndarray:
        """
        Apply softmax function to convert scores to probabilities.

        Formula: softmax(x_i) = exp(x_i / T) / sum(exp(x_j / T))

        Args:
            scores: Array of scores
            temperature: Temperature parameter (higher = more uniform, lower = more peaked)

        Returns:
            Array of probabilities that sum to 1.0
        """
        # Subtract max for numerical stability
        scores_scaled = scores / temperature
        exp_scores = np.exp(scores_scaled - np.max(scores_scaled))
        probabilities = exp_scores / np.sum(exp_scores)
        return probabilities

    def select_tool_with_scores(
        self,
        query: str,
        tool_descriptions: Dict[str, str] = None
    ) -> Dict[str, float]:
        """
        Get similarity scores for all tools (useful for analysis).

        Uses precomputed embeddings if available for faster computation.

        Args:
            query: User's query or request
            tool_descriptions: Dictionary mapping tool names to their descriptions.
                              Optional if precomputed embeddings are available.

        Returns:
            Dictionary mapping tool names to their similarity scores
        """
        # Use precomputed embeddings if available
        if self._tool_embedding_matrix is not None:
            query_embed = self.encode(query)
            query_embed = query_embed / np.linalg.norm(query_embed)

            # Vectorized computation
            scores_array = np.dot(query_embed, self._tool_embedding_matrix.T)

            # Map back to dictionary
            return {name: float(score) for name, score in zip(self._tool_names, scores_array)}

        # Fall back to on-the-fly computation
        if not tool_descriptions:
            return {}

        scores = {}
        query_embed = self.encode(query)

        for tool_name, description in tool_descriptions.items():
            description_embed = self.encode(description)
            score = self.cosine_similarity(query_embed, description_embed)
            scores[tool_name] = float(score)

        return scores

    def select_tool_with_probabilities(
        self,
        query: str,
        tool_descriptions: Dict[str, str],
        temperature: float = 1.0
    ) -> Tuple[Dict[str, float], Dict[str, float]]:
        """
        Get both raw similarity scores and softmax probabilities for all tools.

        Args:
            query: User's query or request
            tool_descriptions: Dictionary mapping tool names to their descriptions
            temperature: Softmax temperature (default=1.0, lower=more confident)

        Returns:
            Tuple of (scores_dict, probabilities_dict)
            - scores_dict: Raw cosine similarity scores
            - probabilities_dict: Softmax probabilities (sum to 1.0)
        """
        if not tool_descriptions:
            return {}, {}

        # Get raw similarity scores
        scores = self.select_tool_with_scores(query, tool_descriptions)

        # Convert to numpy array (preserve order)
        tool_names = list(scores.keys())
        score_values = np.array([scores[name] for name in tool_names])

        # Apply softmax
        probabilities = self.softmax(score_values, temperature=temperature)

        # Convert back to dictionary
        prob_dict = {name: float(prob) for name, prob in zip(tool_names, probabilities)}

        return scores, prob_dict

    def select_tool_detailed(
        self,
        query: str,
        tool_descriptions: Dict[str, str],
        temperature: float = 1.0,
        use_probability_threshold: bool = False
    ) -> Dict:
        """
        Select tool with detailed information including probabilities.

        Returns a dictionary with:
        - selected_tool: Name of selected tool (or None if below threshold)
        - best_score: Raw similarity score of best tool
        - probability: Softmax probability of best tool
        - above_threshold: Whether best score exceeds threshold
        - all_scores: Dictionary of all raw scores
        - all_probabilities: Dictionary of all softmax probabilities
        - threshold_type: Which threshold was used ('similarity' or 'probability')

        Args:
            query: User's query or request
            tool_descriptions: Dictionary mapping tool names to their descriptions
            temperature: Softmax temperature
            use_probability_threshold: If True, use probability threshold instead of similarity

        Returns:
            Detailed selection results
        """
        if not tool_descriptions:
            return {
                "selected_tool": None,
                "best_score": 0.0,
                "probability": 0.0,
                "above_threshold": False,
                "all_scores": {},
                "all_probabilities": {},
                "threshold_type": "similarity"
            }

        # Get scores and probabilities
        scores, probabilities = self.select_tool_with_probabilities(
            query, tool_descriptions, temperature
        )

        # Find best tool
        best_tool = max(scores, key=scores.get)
        best_score = scores[best_tool]
        best_probability = probabilities[best_tool]

        # Determine if above threshold
        if use_probability_threshold:
            above_threshold = best_probability > self.probability_threshold
            threshold_type = "probability"
            threshold_value = self.probability_threshold
        else:
            above_threshold = best_score > self.similarity_threshold
            threshold_type = "similarity"
            threshold_value = self.similarity_threshold

        # Debug output
        if self.debug:
            print(f".... Raw Scores (Cosine Similarity):")
            for tool_name in sorted(scores, key=scores.get, reverse=True):
                score = scores[tool_name]
                prob = probabilities[tool_name]
                print(f"  {tool_name:<30} | Score: {score:.4f} | Prob: {prob:.4f} ({prob*100:.2f}%)")

            print(f"\n{'='*80}")
            print(f"Threshold Type: {threshold_type.upper()}")
            print(f"Threshold Value: {threshold_value}")
            print(f"{'='*80}")

            if above_threshold:
                print(f".... Selected: {best_tool}")
                print(f"  Score: {best_score:.4f} | Probability: {best_probability:.4f} ({best_probability*100:.2f}%)")
            else:
                print(f".... No tool selected - CONVERSATIONAL RESPONSE")
                if threshold_type == "similarity":
                    print(f"  Best: {best_tool} (score: {best_score:.4f} < threshold: {threshold_value})")
                else:
                    print(f"  Best: {best_tool} (prob: {best_probability:.4f} < threshold: {threshold_value})")
                print(f".... Falling back to conversational LLM response")

        return {
            "selected_tool": best_tool if above_threshold else None,
            "best_score": float(best_score),
            "probability": float(best_probability),
            "above_threshold": above_threshold,
            "all_scores": scores,
            "all_probabilities": probabilities,
            "threshold_type": threshold_type
        }


# Example usage
if __name__ == "__main__":
    # Initialize the tool selector
    selector = EmbeddingToolSelector(similarity_threshold=0.45, debug=True)

    # Define available tools
    tools = {
        "get_weather": "Get the current weather for a specific location or city",
        "search_web": "Search the internet for information on a given topic",
        "calculate": "Perform mathematical calculations and solve equations",
        "send_email": "Send an email message to a recipient with a subject and body",
        "set_reminder": "Create a reminder or alarm for a specific date and time",
        "get_stock_price": "Retrieve the current stock price for a given ticker symbol",
        "translate_text": "Translate text from one language to another",
    }

    # Test queries
    test_queries = [
        "What's the temperature in New York?",
        "Find information about quantum computing",
        "What's 25 * 37 + 156?",
        "Remind me to call John tomorrow at 3pm",
        "How much is Tesla stock worth?",
        "Convert this to Spanish: Hello, how are you?",
        "How do I boil eggs?"
    ]

    print("="*80)
    print("EMBEDDING-BASED TOOL SELECTION DEMO")
    print("="*80)

    for query in test_queries:
        print(f"\n{'='*80}")
        print(f"Query: '{query}'")
        print(f"{'-'*80}")

        # Use detailed selection with probabilities
        result = selector.select_tool_detailed(query, 
                                               tools, 
                                               temperature=0.3,
                                               use_probability_threshold=False)

        print(f"\nDecision: ", end="")
        if result["above_threshold"]:
            print(f".... USE TOOL '{result['selected_tool']}'")
        else:
            print(f".... CONVERSATIONAL RESPONSE (no tool needed)")

        print(f"\nSummary:")
        print(f"  Probabilities sum to: {sum(result['all_probabilities'].values()):.4f}")
        print()
